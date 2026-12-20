// Command voice talks with a language model on your own Mac: Whisper hears
// you, Qwen answers through Ollama, and Phonon, also through Ollama, speaks
// the answer. Nothing leaves the machine.
package main

import (
	"bufio"
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"
	"time"
)

const usage = `voice: talk with a local model. Whisper hears, Qwen answers, Phonon speaks.

Usage:
  voice chat [flags]               talk with Qwen hands-free; say "goodbye" or press Ctrl-C to stop
  voice ask [flags] QUESTION       type a question and hear the answer
  voice say [flags] [TEXT]         speak TEXT, or standard input
  voice listen [flags]             record what you say and print it
  voice transcribe [flags] FILE... transcribe audio or video files
  voice voices                     list the voices of the speech model
  voice mic                        test the microphone: see your level and when speech is heard
  voice doctor                     check that every piece is in place

"voice COMMAND -h" lists a command's flags.

Environment:
  VOICE_LLM            chat model             (default qwen3.5:9b)
  VOICE_TTS            speech model           (default phonon)
  VOICE_VOICE          voice to speak with    (default: the model's own)
  VOICE_LANG           language you speak     (default en; "auto" detects it)
  VOICE_WHISPER_MODEL  whisper.cpp model file (default ~/.local/share/whisper/ggml-large-v3-turbo-q8_0.bin)
  OLLAMA_HOST          Ollama's address       (default 127.0.0.1:11434)
`

const systemPrompt = `You are a helpful voice assistant running entirely on the user's own computer.
Everything you write is read aloud by a text-to-speech voice, so write the way people talk:
plain sentences only, with no markdown, lists, headings, tables, code blocks, links or emoji.
Keep answers to one to three sentences unless the user asks for more.
The user's words come from speech recognition and may contain mistakes; if something seems
misheard, go with the most sensible reading, or ask a short question.`

type config struct {
	llm, tts, voice, lang, whisperModel string
	numCtx                              int
	verbose                             bool
}

func env(key, def string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return def
}

func (c *config) flags(fs *flag.FlagSet, llm, tts, stt bool) {
	if llm {
		fs.StringVar(&c.llm, "llm", env("VOICE_LLM", "qwen3.5:9b"), "chat model in Ollama")
		fs.IntVar(&c.numCtx, "ctx", 8192, "context window of the chat model, in tokens")
	}
	if tts {
		fs.StringVar(&c.tts, "tts", env("VOICE_TTS", "phonon"), "speech model in Ollama")
		fs.StringVar(&c.voice, "voice", env("VOICE_VOICE", ""), `voice to speak with ("voice voices" lists them)`)
	}
	if stt {
		fs.StringVar(&c.lang, "lang", env("VOICE_LANG", "en"), `language you speak, as an ISO code, or "auto"`)
		fs.StringVar(&c.whisperModel, "whisper-model", env("VOICE_WHISPER_MODEL", defaultWhisperModel()), "whisper.cpp model file")
	}
	fs.BoolVar(&c.verbose, "v", false, "show how long each step takes")
}

func (c *config) recordFlags(fs *flag.FlagSet) *recordOpts {
	o := &recordOpts{}
	fs.Float64Var(&o.threshold, "threshold", 0, "loudness, in percent, that counts as speech; 0 learns it from the room")
	fs.Float64Var(&o.silence, "pause", 1.2, "seconds of quiet that end what you say")
	fs.IntVar(&o.max, "max", 30, "longest recording, in seconds")
	fs.BoolVar(&o.ptt, "ptt", false, "push to talk: Enter starts recording and Enter sends it")
	return o
}

func main() {
	if len(os.Args) < 2 || os.Args[1] == "-h" || os.Args[1] == "--help" || os.Args[1] == "help" {
		fmt.Print(usage)
		return
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	cmds := map[string]func(context.Context, []string) error{
		"chat":       runChat,
		"ask":        runAsk,
		"say":        runSay,
		"listen":     runListen,
		"transcribe": runTranscribe,
		"voices":     runVoices,
		"mic":        runMic,
		"doctor":     runDoctor,
	}
	run, ok := cmds[os.Args[1]]
	if !ok {
		fmt.Fprintf(os.Stderr, "voice: unknown command %q\n\n%s", os.Args[1], usage)
		os.Exit(2)
	}
	if err := run(ctx, os.Args[2:]); err != nil {
		// After Ctrl-C, whatever failed failed because of it.
		if ctx.Err() != nil || errors.Is(err, flag.ErrHelp) {
			fmt.Println()
			return
		}
		fmt.Fprintln(os.Stderr, "voice:", err)
		os.Exit(1)
	}
}

func newFlags(name, args string) *flag.FlagSet {
	fs := flag.NewFlagSet(name, flag.ContinueOnError)
	fs.Usage = func() {
		fmt.Fprintf(fs.Output(), "Usage: voice %s [flags] %s\n\nFlags:\n", name, args)
		fs.PrintDefaults()
	}
	return fs
}

// styled reports whether f is a terminal, where escape codes belong.
func styled(f *os.File) bool {
	st, err := f.Stat()
	return err == nil && st.Mode()&os.ModeCharDevice != 0
}

func bold(s string) string {
	if styled(os.Stdout) {
		return "\033[1m" + s + "\033[0m"
	}
	return s
}

func dim(s string) string {
	if styled(os.Stderr) {
		return "\033[2m" + s + "\033[0m"
	}
	return s
}

// timer prints how long each step took, with -v.
type timer struct {
	on    bool
	start time.Time
}

func (t *timer) reset() { t.start = time.Now() }

func (t *timer) mark(what string) {
	if t.on {
		fmt.Fprint(os.Stderr, dim(fmt.Sprintf("[%s %dms] ", what, time.Since(t.start).Milliseconds())))
	}
}

// conversation is the history of one chat, and what it takes to answer a turn.
type conversation struct {
	cfg     *config
	ollama  *ollama
	history []message
	timer   timer
}

func newConversation(cfg *config) *conversation {
	return &conversation{
		cfg:     cfg,
		ollama:  newOllama(),
		history: []message{{Role: "system", Content: systemPrompt}},
		timer:   timer{on: cfg.verbose},
	}
}

// maxHistory is how many past messages a conversation keeps, besides the
// system prompt, so a long chat stays inside the context window.
const maxHistory = 24

// answer streams the model's reply to text to the screen and the speaker,
// speaking each sentence as soon as it is written.
func (c *conversation) answer(ctx context.Context, text string) error {
	c.history = append(c.history, message{Role: "user", Content: text})
	sp, err := newSpeaker(ctx, func(ctx context.Context, s string) ([]byte, error) {
		return c.ollama.speech(ctx, c.cfg.tts, c.cfg.voice, s)
	})
	if err != nil {
		return err
	}
	fmt.Print(bold(fmt.Sprintf("%s ›", strings.SplitN(c.cfg.llm, ":", 2)[0])), " ")
	var pending string
	first := true
	reply, err := c.ollama.chat(ctx, c.cfg.llm, c.cfg.numCtx, c.history, func(piece string) {
		if first {
			c.timer.mark("first word")
			first = false
		}
		fmt.Print(piece)
		var done []string
		done, pending = sentences(pending + piece)
		for _, s := range done {
			sp.say(s)
		}
	})
	sp.say(pending)
	fmt.Println()
	if err != nil {
		sp.wait()
		c.history = c.history[:len(c.history)-1]
		return err
	}
	c.history = append(c.history, message{Role: "assistant", Content: reply})
	if n := len(c.history) - 1; n > maxHistory {
		c.history = append(c.history[:1], c.history[1+n-maxHistory:]...)
	}
	return sp.wait()
}

func runChat(ctx context.Context, args []string) error {
	cfg := &config{}
	fs := newFlags("chat", "")
	cfg.flags(fs, true, true, true)
	rec := cfg.recordFlags(fs)
	quiet := fs.Bool("quiet", false, "no sound cue when it is your turn")
	if err := fs.Parse(args); err != nil {
		return err
	}
	c := newConversation(cfg)
	if err := checkModels(ctx, c.ollama, cfg); err != nil {
		return err
	}

	fmt.Fprintf(os.Stderr, "loading %s, whisper and %s…\n", cfg.llm, cfg.tts)
	loaded := make(chan error, 1)
	go func() { loaded <- c.ollama.load(ctx, cfg.llm, cfg.numCtx, systemPrompt) }()
	whisper, err := startWhisper(ctx, cfg.whisperModel, cfg.lang)
	if err != nil {
		return err
	}
	defer whisper.close()
	if err := <-loaded; err != nil {
		return err
	}

	dir, err := os.MkdirTemp("", "voice-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(dir)
	wav := filepath.Join(dir, "turn.wav")
	m := newMic(*rec, bufio.NewReader(os.Stdin))

	if rec.ptt {
		fmt.Println(`Press Enter, speak, and press Enter again. Say "goodbye" or press Ctrl-C to stop.`)
	} else {
		fmt.Println(`Speak when you hear the cue; a pause sends it. Say "goodbye" or press Ctrl-C to stop.`)
		fmt.Println(`The bar shows your level; speech is heard once it passes the ┃.`)
	}
	for {
		if rec.ptt {
			fmt.Fprint(os.Stderr, "○ press Enter to talk ")
		} else if !*quiet {
			cue()
		}
		if err := m.record(ctx, wav); err != nil {
			return err
		}
		c.timer.reset()
		text, err := whisper.transcribe(ctx, wav)
		if err != nil {
			return err
		}
		text = cleanTranscript(text)
		if text == "" {
			continue
		}
		c.timer.mark("heard")
		fmt.Printf("%s %s\n", bold("you ›"), text)
		if isGoodbye(text) {
			sayNow(ctx, c.ollama, cfg, "Goodbye.")
			return nil
		}
		c.timer.reset()
		if err := c.answer(ctx, text); err != nil {
			return err
		}
	}
}

func runAsk(ctx context.Context, args []string) error {
	cfg := &config{}
	fs := newFlags("ask", "QUESTION")
	cfg.flags(fs, true, true, false)
	if err := fs.Parse(args); err != nil {
		return err
	}
	question := strings.Join(fs.Args(), " ")
	if question == "" && !styled(os.Stdin) {
		b, err := io.ReadAll(os.Stdin)
		if err != nil {
			return err
		}
		question = strings.TrimSpace(string(b))
	}
	if question == "" {
		fs.Usage()
		return flag.ErrHelp
	}
	c := newConversation(cfg)
	c.timer.reset()
	return c.answer(ctx, question)
}

func sayNow(ctx context.Context, o *ollama, cfg *config, text string) error {
	sp, err := newSpeaker(ctx, func(ctx context.Context, s string) ([]byte, error) {
		return o.speech(ctx, cfg.tts, cfg.voice, s)
	})
	if err != nil {
		return err
	}
	// A few sentences per request: quick to start, and the voice keeps its
	// intonation across them.
	for _, part := range chunks(text, 400) {
		sp.say(part)
	}
	return sp.wait()
}

func runSay(ctx context.Context, args []string) error {
	cfg := &config{}
	fs := newFlags("say", "[TEXT]")
	cfg.flags(fs, false, true, false)
	out := fs.String("o", "", "write a WAV file instead of playing it")
	if err := fs.Parse(args); err != nil {
		return err
	}
	text := strings.Join(fs.Args(), " ")
	if text == "" && !styled(os.Stdin) {
		b, err := io.ReadAll(os.Stdin)
		if err != nil {
			return err
		}
		text = string(b)
	}
	if strings.TrimSpace(text) == "" {
		fs.Usage()
		return flag.ErrHelp
	}
	o := newOllama()
	if *out == "" {
		return sayNow(ctx, o, cfg, text)
	}
	var pcm []byte
	for _, part := range chunks(speakable(text), maxSpeechInput) {
		b, err := o.speech(ctx, cfg.tts, cfg.voice, part)
		if err != nil {
			return err
		}
		pcm = append(pcm, b...)
	}
	f, err := os.Create(*out)
	if err != nil {
		return err
	}
	if err := writeWav(f, pcm, speechRate); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}

func runListen(ctx context.Context, args []string) error {
	cfg := &config{}
	fs := newFlags("listen", "")
	cfg.flags(fs, false, false, true)
	rec := cfg.recordFlags(fs)
	copyIt := fs.Bool("copy", false, "also copy the text to the clipboard")
	if err := fs.Parse(args); err != nil {
		return err
	}
	dir, err := os.MkdirTemp("", "voice-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(dir)
	wav := filepath.Join(dir, "listen.wav")
	if rec.ptt {
		fmt.Fprint(os.Stderr, "○ press Enter to talk ")
	}
	if err := newMic(*rec, bufio.NewReader(os.Stdin)).record(ctx, wav); err != nil {
		return err
	}
	raw, err := whisperOnce(ctx, cfg.whisperModel, cfg.lang, wav)
	if err != nil {
		return err
	}
	text := cleanTranscript(raw)
	fmt.Println(text)
	if *copyIt {
		pb := exec.Command("pbcopy")
		pb.Stdin = strings.NewReader(text)
		return pb.Run()
	}
	return nil
}

func runTranscribe(ctx context.Context, args []string) error {
	cfg := &config{}
	fs := newFlags("transcribe", "FILE...")
	cfg.flags(fs, false, false, true)
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() == 0 {
		fs.Usage()
		return flag.ErrHelp
	}
	dir, err := os.MkdirTemp("", "voice-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(dir)
	for i, in := range fs.Args() {
		wav := filepath.Join(dir, fmt.Sprintf("%d.wav", i))
		if err := toWav16k(ctx, in, wav); err != nil {
			return fmt.Errorf("%s: %w", in, err)
		}
		raw, err := whisperOnce(ctx, cfg.whisperModel, cfg.lang, wav)
		if err != nil {
			return fmt.Errorf("%s: %w", in, err)
		}
		if fs.NArg() > 1 {
			fmt.Printf("== %s\n", in)
		}
		fmt.Println(cleanTranscript(raw))
	}
	return nil
}

func runVoices(ctx context.Context, args []string) error {
	cfg := &config{}
	fs := newFlags("voices", "")
	cfg.flags(fs, false, true, false)
	if err := fs.Parse(args); err != nil {
		return err
	}
	info, ok, err := newOllama().show(ctx, cfg.tts)
	if err != nil {
		return err
	}
	if !ok {
		return fmt.Errorf("%s is not in Ollama: ollama pull %s", cfg.tts, cfg.tts)
	}
	voices, _ := info["voices"].([]any)
	if len(voices) == 0 {
		return fmt.Errorf("%s lists no voices; is it a speech model?", cfg.tts)
	}
	for _, v := range voices {
		fmt.Println(v)
	}
	return nil
}

func runMic(ctx context.Context, args []string) error {
	cfg := &config{}
	fs := newFlags("mic", "")
	rec := cfg.recordFlags(fs)
	if err := fs.Parse(args); err != nil {
		return err
	}
	fmt.Println("Speak, and watch the bar: speech counts once it passes the ┃. Ctrl-C stops.")
	cmd, out, err := openMic(ctx)
	if err != nil {
		return err
	}
	defer closeMic(cmd)
	det := newDetector(*rec)
	frame := make([]byte, frameBytes)
	var peak float64
	heard := 0
	for n := 1; ; n++ {
		if err := readFrame(ctx, out, frame); err != nil {
			return err
		}
		rms := frameRMS(frame)
		peak = max(peak, rms)
		if ev := det.push(rms); ev == vadEnded || ev == vadTooLong {
			heard++
		}
		if n%5 != 0 {
			continue
		}
		start, _ := det.thresholds()
		state := "quiet"
		switch {
		case !det.calibrated():
			state = "measuring the room…"
		case det.speaking:
			state = "SPEECH"
		}
		line := fmt.Sprintf("%s %6.1f dB   room %6.1f dB   starts at %6.1f dB   heard %d   %s",
			meter(peak, start), dbfs(peak), dbfs(det.floor), dbfs(start), heard, state)
		if styled(os.Stdout) {
			fmt.Print("\r\033[K" + line)
		} else if n%framesPerSec == 0 {
			fmt.Println(line)
		}
		peak = 0
	}
}

// checkModels fails early, with the command that fixes it, when a model the
// conversation needs is missing.
func checkModels(ctx context.Context, o *ollama, cfg *config) error {
	for _, m := range []string{cfg.llm, cfg.tts} {
		_, ok, err := o.show(ctx, m)
		if err != nil {
			return err
		}
		if !ok {
			return fmt.Errorf("%s is not in Ollama: ollama pull %s", m, m)
		}
	}
	if _, err := os.Stat(cfg.whisperModel); err != nil {
		return fmt.Errorf("no whisper model at %s: run ./setup.sh", cfg.whisperModel)
	}
	return nil
}

func runDoctor(ctx context.Context, args []string) error {
	cfg := &config{}
	fs := newFlags("doctor", "")
	cfg.flags(fs, true, true, true)
	if err := fs.Parse(args); err != nil {
		return err
	}
	bad := 0
	check := func(ok bool, what, fix string) {
		if ok {
			fmt.Printf("  ✓ %s\n", what)
			return
		}
		bad++
		fmt.Printf("  ✗ %s: %s\n", what, fix)
	}
	for _, bin := range []struct{ name, fix string }{
		{"rec", "brew install sox"},
		{"play", "brew install sox"},
		{"whisper-server", "brew install whisper-cpp"},
		{"whisper-cli", "brew install whisper-cpp"},
		{"ffmpeg", "brew install ffmpeg (only voice transcribe needs it)"},
	} {
		_, err := exec.LookPath(bin.name)
		check(err == nil, bin.name, bin.fix)
	}
	o := newOllama()
	_, _, err := o.show(ctx, cfg.llm)
	reachable := err == nil
	check(reachable, "Ollama at "+o.base, "start the Ollama app")
	if reachable {
		for _, m := range []string{cfg.llm, cfg.tts} {
			_, ok, _ := o.show(ctx, m)
			check(ok, "model "+m, "ollama pull "+m)
		}
	}
	_, err = os.Stat(cfg.whisperModel)
	check(err == nil, "whisper model "+cfg.whisperModel, "./setup.sh downloads it")
	if bad > 0 {
		return fmt.Errorf("%d missing", bad)
	}
	fmt.Println("all set: voice chat")
	return nil
}
