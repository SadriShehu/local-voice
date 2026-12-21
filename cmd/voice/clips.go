package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"time"
)

// A clip is one line of a script, spoken to its own file: the voice lines of
// a game or an app.
type clip struct{ key, text string }

var clipKey = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]*$`)

// readClips reads a script: a JSON object of key and text, in its order, or
// lines of key, a tab and text. Blank lines and lines starting with # are
// skipped. A key names its file, so it is letters, digits, ".", "_" and "-".
func readClips(r io.Reader) ([]clip, error) {
	b, err := io.ReadAll(r)
	if err != nil {
		return nil, err
	}
	var clips []clip
	if t := bytes.TrimSpace(b); len(t) > 0 && t[0] == '{' {
		clips, err = readClipsJSON(t)
	} else {
		clips, err = readClipsTSV(b)
	}
	if err != nil {
		return nil, err
	}
	seen := map[string]bool{}
	for _, c := range clips {
		if !clipKey.MatchString(c.key) {
			return nil, fmt.Errorf("key %q: a key names a file, so use only letters, digits, \".\", \"_\" and \"-\"", c.key)
		}
		if seen[c.key] {
			return nil, fmt.Errorf("key %q is there twice", c.key)
		}
		seen[c.key] = true
		if strings.TrimSpace(c.text) == "" {
			return nil, fmt.Errorf("key %q has no text", c.key)
		}
	}
	return clips, nil
}

func readClipsJSON(b []byte) ([]clip, error) {
	d := json.NewDecoder(bytes.NewReader(b))
	if _, err := d.Token(); err != nil {
		return nil, err
	}
	var clips []clip
	for d.More() {
		k, err := d.Token()
		if err != nil {
			return nil, err
		}
		var text string
		if err := d.Decode(&text); err != nil {
			return nil, fmt.Errorf("key %q: the text must be a string", k)
		}
		clips = append(clips, clip{k.(string), text})
	}
	return clips, nil
}

func readClipsTSV(b []byte) ([]clip, error) {
	var clips []clip
	s := bufio.NewScanner(bytes.NewReader(b))
	for n := 1; s.Scan(); n++ {
		line := strings.TrimSpace(s.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		key, text, ok := strings.Cut(line, "\t")
		if !ok {
			return nil, fmt.Errorf("line %d: write the key, a tab, then the text", n)
		}
		clips = append(clips, clip{strings.TrimSpace(key), strings.TrimSpace(text)})
	}
	return clips, s.Err()
}

type clipFormat struct {
	ext   string
	codec []string // ffmpeg's encoder arguments; nil writes a WAV at the voice's rate
}

var clipFormats = map[string]clipFormat{
	"mp3": {".mp3", []string{"-c:a", "libmp3lame"}},
	"m4a": {".m4a", []string{"-c:a", "aac"}},
	"wav": {".wav", nil},
}

func runClips(ctx context.Context, args []string) error {
	cfg := &config{}
	fs := newFlags("clips", "LINES")
	fs.Usage = func() {
		fmt.Fprint(fs.Output(), `Usage: voice clips [flags] LINES

Speaks each line of LINES to its own audio file, named by its key: the voice
lines of a game or an app. LINES is a JSON object of key and text, or lines of
key, a tab and text; "-" reads standard input. Clips that exist are skipped.

  voice clips -lang sq -voice agon -o public/audio/sq lines.json

Flags:
`)
		fs.PrintDefaults()
	}
	cfg.flags(fs, false, true, false)
	out := fs.String("o", ".", "the folder to write the clips to")
	format := fs.String("format", "mp3", "mp3, m4a or wav")
	rate := fs.Int("rate", 44100, "the sample rate of mp3 and m4a clips")
	bitrate := fs.String("bitrate", "64k", "the bit rate of mp3 and m4a clips")
	loudness := fs.Float64("loudness", -17, "the loudness of every clip, in LUFS; 0 keeps the voice's own")
	speed := fs.Float64("speed", 1, "speaking speed, such as 0.85 for slower (the Albanian voice; Ollama speaks at 1 only)")
	pad := fs.Duration("pad", 50*time.Millisecond, "the silence kept before and after the words")
	force := fs.Bool("force", false, "write clips that exist again")
	if err := cfg.parse(fs, args); err != nil {
		return err
	}
	f, ok := clipFormats[*format]
	if !ok {
		return fmt.Errorf("-format %q: use mp3, m4a or wav", *format)
	}
	if fs.NArg() != 1 {
		fs.Usage()
		return flag.ErrHelp
	}
	in := os.Stdin
	if name := fs.Arg(0); name != "-" {
		file, err := os.Open(name)
		if err != nil {
			return err
		}
		defer file.Close()
		in = file
	}
	clips, err := readClips(in)
	if err != nil {
		return fmt.Errorf("%s: %w", fs.Arg(0), err)
	}
	if f.codec != nil {
		if _, err := exec.LookPath("ffmpeg"); err != nil {
			return errors.New("ffmpeg is missing: brew install ffmpeg, or use -format wav")
		}
	}
	if err := os.MkdirAll(*out, 0o755); err != nil {
		return err
	}
	var todo []clip
	for _, c := range clips {
		if *force || !fileExists(filepath.Join(*out, c.key+f.ext)) {
			todo = append(todo, c)
		}
	}
	if len(todo) == 0 {
		fmt.Fprintf(os.Stderr, "all %d clips are in %s already; -force writes them again\n", len(clips), *out)
		return nil
	}
	voice, err := startSpeech(ctx, cfg)
	if err != nil {
		return err
	}
	defer voice.close()
	voice.speed = *speed

	quieter := 0
	for i, c := range todo {
		pcm, err := voice.clip(ctx, c.text)
		if err != nil {
			return fmt.Errorf("%s: %w", c.key, err)
		}
		pcm = trimSilence(pcm, speechRate, *pad)
		if *loudness != 0 {
			if !normalize(pcm, speechRate, *loudness, clipPeak) {
				quieter++
			}
		}
		path := filepath.Join(*out, c.key+f.ext)
		if err := writeClip(ctx, path, pcm, f, *rate, *bitrate); err != nil {
			return fmt.Errorf("%s: %w", c.key, err)
		}
		fmt.Fprintf(os.Stderr, "%s %-28s %s %s\n", dim(fmt.Sprintf("%3d/%d", i+1, len(todo))), c.key,
			dim(fmt.Sprintf("%4.1fs", float64(len(pcm)/2)/speechRate)), c.text)
	}
	fmt.Fprintf(os.Stderr, "wrote %d clips to %s", len(todo), *out)
	if skipped := len(clips) - len(todo); skipped > 0 {
		fmt.Fprintf(os.Stderr, "; %d were there already", skipped)
	}
	fmt.Fprintln(os.Stderr)
	if quieter > 0 {
		fmt.Fprintf(os.Stderr, "%d clips are quieter than %g LUFS: louder, their peaks would need limiting by more than 6 dB\n", quieter, *loudness)
	}
	return nil
}

// clip speaks text whole, however long, at the speed set on s.
func (s *speech) clip(ctx context.Context, text string) ([]byte, error) {
	var pcm []byte
	for _, part := range chunks(speakable(text, s.link), maxSpeechInput) {
		b, err := s.synth(ctx, part)
		if err != nil {
			return nil, err
		}
		pcm = append(pcm, b...)
	}
	return pcm, nil
}

// writeClip encodes 16-bit PCM at the voice's rate to path, through a
// temporary file, so that an interrupted run leaves no half-written clip.
func writeClip(ctx context.Context, path string, pcm []byte, f clipFormat, rate int, bitrate string) error {
	tmp := filepath.Join(filepath.Dir(path), "."+filepath.Base(path)+".tmp"+f.ext)
	defer os.Remove(tmp)
	if f.codec == nil {
		file, err := os.Create(tmp)
		if err != nil {
			return err
		}
		if err := writeWav(file, pcm, speechRate); err != nil {
			file.Close()
			return err
		}
		if err := file.Close(); err != nil {
			return err
		}
	} else {
		args := []string{"-nostdin", "-loglevel", "error", "-y",
			"-f", "s16le", "-ar", strconv.Itoa(speechRate), "-ac", "1", "-i", "-",
			"-ar", strconv.Itoa(rate), "-b:a", bitrate}
		args = append(append(args, f.codec...), "-map_metadata", "-1", tmp)
		cmd := exec.CommandContext(ctx, "ffmpeg", args...)
		cmd.Stdin = bytes.NewReader(pcm)
		if b, err := cmd.CombinedOutput(); err != nil {
			return fmt.Errorf("ffmpeg: %v: %s", err, strings.TrimSpace(string(b)))
		}
	}
	return os.Rename(tmp, path)
}

// trimSilence cuts the quiet before and after the words of 16-bit PCM,
// keeping pad of it on each side.
func trimSilence(pcm []byte, rate int, pad time.Duration) []byte {
	const quiet = 0.003 // about -50 dBFS, over 10 ms
	n := len(pcm) / 2
	win := rate / 100
	loud := func(i int) bool {
		var sum float64
		for j := i; j < i+win && j < n; j++ {
			v := float64(int16(binary.LittleEndian.Uint16(pcm[2*j:]))) / 32768
			sum += v * v
		}
		return math.Sqrt(sum/float64(win)) > quiet
	}
	first, last := -1, -1
	for i := 0; i < n; i += win {
		if loud(i) {
			if first < 0 {
				first = i
			}
			last = i + win
		}
	}
	if first < 0 {
		return pcm
	}
	p := int(pad.Seconds() * float64(rate))
	first, last = max(first-p, 0), min(last+p, n)
	return pcm[2*first : 2*last]
}

// clipPeak is the highest sample normalize leaves, about -1 dBFS, and
// maxLimit the most normalize lowers a peak to reach its target, 6 dB.
const (
	clipPeak = 0.89
	maxLimit = 2.0
)

// normalize changes the gain of 16-bit PCM, in place, to the loudness target
// in LUFS. Speech peaks on its plosives 15 to 18 dB over its level, so the
// peaks that would go over peak are limited: lowered for a few milliseconds,
// by at most maxLimit. It reports whether the clip reached the target.
func normalize(pcm []byte, rate int, target, peak float64) bool {
	x := make([]float64, len(pcm)/2)
	top := 0.0
	for i := range x {
		x[i] = float64(int16(binary.LittleEndian.Uint16(pcm[2*i:]))) / 32768
		top = max(top, math.Abs(x[i]))
	}
	l := loudness(x, rate)
	if math.IsInf(l, -1) || top == 0 {
		return false
	}
	gain := math.Pow(10, (target-l)/20)
	y := make([]float64, len(x))
	apply := func() {
		gain = min(gain, maxLimit*peak/top)
		for i, v := range x {
			y[i] = v * gain
		}
		limit(y, peak, rate)
	}
	apply()
	// Limiting takes a little of the loudness away: give it back.
	for range 4 {
		d := target - loudness(y, rate)
		if math.Abs(d) < 0.05 {
			break
		}
		gain *= math.Pow(10, d/20)
		apply()
	}
	for i, v := range y {
		binary.LittleEndian.PutUint16(pcm[2*i:], uint16(int16(math.Round(max(-32768, min(32767, v*32768))))))
	}
	return math.Abs(loudness(y, rate)-target) < 0.5
}

// limit lowers x, in place, wherever it would go over ceiling: the gain
// falls over the 2 ms before such a peak and comes back over about 50 ms.
func limit(x []float64, ceiling float64, rate int) {
	n := len(x)
	hold := rate / 500
	g := make([]float64, n)
	for i, v := range x {
		g[i] = 1
		if a := math.Abs(v); a > ceiling {
			g[i] = ceiling / a
		}
	}
	// The lowest gain within hold of each sample, so that the smoothing
	// below starts from a gain that holds for the whole of the peak.
	h := make([]float64, n)
	for i := range h {
		h[i] = 1
		for j := max(0, i-hold); j <= min(n-1, i+hold); j++ {
			h[i] = min(h[i], g[j])
		}
	}
	// Each pass only lowers the gain, so no sample goes over the ceiling.
	release := math.Exp(-1 / (0.05 * float64(rate)))
	for i := 1; i < n; i++ {
		h[i] = min(h[i], 1-(1-h[i-1])*release)
	}
	attack := math.Exp(-1 / float64(hold))
	for i := n - 2; i >= 0; i-- {
		h[i] = min(h[i], 1-(1-h[i+1])*attack)
	}
	for i := range x {
		x[i] *= h[i]
	}
}

// loudness measures mono audio in LUFS, as EBU R 128 does: K-weighted, over
// 400 ms blocks every 100 ms, gated at -70 LUFS and at 10 LU below the
// ungated level. Audio shorter than one block is measured whole.
func loudness(x []float64, rate int) float64 {
	y := kWeight(x, float64(rate))
	block, step := int(0.4*float64(rate)), int(0.1*float64(rate))
	var blocks []float64
	for i := 0; i+block <= len(y); i += step {
		blocks = append(blocks, meanSquare(y[i:i+block]))
	}
	if len(blocks) == 0 {
		blocks = []float64{meanSquare(y)}
	}
	lufs := func(ms float64) float64 { return -0.691 + 10*math.Log10(ms) }
	gated := func(min float64) (float64, int) {
		sum, n := 0.0, 0
		for _, b := range blocks {
			if b > 0 && lufs(b) > min {
				sum += b
				n++
			}
		}
		return sum, n
	}
	sum, n := gated(-70)
	if n == 0 {
		return math.Inf(-1)
	}
	sum, n = gated(lufs(sum/float64(n)) - 10)
	return lufs(sum / float64(n))
}

func meanSquare(y []float64) float64 {
	var s float64
	for _, v := range y {
		s += v * v
	}
	return s / float64(len(y))
}

// kWeight filters x with the two stages of the K weighting of ITU-R BS.1770,
// a high shelf and a high pass, with the coefficients for any sample rate as
// libebur128 derives them.
func kWeight(x []float64, rate float64) []float64 {
	f0, g, q := 1681.974450955533, 3.999843853973347, 0.7071752369554196
	k := math.Tan(math.Pi * f0 / rate)
	vh := math.Pow(10, g/20)
	vb := math.Pow(vh, 0.4996667741545416)
	a0 := 1 + k/q + k*k
	shelf := biquad{
		b: [3]float64{(vh + vb*k/q + k*k) / a0, 2 * (k*k - vh) / a0, (vh - vb*k/q + k*k) / a0},
		a: [3]float64{1, 2 * (k*k - 1) / a0, (1 - k/q + k*k) / a0},
	}
	f0, q = 38.13547087602444, 0.5003270373238773
	k = math.Tan(math.Pi * f0 / rate)
	a0 = 1 + k/q + k*k
	pass := biquad{
		b: [3]float64{1, -2, 1},
		a: [3]float64{1, 2 * (k*k - 1) / a0, (1 - k/q + k*k) / a0},
	}
	return pass.filter(shelf.filter(x))
}

type biquad struct{ b, a [3]float64 }

func (f biquad) filter(x []float64) []float64 {
	y := make([]float64, len(x))
	var x1, x2, y1, y2 float64
	for i, v := range x {
		out := f.b[0]*v + f.b[1]*x1 + f.b[2]*x2 - f.a[1]*y1 - f.a[2]*y2
		x2, x1, y2, y1 = x1, v, y1, out
		y[i] = out
	}
	return y
}
