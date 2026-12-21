package main

import (
	"bytes"
	"context"
	_ "embed"
	"fmt"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"syscall"
)

// speech is where text goes to be spoken: one of Ollama's speech models, or
// the Albanian voice, which voice serves itself with the same API.
type speech struct {
	client       *ollama
	model, voice string
	link         string
	delivery     delivery
	server       *server
}

// delivery is how a voice speaks. The zero value, like speed 1, pitch 0 and
// pitch range 1, is the voice as it is. Only the Albanian voices take it.
type delivery struct {
	speed      float64 // 0.85 is slower
	pitch      float64 // semitones higher
	pitchRange float64 // how far the voice rises and falls, as a share of its own
}

func startSpeech(ctx context.Context, cfg *config) (*speech, error) {
	s := &speech{client: newOllama(), model: cfg.tts, voice: cfg.voice, link: cfg.language.link, delivery: cfg.delivery}
	if cfg.tts == kokoroShqip {
		srv, err := startShqip(ctx)
		if err != nil {
			return nil, err
		}
		s.server = srv
		s.client = &ollama{base: srv.url, http: http.DefaultClient, name: "the Albanian voice"}
	}
	return s, nil
}

func (s *speech) synth(ctx context.Context, text string) ([]byte, error) {
	return s.client.speech(ctx, s.model, s.voice, text, s.delivery)
}

func (s *speech) close() { s.server.close() }

// speaker starts a speaker that speaks through s.
func (s *speech) speaker(ctx context.Context) (*speaker, error) {
	sp, err := newSpeaker(ctx, s.synth)
	if err != nil {
		return nil, err
	}
	sp.link = s.link
	return sp, nil
}

//go:embed shqip_tts.py
var shqipScript []byte

// dataDir holds what setup.sh installs for voice besides the Whisper models:
// the Python environment and the Albanian voice.
func dataDir() string {
	home, _ := os.UserHomeDir()
	return filepath.Join(home, ".local", "share", "local-voice")
}

func shqipPython() string   { return filepath.Join(dataDir(), "venv", "bin", "python") }
func shqipModelDir() string { return filepath.Join(dataDir(), "kokoro-shqip") }

// writeShqipScript puts the voice server built into voice where its Python
// runs it, when it is not there already.
func writeShqipScript() (string, error) {
	script := filepath.Join(dataDir(), "shqip_tts.py")
	if old, err := os.ReadFile(script); err != nil || !bytes.Equal(old, shqipScript) {
		if err := os.WriteFile(script, shqipScript, 0o644); err != nil {
			return "", err
		}
	}
	return script, nil
}

// shqipVoices lists the Albanian voices that are installed, as the voice
// server finds them: Kokoro shqip's own, then the women's voices.
func shqipVoices(ctx context.Context) ([]string, error) {
	if err := shqipInstalled(); err != nil {
		return nil, err
	}
	script, err := writeShqipScript()
	if err != nil {
		return nil, err
	}
	out, err := exec.CommandContext(ctx, shqipPython(), "-I", script, "--model-dir", shqipModelDir(), "--voices").Output()
	if err != nil {
		return nil, fmt.Errorf("listing the Albanian voices: %w", err)
	}
	return strings.Fields(string(out)), nil
}

// shqipInstalled reports what is missing for the Albanian voice, if anything.
func shqipInstalled() error {
	for _, p := range []string{shqipPython(), filepath.Join(shqipModelDir(), "onnx", "llafazani_decoder.onnx"),
		filepath.Join(shqipModelDir(), "albanian_text.py")} {
		if !fileExists(p) {
			return fmt.Errorf("the Albanian voice is not installed (no %s): ./setup.sh --shqip", p)
		}
	}
	return nil
}

// startShqip starts the Albanian voice: the server script built into voice,
// run by setup.sh's Python with the model it downloaded.
func startShqip(ctx context.Context) (*server, error) {
	if err := shqipInstalled(); err != nil {
		return nil, err
	}
	script, err := writeShqipScript()
	if err != nil {
		return nil, err
	}
	return startServer(ctx, "the Albanian voice", shqipPython(), func(port int) []string {
		// -I: Python imports nothing from the current directory or the
		// environment; the server adds the model's own directory itself.
		return []string{"-I", script, "--model-dir", shqipModelDir(), "--port", strconv.Itoa(port),
			"--threads", strconv.Itoa(performanceCores())}
	})
}

// performanceCores is how many fast cores the Mac has: the voice runs on
// the CPU, and the efficiency cores only slow it down.
func performanceCores() int {
	if n, err := syscall.SysctlUint32("hw.perflevel0.physicalcpu"); err == nil && n > 0 {
		return int(n)
	}
	return max(1, runtime.NumCPU()/2)
}
