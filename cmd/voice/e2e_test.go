package main

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// TestSpeakAndHear speaks a sentence with Phonon and hears it back through
// the same whisper-server a conversation uses: the whole chain but the
// microphone and the chat model. It runs only where Ollama, Phonon,
// whisper.cpp and the model are installed; go test -short skips it.
func TestSpeakAndHear(t *testing.T) {
	if testing.Short() {
		t.Skip("needs Ollama, Phonon and whisper.cpp")
	}
	model := env("VOICE_WHISPER_MODEL", defaultWhisperModel())
	if _, err := os.Stat(model); err != nil {
		t.Skip("no whisper model:", model)
	}
	for _, bin := range []string{"whisper-server", "ffmpeg"} {
		if _, err := exec.LookPath(bin); err != nil {
			t.Skip("no", bin)
		}
	}
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
	defer cancel()
	o := newOllama()
	if _, ok, err := o.show(ctx, "phonon"); err != nil || !ok {
		t.Skip("no phonon in Ollama")
	}

	const said = "The quick brown fox jumps over the lazy dog."
	pcm, err := o.speech(ctx, "phonon", "", said, delivery{})
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	spoken := filepath.Join(dir, "spoken.wav")
	f, err := os.Create(spoken)
	if err != nil {
		t.Fatal(err)
	}
	if err := writeWav(f, pcm, speechRate); err != nil {
		t.Fatal(err)
	}
	f.Close()
	wav := filepath.Join(dir, "16k.wav")
	if err := toWav16k(ctx, spoken, wav); err != nil {
		t.Fatal(err)
	}

	w, err := startWhisper(ctx, model, "en")
	if err != nil {
		t.Fatal(err)
	}
	defer w.close()
	heard, err := w.transcribe(ctx, wav)
	if err != nil {
		t.Fatal(err)
	}
	norm := func(s string) string {
		return strings.Join(strings.FieldsFunc(strings.ToLower(s), func(r rune) bool {
			return !('a' <= r && r <= 'z')
		}), " ")
	}
	if norm(cleanTranscript(heard)) != norm(said) {
		t.Fatalf("said %q, heard %q", said, heard)
	}
}
