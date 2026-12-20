package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"mime/multipart"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"
)

// defaultWhisperModel is where setup.sh puts the model: large-v3-turbo,
// quantized to 8 bits. It is about as accurate as large-v3 at a fraction of
// the time, and 834 MB leaves the memory to the chat model.
func defaultWhisperModel() string {
	home, _ := os.UserHomeDir()
	return filepath.Join(home, ".local", "share", "whisper", "ggml-large-v3-turbo-q8_0.bin")
}

// whisperServer keeps a whisper.cpp model loaded for a conversation, so
// each turn is heard without loading the model again.
type whisperServer struct {
	cmd    *exec.Cmd
	url    string
	exited chan error
	log    *tail
}

func startWhisper(ctx context.Context, model, lang string) (*whisperServer, error) {
	port, err := freePort()
	if err != nil {
		return nil, err
	}
	addr := net.JoinHostPort("127.0.0.1", strconv.Itoa(port))
	w := &whisperServer{url: "http://" + addr, exited: make(chan error, 1), log: &tail{max: 4 << 10}}
	w.cmd = exec.Command("whisper-server", "-m", model, "--host", "127.0.0.1", "--port", strconv.Itoa(port), "-l", lang, "-nt")
	w.cmd.Stdout, w.cmd.Stderr = w.log, w.log
	if err := w.cmd.Start(); err != nil {
		return nil, fmt.Errorf("whisper-server: %w (brew install whisper-cpp)", err)
	}
	go func() { w.exited <- w.cmd.Wait() }()

	// The server listens once its model is loaded.
	deadline := time.Now().Add(2 * time.Minute)
	for {
		select {
		case err := <-w.exited:
			return nil, fmt.Errorf("whisper-server stopped (%v):\n%s", err, w.log)
		case <-ctx.Done():
			w.close()
			return nil, ctx.Err()
		case <-time.After(100 * time.Millisecond):
		}
		if c, err := net.DialTimeout("tcp", addr, 200*time.Millisecond); err == nil {
			c.Close()
			return w, nil
		}
		if time.Now().After(deadline) {
			w.close()
			return nil, fmt.Errorf("whisper-server did not start in time:\n%s", w.log)
		}
	}
}

func (w *whisperServer) transcribe(ctx context.Context, wav string) (string, error) {
	f, err := os.Open(wav)
	if err != nil {
		return "", err
	}
	defer f.Close()
	var body bytes.Buffer
	mw := multipart.NewWriter(&body)
	part, _ := mw.CreateFormFile("file", filepath.Base(wav))
	if _, err := io.Copy(part, f); err != nil {
		return "", err
	}
	mw.WriteField("response_format", "json")
	mw.WriteField("temperature", "0.0")
	mw.Close()

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, w.url+"/inference", &body)
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", mw.FormDataContentType())
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return "", fmt.Errorf("whisper-server: %w", err)
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(resp.Body)
	var out struct {
		Text  string `json:"text"`
		Error string `json:"error"`
	}
	if err := json.Unmarshal(raw, &out); err != nil {
		return "", fmt.Errorf("whisper-server: %s: %s", resp.Status, strings.TrimSpace(string(raw)))
	}
	if out.Error != "" {
		return "", fmt.Errorf("whisper-server: %s", out.Error)
	}
	return out.Text, nil
}

func (w *whisperServer) close() {
	if w == nil || w.cmd.Process == nil {
		return
	}
	w.cmd.Process.Kill()
	<-w.exited
}

// whisperOnce transcribes one 16 kHz WAV file with whisper-cli, for a
// single recording, where starting a server would not pay off.
func whisperOnce(ctx context.Context, model, lang, wav string) (string, error) {
	var stderr tail
	stderr.max = 4 << 10
	cmd := exec.CommandContext(ctx, "whisper-cli", "-m", model, "-l", lang, "-nt", "-np", "-f", wav)
	cmd.Stderr = &stderr
	out, err := cmd.Output()
	if err != nil {
		return "", fmt.Errorf("whisper-cli: %w\n%s", err, &stderr)
	}
	return string(out), nil
}

// toWav16k converts any audio or video file to what Whisper reads: 16 kHz
// mono 16-bit WAV.
func toWav16k(ctx context.Context, in, out string) error {
	cmd := exec.CommandContext(ctx, "ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", in,
		"-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", out)
	if msg, err := cmd.CombinedOutput(); err != nil {
		return fmt.Errorf("ffmpeg: %w: %s", err, strings.TrimSpace(string(msg)))
	}
	return nil
}

func freePort() (int, error) {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return 0, err
	}
	defer l.Close()
	return l.Addr().(*net.TCPAddr).Port, nil
}

// tail keeps the last max bytes written to it: a child's log, to show when
// it fails.
type tail struct {
	mu  sync.Mutex
	buf []byte
	max int
}

func (t *tail) Write(p []byte) (int, error) {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.buf = append(t.buf, p...)
	if len(t.buf) > t.max {
		t.buf = t.buf[len(t.buf)-t.max:]
	}
	return len(p), nil
}

func (t *tail) String() string {
	t.mu.Lock()
	defer t.mu.Unlock()
	return strings.TrimSpace(string(t.buf))
}
