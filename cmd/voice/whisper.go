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

// whisperDir is where setup.sh puts the Whisper models.
func whisperDir() string {
	home, _ := os.UserHomeDir()
	return filepath.Join(home, ".local", "share", "whisper")
}

// defaultWhisperModel is large-v3-turbo, quantized to 8 bits. It is about as
// accurate as large-v3 at a fraction of the time, and 834 MB leaves the
// memory to the chat model.
func defaultWhisperModel() string {
	return filepath.Join(whisperDir(), "ggml-large-v3-turbo-q8_0.bin")
}

// whisperModelFor is the language's own Whisper model when it is installed,
// and the default model otherwise.
func whisperModelFor(l language) string {
	if l.whisperModel != "" {
		if p := filepath.Join(whisperDir(), l.whisperModel); fileExists(p) {
			return p
		}
	}
	return defaultWhisperModel()
}

func fileExists(p string) bool {
	_, err := os.Stat(p)
	return err == nil
}

// server is a helper process that keeps a model loaded for as long as voice
// runs, answering on a local port: whisper-server, or the Albanian voice.
type server struct {
	name   string
	cmd    *exec.Cmd
	url    string
	exited chan error
	log    *tail
}

// startServer runs bin with the arguments args gives for a free port, and
// returns once the process listens there, which it does once its model is
// loaded.
func startServer(ctx context.Context, name, bin string, args func(port int) []string) (*server, error) {
	port, err := freePort()
	if err != nil {
		return nil, err
	}
	addr := net.JoinHostPort("127.0.0.1", strconv.Itoa(port))
	s := &server{name: name, url: "http://" + addr, exited: make(chan error, 1), log: &tail{max: 4 << 10}}
	s.cmd = exec.Command(bin, args(port)...)
	s.cmd.Stdout, s.cmd.Stderr = s.log, s.log
	if err := s.cmd.Start(); err != nil {
		return nil, fmt.Errorf("%s: %w", name, err)
	}
	go func() { s.exited <- s.cmd.Wait() }()
	deadline := time.Now().Add(2 * time.Minute)
	for {
		select {
		case err := <-s.exited:
			return nil, fmt.Errorf("%s stopped (%v):\n%s", name, err, s.log)
		case <-ctx.Done():
			s.close()
			return nil, ctx.Err()
		case <-time.After(100 * time.Millisecond):
		}
		if c, err := net.DialTimeout("tcp", addr, 200*time.Millisecond); err == nil {
			c.Close()
			return s, nil
		}
		if time.Now().After(deadline) {
			s.close()
			return nil, fmt.Errorf("%s did not start in time:\n%s", name, s.log)
		}
	}
}

func (s *server) close() {
	if s == nil || s.cmd.Process == nil {
		return
	}
	s.cmd.Process.Kill()
	<-s.exited
}

// whisperServer keeps a whisper.cpp model loaded for a conversation, so
// each turn is heard without loading the model again.
type whisperServer struct{ *server }

func startWhisper(ctx context.Context, model, lang string) (*whisperServer, error) {
	if _, err := exec.LookPath("whisper-server"); err != nil {
		return nil, fmt.Errorf("no whisper-server: brew install whisper-cpp")
	}
	s, err := startServer(ctx, "whisper-server", "whisper-server", func(port int) []string {
		return []string{"-m", model, "--host", "127.0.0.1", "--port", strconv.Itoa(port), "-l", lang, "-nt"}
	})
	if err != nil {
		return nil, err
	}
	return &whisperServer{s}, nil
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
