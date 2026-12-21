package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"strings"
)

// keepAlive holds a model in memory between turns, so a reply does not wait
// for the model to load again.
const keepAlive = "15m"

type message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type ollama struct {
	base string
	http *http.Client
	name string // what errors call it, when it is not Ollama but serves its API
}

func (o *ollama) label() string {
	if o.name != "" {
		return o.name
	}
	return "ollama"
}

func newOllama() *ollama {
	return &ollama{base: ollamaBase(os.Getenv("OLLAMA_HOST")), http: http.DefaultClient}
}

// ollamaBase turns OLLAMA_HOST, in any of the forms Ollama itself accepts
// ("", "0.0.0.0", ":11434", "host:port", "http://host"), into a URL to dial.
func ollamaBase(host string) string {
	if host == "" {
		host = "127.0.0.1:11434"
	}
	if !strings.Contains(host, "://") {
		host = "http://" + host
	}
	u, err := url.Parse(host)
	if err != nil {
		return "http://127.0.0.1:11434"
	}
	h, p := u.Hostname(), u.Port()
	if h == "" || h == "0.0.0.0" || h == "::" {
		h = "127.0.0.1"
	}
	if p == "" {
		p = "11434"
	}
	u.Host = net.JoinHostPort(h, p)
	return strings.TrimRight(u.String(), "/")
}

func (o *ollama) post(ctx context.Context, path string, body any) (*http.Response, error) {
	b, err := json.Marshal(body)
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, o.base+path, bytes.NewReader(b))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := o.http.Do(req)
	if err != nil {
		if o.name != "" {
			return nil, fmt.Errorf("%s at %s: %w", o.name, o.base, err)
		}
		return nil, fmt.Errorf("ollama at %s: %w (is Ollama running?)", o.base, err)
	}
	if resp.StatusCode/100 != 2 {
		defer resp.Body.Close()
		return nil, apiError(o.label(), resp)
	}
	return resp, nil
}

// apiError reads the message out of an error body, in Ollama's own shape
// ({"error": "..."}) or the OpenAI one ({"error": {"message": "..."}}).
func apiError(name string, resp *http.Response) error {
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, 64<<10))
	var plain struct {
		Error string `json:"error"`
	}
	if json.Unmarshal(raw, &plain) == nil && plain.Error != "" {
		return fmt.Errorf("%s: %s", name, plain.Error)
	}
	var openai struct {
		Error struct {
			Message string `json:"message"`
		} `json:"error"`
	}
	if json.Unmarshal(raw, &openai) == nil && openai.Error.Message != "" {
		return fmt.Errorf("%s: %s", name, openai.Error.Message)
	}
	return fmt.Errorf("%s: %s: %s", name, resp.Status, strings.TrimSpace(string(raw)))
}

// chatOptions are sent with every request for the chat model, the warm-up
// included: a request with other options makes Ollama load the model again.
func chatOptions(numCtx int) map[string]any {
	return map[string]any{"num_ctx": numCtx}
}

// chat streams the model's reply, handing each piece to onPiece as it comes,
// and returns the whole reply. Thinking is off: a spoken answer should start
// at once, not after the model has reasoned in silence.
func (o *ollama) chat(ctx context.Context, model string, numCtx int, msgs []message, onPiece func(string)) (string, error) {
	resp, err := o.post(ctx, "/api/chat", map[string]any{
		"model":      model,
		"messages":   msgs,
		"stream":     true,
		"think":      false,
		"keep_alive": keepAlive,
		"options":    chatOptions(numCtx),
	})
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	var reply strings.Builder
	dec := json.NewDecoder(resp.Body)
	for {
		var chunk struct {
			Message message `json:"message"`
			Done    bool    `json:"done"`
			Error   string  `json:"error"`
		}
		if err := dec.Decode(&chunk); errors.Is(err, io.EOF) {
			break
		} else if err != nil {
			return reply.String(), err
		}
		if chunk.Error != "" {
			return reply.String(), fmt.Errorf("ollama: %s", chunk.Error)
		}
		if c := chunk.Message.Content; c != "" {
			reply.WriteString(c)
			onPiece(c)
		}
		if chunk.Done {
			break
		}
	}
	return reply.String(), nil
}

// load readies the chat model ahead of the first question. A one-word
// reply to the system prompt loads the model, compiles it for the GPU and
// caches the prompt, all of which would otherwise delay the first answer.
func (o *ollama) load(ctx context.Context, model string, numCtx int, system string) error {
	opts := chatOptions(numCtx)
	opts["num_predict"] = 1
	resp, err := o.post(ctx, "/api/chat", map[string]any{
		"model":      model,
		"messages":   []message{{Role: "system", Content: system}, {Role: "user", Content: "Hi"}},
		"stream":     false,
		"think":      false,
		"keep_alive": keepAlive,
		"options":    opts,
	})
	if err != nil {
		return err
	}
	io.Copy(io.Discard, resp.Body)
	return resp.Body.Close()
}

// maxSpeechInput is the most text /v1/audio/speech takes in one request.
const maxSpeechInput = 4096

// speech synthesizes text into raw PCM: 16-bit little-endian, mono, 24 kHz.
func (o *ollama) speech(ctx context.Context, model, voice, text string, d delivery) ([]byte, error) {
	body := map[string]any{"model": model, "input": text, "response_format": "pcm"}
	if voice != "" {
		body["voice"] = voice
	}
	if d.speed != 0 && d.speed != 1 {
		body["speed"] = d.speed
	}
	if d.pitch != 0 {
		body["pitch"] = d.pitch
	}
	if d.pitchRange != 0 && d.pitchRange != 1 {
		body["pitch_range"] = d.pitchRange
	}
	resp, err := o.post(ctx, "/v1/audio/speech", body)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	return io.ReadAll(resp.Body)
}

// show returns a model's details, or ok false when Ollama does not have it.
func (o *ollama) show(ctx context.Context, model string) (info map[string]any, ok bool, err error) {
	resp, err := o.post(ctx, "/api/show", map[string]any{"model": model})
	if err != nil {
		if strings.Contains(err.Error(), "not found") {
			return nil, false, nil
		}
		return nil, false, err
	}
	defer resp.Body.Close()
	if err := json.NewDecoder(resp.Body).Decode(&info); err != nil {
		return nil, false, err
	}
	return info, true, nil
}
