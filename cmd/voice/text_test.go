package main

import (
	"bytes"
	"encoding/binary"
	"reflect"
	"strings"
	"testing"
)

func TestSentences(t *testing.T) {
	for _, tc := range []struct {
		in   string
		done []string
		rest string
	}{
		{"Hello there. How are", []string{"Hello there."}, " How are"},
		{"It costs 3.5 euros", nil, "It costs 3.5 euros"},
		{"Version 3.", nil, "Version 3."}, // the next piece may be "5"
		{"Really?! Yes. ", []string{"Really?!", "Yes."}, " "},
		{`He said "go." Then left`, []string{`He said "go."`}, " Then left"},
		{"First line\nSecond", []string{"First line"}, "Second"},
		{"Wait… what", []string{"Wait…"}, " what"},
		{"\n\n", nil, ""},
	} {
		done, rest := sentences(tc.in)
		if !reflect.DeepEqual(done, tc.done) || rest != tc.rest {
			t.Errorf("sentences(%q) = %q, %q; want %q, %q", tc.in, done, rest, tc.done, tc.rest)
		}
	}
}

func TestSentencesSplitsALongClauseAtAComma(t *testing.T) {
	long := strings.Repeat("word ", 40) + "and then, " + strings.Repeat("more ", 10)
	done, rest := sentences(long)
	if len(done) != 1 || !strings.HasSuffix(done[0], ",") || strings.TrimSpace(rest) != strings.TrimSpace(strings.Repeat("more ", 10)) {
		t.Fatalf("sentences(long) = %q, %q", done, rest)
	}
}

// TestSentencesStreamed feeds a reply in the small pieces a model streams
// and checks every sentence comes out whole, once.
func TestSentencesStreamed(t *testing.T) {
	reply := "Paris is the capital. It has 2.1 million people! Want more?"
	var got []string
	var pending string
	for i := 0; i < len(reply); i += 3 {
		var done []string
		done, pending = sentences(pending + reply[i:min(i+3, len(reply))])
		got = append(got, done...)
	}
	got = appendTrimmed(got, pending)
	want := []string{"Paris is the capital.", "It has 2.1 million people!", "Want more?"}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %q, want %q", got, want)
	}
}

func TestSpeakable(t *testing.T) {
	for in, want := range map[string]string{
		"**Bold** and *soft* and `code`":      "Bold and soft and code",
		"## A heading":                        "A heading",
		"- an item":                           "an item",
		"2. second item":                      "second item",
		"See [the docs](https://example.com)": "See the docs",
		"Go to https://example.com/x now":     "Go to a link now",
		"plain   text\nhere":                  "plain text here",
	} {
		if got := speakable(in, "a link"); got != want {
			t.Errorf("speakable(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestCleanTranscript(t *testing.T) {
	for in, want := range map[string]string{
		" [BLANK_AUDIO]\n":                 "",
		" (music playing) Hello there.\n":  "Hello there.",
		" Hi. *coughs* What time is it?\n": "Hi. What time is it?",
		" I said (twice) hello.":           "I said (twice) hello.",
	} {
		if got := cleanTranscript(in); got != want {
			t.Errorf("cleanTranscript(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestIsGoodbye(t *testing.T) {
	for lang, said := range map[string][]string{
		"en": {"Goodbye.", "bye bye!", " Stop.", "That's all."},
		"sq": {"Mirupafshim.", "Mirë u pafshim!", "Natën e mirë.", "Kaq."},
	} {
		for _, s := range said {
			if !languageFor(lang).isGoodbye(s) {
				t.Errorf("%s: isGoodbye(%q) = false", lang, s)
			}
		}
	}
	for _, s := range []string{"Stop the music for a second.", "Say goodbye to Anna."} {
		if languageFor("en").isGoodbye(s) {
			t.Errorf("isGoodbye(%q) = true", s)
		}
	}
	if languageFor("sq").isGoodbye("Mirupafshim nesër, por tani më trego diçka.") {
		t.Error("a sentence that only starts with a goodbye ended the conversation")
	}
}

func TestLanguageFor(t *testing.T) {
	if l := languageFor("sq"); l.tts != kokoroShqip || l.whisper != "sq" || l.llm != "gemma4:12b" {
		t.Errorf("sq = %+v", l)
	}
	if l := languageFor("de"); l.whisper != "de" || l.tts != "phonon" {
		t.Errorf("a language without settings of its own should be heard in it and spoken as English: %+v", l)
	}
}

func TestChunks(t *testing.T) {
	text := "One. Two two. Three three three. " + strings.Repeat("x", 30)
	got := chunks(text, 20)
	for _, c := range got {
		if len(c) > 20 {
			t.Errorf("chunk %q is longer than 20 bytes", c)
		}
	}
	if strings.Join(strings.Fields(strings.Join(got, " ")), "") != strings.Join(strings.Fields(text), "") {
		t.Errorf("chunks lost text: %q", got)
	}
	if got[0] != "One. Two two." {
		t.Errorf("first chunk = %q, want whole sentences packed together", got[0])
	}
	if got := chunks("ééééé", 3); strings.Join(got, "") != "ééééé" {
		t.Errorf("chunks cut a rune in half: %q", got)
	}
}

func TestOllamaBase(t *testing.T) {
	for in, want := range map[string]string{
		"":                       "http://127.0.0.1:11434",
		"0.0.0.0":                "http://127.0.0.1:11434",
		":11500":                 "http://127.0.0.1:11500",
		"studio.local:11434":     "http://studio.local:11434",
		"https://ollama.example": "https://ollama.example:11434",
		"http://10.0.0.2:8080/":  "http://10.0.0.2:8080",
	} {
		if got := ollamaBase(in); got != want {
			t.Errorf("ollamaBase(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestWriteWav(t *testing.T) {
	pcm := []byte{1, 0, 2, 0, 3, 0}
	var b bytes.Buffer
	if err := writeWav(&b, pcm, speechRate); err != nil {
		t.Fatal(err)
	}
	wav := b.Bytes()
	if len(wav) != 44+len(pcm) || string(wav[:4]) != "RIFF" || string(wav[8:12]) != "WAVE" || string(wav[36:40]) != "data" {
		t.Fatalf("bad header: % x", wav[:44])
	}
	if rate := binary.LittleEndian.Uint32(wav[24:28]); rate != speechRate {
		t.Errorf("rate = %d", rate)
	}
	if size := binary.LittleEndian.Uint32(wav[40:44]); size != uint32(len(pcm)) {
		t.Errorf("data size = %d", size)
	}
}
