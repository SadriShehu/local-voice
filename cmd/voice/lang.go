package main

import (
	"strings"
	"unicode"
)

// A language is the set of models and words that work best for it: the
// Whisper model and language code that hear it, the chat model that writes it
// best, the voice that speaks it, and the words that end a conversation.
type language struct {
	whisper      string // Whisper's language code
	whisperModel string // file under ~/.local/share/whisper, tried before the default model
	llm          string
	tts          string
	voice        string
	system       string
	goodbyes     []string
	bye          string // said when the conversation ends
	link         string // said in place of a URL
}

// kokoroShqip names the Albanian voice, served by voice's own speech server
// rather than Ollama.
const kokoroShqip = "kokoro-shqip"

var languages = map[string]language{
	"en": {
		whisper: "en",
		llm:     "qwen3.5:9b",
		tts:     "phonon",
		system: `You are a helpful voice assistant running entirely on the user's own computer.
Everything you write is read aloud by a text-to-speech voice, so write the way people talk:
plain sentences only, with no markdown, lists, headings, tables, code blocks, links or emoji.
Keep answers to one to three sentences unless the user asks for more.
The user's words come from speech recognition and may contain mistakes; if something seems
misheard, go with the most sensible reading, or ask a short question.`,
		goodbyes: []string{"goodbye", "good bye", "bye", "bye bye", "stop", "quit", "exit", "that's all", "thats all"},
		bye:      "Goodbye.",
		link:     "a link",
	},
	// Albanian: Gemma 4 writes it far better than Qwen 3.5 at the same size,
	// Phonon does not speak it, and stock Whisper hears it poorly.
	"sq": {
		whisper:      "sq",
		whisperModel: "ggml-large-v3-turbo-sq-q8_0.bin",
		llm:          "gemma4:12b",
		tts:          kokoroShqip,
		voice:        "agon",
		system: `Ti je një asistent zanor i dobishëm që punon tërësisht në kompjuterin e përdoruesit.
Gjithçka që shkruan lexohet me zë, prandaj shkruaj ashtu siç flasin njerëzit:
vetëm fjali të thjeshta, pa markdown, lista, tituj, tabela, kod, lidhje ose emoji.
Përgjigju gjithmonë në shqip standarde, me drejtshkrim të saktë, në një deri në tri fjali,
përveç kur përdoruesi kërkon më shumë.
Fjalët e përdoruesit vijnë nga njohja e të folurit dhe mund të kenë gabime; nëse diçka duket
e dëgjuar gabim, merre në kuptimin më të arsyeshëm ose bëj një pyetje të shkurtër.`,
		goodbyes: []string{"mirupafshim", "mirë u pafshim", "mirë upafshim", "natën e mirë", "ndal", "mjafton", "kaq", "kaq ishte", "stop"},
		bye:      "Mirupafshim.",
		link:     "një lidhje",
	},
}

// languageFor returns the settings for a language code. A language without
// settings of its own is heard with that code and otherwise handled as
// English: the default models, which still answer in many languages.
func languageFor(code string) language {
	if l, ok := languages[code]; ok {
		return l
	}
	l := languages["en"]
	l.whisper = code
	return l
}

// isGoodbye reports whether what was heard asks to end the conversation.
func (l language) isGoodbye(s string) bool {
	s = strings.ToLower(strings.TrimFunc(s, func(r rune) bool { return !unicode.IsLetter(r) }))
	for _, g := range l.goodbyes {
		if s == g {
			return true
		}
	}
	return false
}
