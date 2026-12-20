package main

import (
	"regexp"
	"strings"
	"unicode"
	"unicode/utf8"
)

// longClause is how long, in runes, an unfinished sentence may grow before
// it is spoken at its last comma, so a long sentence does not hold up the
// voice.
const longClause = 220

// sentences splits the complete sentences off the front of buf, for speaking
// one at a time while the model still writes, and returns the unfinished
// rest. A sentence ends at a newline, or at . ! ? or … followed by a space;
// a stop with nothing after it yet may be a decimal point ("3.5"), so it
// waits for the next piece.
func sentences(buf string) (done []string, rest string) {
	start := 0
	for i, r := range buf {
		switch {
		case r == '\n':
			done = appendTrimmed(done, buf[start:i])
			start = i + 1
		case strings.ContainsRune(".!?…", r):
			end := i + utf8.RuneLen(r)
			// Closing quotes and brackets belong to the sentence they end.
			for end < len(buf) && strings.ContainsRune(`"')]”’»`, rune(buf[end])) {
				end++
			}
			if end < len(buf) {
				next, _ := utf8.DecodeRuneInString(buf[end:])
				if unicode.IsSpace(next) {
					done = appendTrimmed(done, buf[start:end])
					start = end
				}
			}
		}
	}
	rest = buf[start:]
	if utf8.RuneCountInString(rest) > longClause {
		if i := strings.LastIndexAny(rest, ",;:"); i > 0 {
			done = appendTrimmed(done, rest[:i+1])
			rest = rest[i+1:]
		}
	}
	return done, rest
}

func appendTrimmed(list []string, s string) []string {
	if s = strings.TrimSpace(s); s != "" {
		list = append(list, s)
	}
	return list
}

var (
	reListMarker = regexp.MustCompile(`^\s*(?:[-*•+]|\d+[.)])\s+`)
	reHeading    = regexp.MustCompile(`^\s*#+\s*`)
	reLink       = regexp.MustCompile(`\[([^\]]+)\]\([^)]*\)`)
	reURL        = regexp.MustCompile(`https?://\S+`)
	reMarkup     = regexp.MustCompile("[*_`~|]+")
)

// speakable strips the markdown a model writes out of habit, so the voice
// does not read out asterisks and hashes.
func speakable(s string) string {
	s = reHeading.ReplaceAllString(s, "")
	s = reListMarker.ReplaceAllString(s, "")
	s = reLink.ReplaceAllString(s, "$1")
	s = reURL.ReplaceAllString(s, "a link")
	s = reMarkup.ReplaceAllString(s, "")
	return strings.Join(strings.Fields(s), " ")
}

// reNonSpeech matches the notes Whisper writes for sounds that are not
// words: [BLANK_AUDIO], [Music], (laughs), *coughs*.
var reNonSpeech = regexp.MustCompile(`\[[^\]]*\]|\((?i:[^)]*(?:music|applause|laugh|silence|inaudible|noise|cough|sigh|blank)[^)]*)\)|\*[^*]*\*`)

// cleanTranscript drops Whisper's sound notes and joins its lines.
func cleanTranscript(s string) string {
	s = reNonSpeech.ReplaceAllString(s, " ")
	return strings.Join(strings.Fields(s), " ")
}

// isGoodbye reports whether what was heard asks to end the conversation.
func isGoodbye(s string) bool {
	s = strings.ToLower(strings.TrimFunc(s, func(r rune) bool { return !unicode.IsLetter(r) }))
	switch s {
	case "goodbye", "good bye", "bye", "bye bye", "stop", "quit", "exit", "that's all", "thats all":
		return true
	}
	return false
}

// chunks splits text into pieces small enough for one speech request,
// breaking at sentences where it can.
func chunks(text string, max int) []string {
	parts, rest := sentences(text + "\n")
	parts = appendTrimmed(parts, rest)
	var out []string
	var cur strings.Builder
	flush := func() {
		if cur.Len() > 0 {
			out = append(out, cur.String())
			cur.Reset()
		}
	}
	for _, p := range parts {
		for len(p) > max { // one sentence longer than a request: cut it at a space
			cut := strings.LastIndexByte(p[:max], ' ')
			if cut <= 0 {
				cut = max
				for !utf8.RuneStart(p[cut]) {
					cut--
				}
			}
			flush()
			out = append(out, strings.TrimSpace(p[:cut]))
			p = strings.TrimSpace(p[cut:])
		}
		if cur.Len() > 0 && cur.Len()+1+len(p) > max {
			flush()
		}
		if cur.Len() > 0 {
			cur.WriteByte(' ')
		}
		cur.WriteString(p)
	}
	flush()
	return out
}
