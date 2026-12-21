package main

import (
	"encoding/binary"
	"math"
	"strings"
	"testing"
	"time"
)

func TestReadClips(t *testing.T) {
	got, err := readClips(strings.NewReader(`{"solar-launch": "Erdhi nata! Preke raketën!", "count-3": "Tre!", "a_b.c": "x"}`))
	if err != nil {
		t.Fatal(err)
	}
	want := []clip{{"solar-launch", "Erdhi nata! Preke raketën!"}, {"count-3", "Tre!"}, {"a_b.c", "x"}}
	if len(got) != len(want) {
		t.Fatalf("got %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("clip %d = %v, want %v: JSON keeps its order", i, got[i], want[i])
		}
	}

	got, err = readClips(strings.NewReader("# the space game\n\nsolar-launch\tErdhi nata!\n count-3 \t Tre! \n"))
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 || got[1] != (clip{"count-3", "Tre!"}) {
		t.Errorf("TSV: got %v", got)
	}

	for _, bad := range []string{
		`{"../escape": "x"}`,
		`{"a/b": "x"}`,
		`{".hidden": "x"}`,
		`{"a": "x", "a": "y"}`,
		`{"a": ""}`,
		`{"a": 3}`,
		"no tab here",
	} {
		if _, err := readClips(strings.NewReader(bad)); err == nil {
			t.Errorf("readClips(%q) = nil error, want one", bad)
		}
	}
}

// sine makes 16-bit PCM of a tone whose RMS level is rms dBFS, with silence
// before and after.
func sine(rate int, hz, rms float64, quiet, tone time.Duration) []byte {
	amp := math.Pow(10, rms/20) * math.Sqrt2
	q, n := int(quiet.Seconds()*float64(rate)), int(tone.Seconds()*float64(rate))
	pcm := make([]byte, 2*(2*q+n))
	for i := 0; i < n; i++ {
		v := amp * math.Sin(2*math.Pi*hz*float64(i)/float64(rate))
		binary.LittleEndian.PutUint16(pcm[2*(q+i):], uint16(int16(math.Round(v*32767))))
	}
	return pcm
}

func samples(pcm []byte) []float64 {
	x := make([]float64, len(pcm)/2)
	for i := range x {
		x[i] = float64(int16(binary.LittleEndian.Uint16(pcm[2*i:]))) / 32768
	}
	return x
}

func TestLoudness(t *testing.T) {
	// BS.1770's own check: a 997 Hz tone measures its RMS level, in LUFS, on one channel.
	for _, rate := range []int{24000, 48000} {
		for _, rms := range []float64{-20, -30} {
			got := loudness(samples(sine(rate, 997, rms, 0, 2*time.Second)), rate)
			if math.Abs(got-rms) > 0.1 {
				t.Errorf("%d Hz, tone at %g dBFS: %.2f LUFS, want %g", rate, rms, got, rms)
			}
		}
	}
	// Silence is gated away, but the blocks across the edges of the tone pass
	// the gates: of the 13 blocks that hear the tone, 6 hear a quarter, half
	// or three quarters of it, which leaves 10/13 of its power, -1.14 dB.
	got := loudness(samples(sine(24000, 997, -20, time.Second, time.Second)), 24000)
	if math.Abs(got+21.14) > 0.1 {
		t.Errorf("tone with pauses: %.2f LUFS, want -21.14", got)
	}
	if got := loudness(make([]float64, 24000), 24000); !math.IsInf(got, -1) {
		t.Errorf("silence: %v, want -Inf", got)
	}
	// Shorter than a block: measured whole.
	got = loudness(samples(sine(24000, 997, -20, 0, 300*time.Millisecond)), 24000)
	if math.Abs(got+20) > 0.3 {
		t.Errorf("300 ms tone: %.2f LUFS, want -20", got)
	}
}

func TestNormalize(t *testing.T) {
	pcm := sine(24000, 997, -30, 0, time.Second)
	if !normalize(pcm, 24000, -17, clipPeak) {
		t.Error("a quiet tone should reach -17 LUFS")
	}
	if got := loudness(samples(pcm), 24000); math.Abs(got+17) > 0.1 {
		t.Errorf("after normalize: %.2f LUFS, want -17", got)
	}
	// A tone's peak is 3 dB over its RMS level: at -3 LUFS every peak would
	// go over the top, and limiting all of them cannot make it that loud.
	pcm = sine(24000, 997, -30, 0, time.Second)
	if normalize(pcm, 24000, -3, clipPeak) {
		t.Error("a tone cannot reach -3 LUFS under the ceiling, but normalize says it did")
	}
	if top := peakOf(samples(pcm)); top > clipPeak+0.001 {
		t.Errorf("peak %.3f, want at most %.2f", top, clipPeak)
	}

	// Speech: a level tone with a plosive, 5 ms at 18 dB over the level. At
	// -17 LUFS the plosive would peak at +4 dBFS; limited, it reaches -17
	// LUFS with its peak under the ceiling, and the rest of it untouched.
	x := samples(sine(24000, 300, -30, 0, time.Second))
	for i := 12000; i < 12120; i++ {
		x[i] *= math.Pow(10, 18.0/20)
	}
	pcm = make([]byte, 2*len(x))
	for i, v := range x {
		binary.LittleEndian.PutUint16(pcm[2*i:], uint16(int16(math.Round(v*32767))))
	}
	if !normalize(pcm, 24000, -17, clipPeak) {
		t.Errorf("speech with a plosive: %.2f LUFS, want -17", loudness(samples(pcm), 24000))
	}
	y := samples(pcm)
	if top := peakOf(y); top > clipPeak+0.001 {
		t.Errorf("speech with a plosive: peak %.3f, want at most %.2f", top, clipPeak)
	}
	if early, late := peakOf(y[:6000]), peakOf(y[18000:]); math.Abs(early-late) > 0.002 {
		t.Errorf("the gain away from the plosive changed: %.3f before it, %.3f after", early, late)
	}
	silence := make([]byte, 4800)
	if normalize(silence, 24000, -17, clipPeak) {
		t.Error("silence cannot reach a loudness")
	}
}

func peakOf(x []float64) float64 {
	top := 0.0
	for _, v := range x {
		top = math.Max(top, math.Abs(v))
	}
	return top
}

func TestTrimSilence(t *testing.T) {
	pcm := sine(24000, 440, -20, 700*time.Millisecond, 500*time.Millisecond)
	got := trimSilence(pcm, 24000, 50*time.Millisecond)
	secs := float64(len(got)/2) / 24000
	if secs < 0.59 || secs > 0.63 {
		t.Errorf("trimmed to %.3f s, want the 0.5 s tone and 50 ms on each side", secs)
	}
	silence := make([]byte, 4800)
	if got := trimSilence(silence, 24000, 50*time.Millisecond); len(got) != len(silence) {
		t.Errorf("all silence: kept %d of %d bytes, want all of it", len(got), len(silence))
	}
}

func TestDeliveryNeedsTheAlbanianVoice(t *testing.T) {
	for _, tc := range []struct {
		args []string
		ok   bool
	}{
		{[]string{"-lang", "sq", "-pitch", "6", "-range", "1.8", "-speed", "0.9"}, true},
		{[]string{"-lang", "en"}, true},
		{[]string{"-lang", "en", "-speed", "1"}, true},
		{[]string{"-lang", "en", "-pitch", "6"}, false},
		{[]string{"-lang", "en", "-range", "2"}, false},
		{[]string{"-lang", "en", "-speed", "0.9"}, false},
		{[]string{"-lang", "en", "-tts", "kokoro-shqip", "-pitch", "6"}, true},
	} {
		cfg := &config{}
		fs := newFlags("test", "")
		cfg.flags(fs, false, true, false)
		err := cfg.parse(fs, tc.args)
		if (err == nil) != tc.ok {
			t.Errorf("%v: error %v, want ok %v", tc.args, err, tc.ok)
		}
	}
}
