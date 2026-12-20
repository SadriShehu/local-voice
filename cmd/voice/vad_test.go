package main

import (
	"encoding/binary"
	"math"
	"testing"
)

// feed pushes n frames of the same loudness and returns the events, by the
// frame they came on.
func feed(d *detector, rms float64, n int, events map[vadEvent]int, at *int) {
	for i := 0; i < n; i++ {
		*at++
		if ev := d.push(rms); ev != vadNone {
			events[ev] = *at
		}
	}
}

func opts() recordOpts { return recordOpts{silence: 1.2, max: 60} }

// The levels measured on a MacBook Pro microphone at 31% input volume: a
// room at about -72 dBFS, and quiet speech well below the 2% sox threshold
// the first version used.
const (
	quietRoom   = 0.00025
	quietSpeech = 0.004
)

func TestDetectorHearsQuietSpeechInAQuietRoom(t *testing.T) {
	d := newDetector(opts())
	ev, at := map[vadEvent]int{}, 0
	feed(d, quietRoom, 50, ev, &at)    // a second of room
	feed(d, quietSpeech, 100, ev, &at) // two seconds of speech
	feed(d, quietRoom, 80, ev, &at)    // then quiet
	if ev[vadStarted] != 50+startFrames {
		t.Errorf("started at frame %d, want %d", ev[vadStarted], 50+startFrames)
	}
	if want := 150 + d.pauseFrames; ev[vadEnded] != want {
		t.Errorf("ended at frame %d, want %d (after a %d-frame pause)", ev[vadEnded], want, d.pauseFrames)
	}
}

// TestDetectorEndsInAFlickeringRoom replays what a MacBook microphone heard
// after a sentence: room noise whose frames flicker up past the old stop
// line. The first version waited for a pause that never came.
func TestDetectorEndsInAFlickeringRoom(t *testing.T) {
	d := newDetector(opts())
	ev, at := map[vadEvent]int{}, 0
	feed(d, quietRoom, 50, ev, &at)
	feed(d, 0.03, 100, ev, &at) // a sentence at -30 dB
	for i := 0; i < 150; i++ {  // then the room, at -72 dB with a blip at -62 dB every third frame
		level := quietRoom
		if i%3 == 0 {
			level = 0.0008
		}
		feed(d, level, 1, ev, &at)
	}
	if ev[vadEnded] == 0 {
		t.Fatalf("speech never ended in a flickering room: %v", ev)
	}
	if late := ev[vadEnded] - 150 - d.pauseFrames; late > 2 {
		t.Errorf("ended %d frames after the pause", late)
	}
}

func TestDetectorWaitsThroughAShortBreath(t *testing.T) {
	d := newDetector(opts())
	ev, at := map[vadEvent]int{}, 0
	feed(d, quietRoom, 50, ev, &at)
	feed(d, quietSpeech, 50, ev, &at)
	feed(d, quietRoom, d.pauseFrames/2, ev, &at) // a breath, shorter than the pause
	feed(d, quietSpeech, 50, ev, &at)
	feed(d, quietRoom, d.pauseFrames+5, ev, &at)
	if ev[vadEnded] != at-5 {
		t.Errorf("ended at %d, want %d: one utterance through the breath", ev[vadEnded], at-5)
	}
}

func TestDetectorIgnoresAClick(t *testing.T) {
	d := newDetector(opts())
	ev, at := map[vadEvent]int{}, 0
	feed(d, quietRoom, 50, ev, &at)
	feed(d, 0.05, startFrames-1, ev, &at) // too short to start
	feed(d, quietRoom, 20, ev, &at)
	feed(d, 0.05, minVoiced-2, ev, &at) // starts, but too short to be speech
	feed(d, quietRoom, 80, ev, &at)
	if _, ok := ev[vadEnded]; ok {
		t.Errorf("a click ended an utterance: %v", ev)
	}
	if _, ok := ev[vadDiscarded]; !ok {
		t.Errorf("the longer click was not discarded: %v", ev)
	}
}

func TestDetectorWorksNextToAFan(t *testing.T) {
	d := newDetector(opts())
	ev, at := map[vadEvent]int{}, 0
	fan := 0.01 // as loud as quiet speech: a fixed threshold would never stop
	feed(d, fan, 50, ev, &at)
	feed(d, fan*8, 50, ev, &at) // speech over the fan
	feed(d, fan, 80, ev, &at)
	if ev[vadEnded] == 0 {
		t.Errorf("speech over a fan was not heard, or never ended: %v", ev)
	}
}

func TestDetectorFollowsARoomGettingLouder(t *testing.T) {
	d := newDetector(opts())
	ev, at := map[vadEvent]int{}, 0
	feed(d, quietRoom, 50, ev, &at)
	// The room gets 40 times louder over 15 seconds: no speech in that.
	for level := quietRoom; level < 0.01; level *= 1.005 {
		feed(d, level, 1, ev, &at)
	}
	if len(ev) != 0 {
		t.Fatalf("a slowly rising room was taken for speech: %v", ev)
	}
	feed(d, 0.08, 50, ev, &at)
	feed(d, 0.01, 80, ev, &at)
	if ev[vadEnded] == 0 {
		t.Errorf("speech in the louder room was not heard: %v", ev)
	}
}

func TestDetectorCalibratesOnTheQuietBetweenWords(t *testing.T) {
	d := newDetector(opts())
	ev, at := map[vadEvent]int{}, 0
	// Someone already talking while it calibrates, with one quiet frame.
	feed(d, quietSpeech, calFrames-1, ev, &at)
	feed(d, quietRoom, 1, ev, &at)
	if d.floor != quietRoom {
		t.Fatalf("floor = %v, want the quietest frame %v", d.floor, quietRoom)
	}
}

func TestDetectorStopsAtTheLongest(t *testing.T) {
	o := opts()
	o.max = 2
	d := newDetector(o)
	ev, at := map[vadEvent]int{}, 0
	feed(d, quietRoom, calFrames, ev, &at)
	feed(d, quietSpeech, 200, ev, &at)
	if ev[vadTooLong] == 0 || ev[vadTooLong]-ev[vadStarted] > 2*framesPerSec {
		t.Errorf("events %v: should end within 2 s of starting", ev)
	}
}

func TestDetectorManualThreshold(t *testing.T) {
	o := opts()
	o.threshold = 2 // percent
	d := newDetector(o)
	ev, at := map[vadEvent]int{}, 0
	feed(d, quietSpeech, 100, ev, &at) // below 2%: never speech
	if len(ev) != 0 {
		t.Fatalf("speech below a 2%% threshold: %v", ev)
	}
	feed(d, 0.05, 50, ev, &at)
	feed(d, quietRoom, 80, ev, &at)
	if ev[vadEnded] == 0 {
		t.Errorf("loud speech over a manual threshold not heard: %v", ev)
	}
}

func TestFrameRMS(t *testing.T) {
	frame := make([]byte, frameBytes)
	for i := 0; i < frameSamples; i++ {
		v := int16(16384)
		if i%2 == 1 {
			v = -16384
		}
		binary.LittleEndian.PutUint16(frame[2*i:], uint16(v))
	}
	if got := frameRMS(frame); math.Abs(got-0.5) > 1e-9 {
		t.Errorf("frameRMS = %v, want 0.5", got)
	}
	if got := frameRMS(make([]byte, frameBytes)); got != 0 {
		t.Errorf("frameRMS(silence) = %v", got)
	}
}

func TestMeter(t *testing.T) {
	if got := meter(0, minLevel); []rune(got)[4] != '┃' || []rune(got)[0] != '·' {
		t.Errorf("meter(silence) = %q", got)
	}
	if got := meter(1, 0); got != "████████████████████████" {
		t.Errorf("meter(full) = %q", got)
	}
}
