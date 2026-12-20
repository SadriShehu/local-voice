package main

import (
	"math"
	"strings"
)

// The microphone is read in 20 ms frames of 16 kHz mono 16-bit PCM.
const (
	micRate      = 16000
	frameMs      = 20
	frameSamples = micRate * frameMs / 1000
	frameBytes   = frameSamples * 2
	framesPerSec = 1000 / frameMs
)

const (
	// calFrames is how long the detector listens to the room, before the
	// first turn, to learn how loud its quiet is.
	calFrames = 300 / frameMs
	// startFrames of sound above the threshold begin an utterance: long
	// enough that a click does not.
	startFrames = 60 / frameMs
	// minVoiced is the least sound an utterance has; anything shorter was a
	// knock or a cough, and listening goes on.
	minVoiced = 200 / frameMs
	// preFrames is the audio kept from before the start was noticed, so the
	// first syllable is not cut off.
	preFrames = 300 / frameMs
	// minLevel is the quietest RMS (about -60 dBFS) that can count as
	// speech, so a microphone that sends near silence never triggers.
	minLevel = 0.001
	// startOverFloor and stopOverFloor are how far above the room's noise
	// speech starts (12 dB) and where it is taken to have stopped (8 dB).
	startOverFloor = 4.0
	stopOverFloor  = 2.5
	// stopUnderPeak puts the end of speech at 26 dB under the loudest the
	// speaker has been, when that is above the room's line: the room's noise
	// flickers across a line just over it, but stays far under a voice.
	stopUnderPeak = 0.05
)

type vadEvent int

const (
	vadNone      vadEvent = iota
	vadStarted            // speech began
	vadEnded              // speech ended with a pause
	vadTooLong            // sound went on to the longest recording allowed
	vadDiscarded          // a short noise, not speech: listening goes on
)

// detector finds where speech starts and stops in a stream of frame
// loudnesses. It learns the room's noise floor first and keeps adjusting it
// while nobody speaks, so it works with a quiet microphone in a quiet room
// as well as a loud one next to a fan. It keeps the floor between turns.
type detector struct {
	manual      float64 // a fixed threshold, as RMS; 0 adapts to the room
	pauseFrames int
	maxFrames   int

	floor  float64 // the room's noise, as RMS; 0 until calibrated
	calN   int
	calMin float64

	speaking bool
	loud     int     // consecutive frames above the start threshold, or, while speaking, the stop threshold
	quiet    int     // frames of quiet since the speaker last made a sustained sound
	length   int     // frames since speech began
	peak     float64 // the loudest frame of this utterance
}

func newDetector(o recordOpts) *detector {
	return &detector{
		manual:      o.threshold / 100,
		pauseFrames: max(1, int(math.Round(o.silence*framesPerSec))),
		maxFrames:   max(1, o.max*framesPerSec),
	}
}

func (d *detector) calibrated() bool { return d.floor > 0 || d.manual > 0 }

// thresholds returns the loudness that starts speech and the loudness below
// which it is quiet again.
func (d *detector) thresholds() (start, stop float64) {
	if d.manual > 0 {
		return d.manual, max(d.manual*0.6, d.peak*stopUnderPeak)
	}
	return max(d.floor*startOverFloor, minLevel), max(d.floor*stopOverFloor, minLevel*0.6, d.peak*stopUnderPeak)
}

// reset readies the detector for the next utterance, keeping what it learned
// about the room.
func (d *detector) reset() {
	d.speaking, d.loud, d.quiet, d.length, d.peak = false, 0, 0, 0, 0
}

// push takes the loudness (RMS, 0 to 1) of the next frame.
func (d *detector) push(rms float64) vadEvent {
	if !d.calibrated() {
		if d.calN == 0 || rms < d.calMin {
			d.calMin = rms
		}
		// The quietest frame, not the average: someone who talks over the
		// calibration still pauses between words.
		if d.calN++; d.calN >= calFrames {
			d.floor = max(d.calMin, 1e-5)
		}
		return vadNone
	}
	start, stop := d.thresholds()
	if !d.speaking {
		if rms > start {
			d.loud++
		} else {
			d.loud = 0
			d.adapt(rms)
		}
		if d.loud >= startFrames {
			d.speaking, d.length, d.quiet, d.peak = true, d.loud, 0, rms
			return vadStarted
		}
		return vadNone
	}
	d.length++
	d.peak = max(d.peak, rms)
	// The pause counts on through a blip; only a sound as long as the one
	// that starts speech means the speaker goes on.
	if rms < stop {
		d.loud = 0
	} else {
		d.loud++
	}
	if d.loud >= startFrames {
		d.quiet = 0
	} else {
		d.quiet++
	}
	switch {
	case d.quiet >= d.pauseFrames:
		voiced := d.length - d.quiet
		d.reset()
		if voiced < minVoiced {
			return vadDiscarded
		}
		return vadEnded
	case d.length >= d.maxFrames:
		d.reset()
		return vadTooLong
	}
	return vadNone
}

// adapt follows the room's noise: down at once when it gets quieter, up
// slowly (over a few seconds) when it gets louder, so a steady fan raises the
// floor but a voice does not.
func (d *detector) adapt(rms float64) {
	if d.manual > 0 {
		return
	}
	if rms < d.floor {
		d.floor = 0.7*d.floor + 0.3*rms
	} else {
		d.floor = 0.99*d.floor + 0.01*rms
	}
	d.floor = max(d.floor, 1e-5)
}

// frameRMS is the loudness of a frame of 16-bit little-endian PCM, from 0 to 1.
func frameRMS(pcm []byte) float64 {
	n := len(pcm) / 2
	if n == 0 {
		return 0
	}
	var sum float64
	for i := 0; i < n; i++ {
		s := float64(int16(uint16(pcm[2*i]) | uint16(pcm[2*i+1])<<8))
		sum += s * s
	}
	return math.Sqrt(sum/float64(n)) / 32768
}

func dbfs(rms float64) float64 { return 20 * math.Log10(max(rms, 1e-7)) }

// meter draws a level bar from -70 to -10 dBFS, with ┃ where speech starts.
func meter(rms, threshold float64) string {
	const cells = 24
	pos := func(x float64) int {
		f := (dbfs(x) + 70) / 60
		return int(math.Round(min(max(f, 0), 1) * cells))
	}
	n, t := pos(rms), -1
	if threshold > 0 {
		t = pos(threshold)
	}
	var b strings.Builder
	for i := 0; i < cells; i++ {
		switch {
		case i == t:
			b.WriteRune('┃')
		case i < n:
			b.WriteRune('█')
		default:
			b.WriteRune('·')
		}
	}
	return b.String()
}
