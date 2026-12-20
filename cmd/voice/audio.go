package main

import (
	"bufio"
	"context"
	"encoding/binary"
	"fmt"
	"io"
	"os"
	"os/exec"
	"strconv"
)

// speechRate is the sample rate of Phonon's PCM: 16-bit mono at 24 kHz.
const speechRate = 24000

// speaker plays sentences as they arrive: one goroutine synthesizes the next
// sentence while another plays the last one, through a single sox process,
// so the voice runs on without gaps while the model is still writing.
type speaker struct {
	texts chan string
	done  chan error
}

func newSpeaker(ctx context.Context, synth func(context.Context, string) ([]byte, error)) (*speaker, error) {
	play := exec.CommandContext(ctx, "play", "-q", "-V1",
		"-t", "raw", "-r", strconv.Itoa(speechRate), "-e", "signed-integer", "-b", "16", "-c", "1", "-")
	stdin, err := play.StdinPipe()
	if err != nil {
		return nil, err
	}
	play.Stderr = os.Stderr
	if err := play.Start(); err != nil {
		return nil, fmt.Errorf("play: %w (brew install sox)", err)
	}
	s := &speaker{texts: make(chan string, 64), done: make(chan error, 1)}
	audio := make(chan []byte, 4)
	go func() {
		defer close(audio)
		for text := range s.texts {
			pcm, err := synth(ctx, text)
			if err != nil {
				if ctx.Err() == nil {
					fmt.Fprintf(os.Stderr, "\nvoice: could not speak %q: %v\n", text, err)
				}
				continue
			}
			audio <- pcm
		}
	}()
	go func() {
		var werr error
		for pcm := range audio { // keep draining after a failed write, so synthesis never blocks
			if werr == nil {
				_, werr = stdin.Write(pcm)
			}
		}
		stdin.Close()
		err := play.Wait()
		if err == nil {
			err = werr
		}
		s.done <- err
	}()
	return s, nil
}

// say queues text to be spoken.
func (s *speaker) say(text string) {
	if text = speakable(text); text != "" {
		s.texts <- text
	}
}

// wait returns once everything queued has been spoken.
func (s *speaker) wait() error {
	close(s.texts)
	return <-s.done
}

type recordOpts struct {
	threshold float64 // loudness, in percent of full scale, that counts as speech; 0 learns it from the room
	silence   float64 // seconds of quiet that end an utterance
	max       int     // seconds, at most
	ptt       bool    // push to talk: Enter starts and Enter stops
}

// mic records utterances from the default microphone. Hands-free, the
// detector decides where speech starts and stops; push to talk, Enter does.
// Either way it draws the input level as it goes, so a microphone that does
// not hear you shows at once.
type mic struct {
	opts  recordOpts
	det   *detector
	keys  *bufio.Reader
	meter bool
}

func newMic(o recordOpts, keys *bufio.Reader) *mic {
	return &mic{opts: o, det: newDetector(o), keys: keys, meter: styled(os.Stderr)}
}

// openMic starts sox reading the default microphone as raw 16 kHz mono PCM,
// in small buffers so each frame arrives as it is spoken.
func openMic(ctx context.Context) (*exec.Cmd, io.ReadCloser, error) {
	cmd := exec.CommandContext(ctx, "rec", "-q", "-V1", "--buffer", strconv.Itoa(2*frameBytes),
		"-t", "raw", "-r", strconv.Itoa(micRate), "-e", "signed-integer", "-b", "16", "-c", "1", "-")
	out, err := cmd.StdoutPipe()
	if err != nil {
		return nil, nil, err
	}
	cmd.Stderr = os.Stderr
	if err := cmd.Start(); err != nil {
		return nil, nil, fmt.Errorf("rec: %w (brew install sox)", err)
	}
	return cmd, out, nil
}

func closeMic(cmd *exec.Cmd) {
	cmd.Process.Kill()
	cmd.Wait()
}

// readFrame reads the next frame from the microphone.
func readFrame(ctx context.Context, out io.Reader, frame []byte) error {
	if _, err := io.ReadFull(out, frame); err != nil {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		return fmt.Errorf("the microphone stopped (%v); check System Settings › Privacy & Security › Microphone", err)
	}
	return nil
}

// record captures one utterance into path as a 16 kHz mono WAV file.
func (m *mic) record(ctx context.Context, path string) error {
	if m.opts.ptt {
		if _, err := m.keys.ReadString('\n'); err != nil {
			return err
		}
	} else if !m.meter {
		fmt.Fprintln(os.Stderr, "listening…")
	}
	cmd, out, err := openMic(ctx)
	if err != nil {
		return err
	}
	defer closeMic(cmd)
	var stop chan struct{}
	if m.opts.ptt {
		stop = make(chan struct{})
		go func() { m.keys.ReadString('\n'); close(stop) }()
	}

	frame := make([]byte, frameBytes)
	var pre [][]byte // the latest frames before speech began
	var pcm []byte
	speaking := m.opts.ptt
	var peak float64
	for n := 1; ; n++ {
		if err := readFrame(ctx, out, frame); err != nil {
			return err
		}
		rms := frameRMS(frame)
		peak = max(peak, rms)
		label, threshold := "● recording, Enter to send", 0.0
		if m.opts.ptt {
			pcm = append(pcm, frame...)
			select {
			case <-stop:
				return m.write(path, pcm)
			default:
			}
			if len(pcm) >= m.opts.max*micRate*2 {
				return m.write(path, pcm)
			}
		} else {
			ev := m.det.push(rms)
			if speaking {
				pcm = append(pcm, frame...)
			} else {
				pre = append(pre, append([]byte(nil), frame...))
				if len(pre) > preFrames+startFrames {
					pre = pre[1:]
				}
			}
			switch ev {
			case vadStarted:
				speaking = true
				for _, f := range pre {
					pcm = append(pcm, f...)
				}
				pre = nil
			case vadDiscarded:
				speaking, pcm = false, nil
			case vadEnded:
				return m.write(path, pcm)
			case vadTooLong:
				if m.meter {
					fmt.Fprint(os.Stderr, "\r\033[K")
				}
				fmt.Fprintf(os.Stderr, "(still hearing sound after %d s: other voices or noise in the room keep it listening; -ptt lets you say when you are done)\n", m.opts.max)
				return m.write(path, pcm)
			}
			threshold, _ = m.det.thresholds()
			switch {
			case !m.det.calibrated():
				label = "● measuring the room, a moment…"
			case speaking:
				label = "● hearing you"
			default:
				label = "● listening"
			}
		}
		if m.meter && n%5 == 0 { // ten times a second
			fmt.Fprintf(os.Stderr, "\r\033[K%s %s", meter(peak, threshold), label)
			peak = 0
		}
	}
}

func (m *mic) write(path string, pcm []byte) error {
	if m.meter {
		fmt.Fprint(os.Stderr, "\r\033[K")
	}
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	if err := writeWav(f, pcm, micRate); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}

// cue plays a short system sound: the turn is yours.
func cue() {
	exec.Command("afplay", "/System/Library/Sounds/Tink.aiff").Run()
}

// writeWav writes 16-bit mono PCM at rate as a WAV file.
func writeWav(w io.Writer, pcm []byte, rate int) error {
	hdr := struct {
		Riff     [4]byte
		Size     uint32
		Wave     [4]byte
		Fmt      [4]byte
		FmtSize  uint32
		Format   uint16
		Channels uint16
		Rate     uint32
		ByteRate uint32
		Align    uint16
		Bits     uint16
		Data     [4]byte
		DataSize uint32
	}{
		[4]byte{'R', 'I', 'F', 'F'}, uint32(36 + len(pcm)), [4]byte{'W', 'A', 'V', 'E'},
		[4]byte{'f', 'm', 't', ' '}, 16, 1, 1, uint32(rate), uint32(rate * 2), 2, 16,
		[4]byte{'d', 'a', 't', 'a'}, uint32(len(pcm)),
	}
	if err := binary.Write(w, binary.LittleEndian, hdr); err != nil {
		return err
	}
	_, err := w.Write(pcm)
	return err
}
