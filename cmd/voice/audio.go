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
	link  string // said in place of a URL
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
	if text = speakable(text, s.link); text != "" {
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
	device    string  // input device by name; empty for the system's default
}

// mic records utterances from a microphone. It keeps the microphone open
// from start to close: a Bluetooth headset takes about a second to wake its
// microphone, which would otherwise cut off the start of every turn. What it
// hears while nobody records (the assistant's own voice, the cue) is thrown
// away. Hands-free, the detector decides where speech starts and stops; push
// to talk, Enter does. Either way it draws the input level as it goes, so a
// microphone that does not hear you shows at once.
type mic struct {
	opts   recordOpts
	det    *detector
	keys   *bufio.Reader
	meter  bool
	cmd    *exec.Cmd
	frames chan []byte
	ended  chan struct{} // closed when the microphone stops
	err    error         // why it stopped
}

func newMic(ctx context.Context, o recordOpts, keys *bufio.Reader) (*mic, error) {
	cmd, out, err := openMic(ctx, o.device)
	if err != nil {
		return nil, err
	}
	m := &mic{opts: o, det: newDetector(o), keys: keys, meter: styled(os.Stderr), cmd: cmd,
		frames: make(chan []byte, 2*framesPerSec), ended: make(chan struct{})}
	go func() {
		for {
			f := make([]byte, frameBytes)
			if _, err := io.ReadFull(out, f); err != nil {
				m.err = err
				close(m.ended)
				return
			}
			select {
			case m.frames <- f:
			default: // nobody is recording and the buffer is full: this frame goes
			}
		}
	}()
	return m, nil
}

func (m *mic) close() { closeMic(m.cmd) }

// openMic starts sox reading a microphone as raw 16 kHz mono PCM, in small
// buffers so each frame arrives as it is spoken.
func openMic(ctx context.Context, device string) (*exec.Cmd, io.ReadCloser, error) {
	raw := []string{"-t", "raw", "-r", strconv.Itoa(micRate), "-e", "signed-integer", "-b", "16", "-c", "1", "-"}
	args := append([]string{"-q", "-V1", "--buffer", strconv.Itoa(2 * frameBytes)}, raw...)
	bin := "rec"
	if device != "" {
		bin = "sox"
		args = append([]string{"-q", "-V1", "--buffer", strconv.Itoa(2 * frameBytes), "-t", "coreaudio", device}, raw...)
	}
	cmd := exec.CommandContext(ctx, bin, args...)
	out, err := cmd.StdoutPipe()
	if err != nil {
		return nil, nil, err
	}
	cmd.Stderr = os.Stderr
	if err := cmd.Start(); err != nil {
		return nil, nil, fmt.Errorf("%s: %w (brew install sox)", bin, err)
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
		return micStopped(err)
	}
	return nil
}

func micStopped(err error) error {
	return fmt.Errorf("the microphone stopped (%v); check System Settings › Privacy & Security › Microphone, and the input device", err)
}

// next returns the next frame, or why there is none.
func (m *mic) next(ctx context.Context, stop <-chan struct{}) ([]byte, bool, error) {
	select {
	case f := <-m.frames:
		return f, false, nil
	case <-m.ended:
		return nil, false, micStopped(m.err)
	case <-ctx.Done():
		return nil, false, ctx.Err()
	case <-stop:
		return nil, true, nil
	}
}

// discard throws away what the microphone heard while nobody recorded.
func (m *mic) discard() {
	for {
		select {
		case <-m.frames:
		default:
			return
		}
	}
}

// record captures one utterance into path as a 16 kHz mono WAV file.
func (m *mic) record(ctx context.Context, path string) error {
	var stop chan struct{}
	if m.opts.ptt {
		if _, err := m.keys.ReadString('\n'); err != nil {
			return err
		}
		stop = make(chan struct{})
		go func() { m.keys.ReadString('\n'); close(stop) }()
	} else if !m.meter {
		fmt.Fprintln(os.Stderr, "listening…")
	}
	m.discard()
	m.det.reset()

	var pre [][]byte // the latest frames before speech began
	var pcm []byte
	speaking := m.opts.ptt
	var peak float64
	for n := 1; ; n++ {
		frame, stopped, err := m.next(ctx, stop)
		if err != nil {
			return err
		}
		if stopped {
			return m.write(path, pcm)
		}
		rms := frameRMS(frame)
		peak = max(peak, rms)
		label, threshold := "● recording, Enter to send", 0.0
		if m.opts.ptt {
			pcm = append(pcm, frame...)
			if len(pcm) >= m.opts.max*micRate*2 {
				return m.write(path, pcm)
			}
		} else {
			ev := m.det.push(rms)
			if speaking {
				pcm = append(pcm, frame...)
			} else {
				pre = append(pre, frame)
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
