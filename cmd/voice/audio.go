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
	"time"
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
	threshold float64 // percent of full scale that counts as speech
	silence   float64 // seconds of quiet that end an utterance
	max       int     // seconds, at most
	ptt       bool    // push to talk: Enter starts and Enter stops
}

// record captures one utterance from the default microphone as 16 kHz mono
// WAV. Hands-free, sox waits for sound above the threshold and stops after a
// pause; push to talk, Enter starts and stops it.
func record(ctx context.Context, path string, o recordOpts, keys *bufio.Reader) error {
	args := []string{"-q", "-V1", "-c", "1", "-r", "16000", "-b", "16", path}
	if !o.ptt {
		th := strconv.FormatFloat(o.threshold, 'f', -1, 64) + "%"
		args = append(args, "silence", "1", "0.1", th, "1", strconv.FormatFloat(o.silence, 'f', -1, 64), th)
	}
	args = append(args, "trim", "0", strconv.Itoa(o.max))
	cmd := exec.CommandContext(ctx, "rec", args...)
	// An interrupt lets sox finish the WAV header; a kill would leave it wrong.
	cmd.Cancel = func() error { return cmd.Process.Signal(os.Interrupt) }
	cmd.WaitDelay = 3 * time.Second
	cmd.Stderr = os.Stderr
	if !o.ptt {
		if err := cmd.Run(); err != nil && ctx.Err() == nil {
			return fmt.Errorf("rec: %w (brew install sox; allow the terminal to use the microphone)", err)
		}
		return ctx.Err()
	}
	if _, err := keys.ReadString('\n'); err != nil {
		return err
	}
	if err := cmd.Start(); err != nil {
		return fmt.Errorf("rec: %w (brew install sox)", err)
	}
	clearLine(os.Stdout)
	fmt.Print("● recording, Enter to send ")
	stop := make(chan struct{})
	go func() { keys.ReadString('\n'); close(stop) }()
	select {
	case <-stop:
	case <-ctx.Done():
	}
	cmd.Process.Signal(os.Interrupt)
	cmd.Wait() // sox reports the interrupt as an error; the file is complete
	return ctx.Err()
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
