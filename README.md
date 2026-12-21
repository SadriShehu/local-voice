# local-voice

Talk with a language model on your own Mac, out loud, with nothing leaving the machine.
In English, or in Albanian ([shqip](#albanian-shqip)).

```
you speak ──► Whisper ──► Qwen ──► Phonon ──► you hear
            whisper.cpp   Ollama    Ollama
```

[Whisper](https://github.com/ggml-org/whisper.cpp) turns your speech into text,
[Qwen](https://ollama.com/library/qwen3.5) writes the answer, and
[Phonon](https://ollama.com/library/phonon), Ollama's speech model, reads it out. The
answer is spoken sentence by sentence while Qwen is still writing, so you hear the
first words about a second after you stop talking.

```sh
voice chat                       # talk, hands-free; say "goodbye" to stop
voice ask "what is a monad?"     # type a question, hear the answer
voice say "Dinner is ready."     # read text aloud (or pipe it in)
voice listen --copy              # dictate: record, print, copy to the clipboard
voice transcribe meeting.m4a     # transcribe audio or video files
voice clips -o audio lines.json  # speak each line of a script to its own file, for a game or an app
voice mic                        # test the microphone: your level, and when speech is heard
voice chat -lang sq              # bisedo në shqip; thuaj "mirupafshim" për të mbyllur
```

## Requirements

- An Apple silicon Mac. Ollama runs its speech models only on Apple silicon so far.
- 16 GB of memory is enough: everything loaded takes about 9 GB (see below).
- [Ollama](https://ollama.com/download) 0.40.11 or later, running.
- [Homebrew](https://brew.sh) and [Go](https://go.dev/dl/) 1.22 or later.

## Install

```sh
git clone https://github.com/sadrishehu/local-voice
cd local-voice
./setup.sh
```

`setup.sh` installs whisper.cpp, sox and ffmpeg with Homebrew, pulls `qwen3.5:9b` and
`phonon` into Ollama, downloads the Whisper model to `~/.local/share/whisper` (checking
its checksum), installs `voice` with `go install`, and runs `voice doctor` to confirm
every piece is in place. Running it again skips what is already there.
`./setup.sh --shqip` adds Albanian (see [below](#albanian-shqip)).

The first time you run `voice chat` or `voice listen`, macOS asks to let your terminal
use the microphone.

## Talking

`voice chat` plays a short sound when it is your turn. Speak, then pause: a pause of
1.2 seconds sends what you said. The reply is printed as it is spoken. Say "goodbye",
or press Ctrl-C, to stop.

While it listens, a bar shows how loud the microphone hears you:

```
████████┃███████········ hearing you
```

Speech counts once the bar passes the `┃`. That line is not fixed: before the first
turn, voice listens to the room for a moment and puts the line 12 dB over its noise, and
it keeps adjusting while nobody speaks. So a quiet microphone works as well as a loud one,
and so does a room with a fan. Speech is over when the sound falls far under how loud you
were, for the length of the pause.

Hands-free listening hears every voice in the room, not only yours. With a television
or other people talking nearby, use push to talk (`-ptt`): Enter starts recording and
Enter sends it.

| Flag | Default | |
|---|---|---|
| `-ptt` | off | push to talk: Enter starts recording, Enter sends it. Best with other voices in the room |
| `-pause` | `1.2` | seconds of quiet that end what you say |
| `-max` | `30` | longest recording, in seconds |
| `-threshold` | `0` | a fixed loudness, in percent, that counts as speech; `0` learns it from the room |
| `-device` | the system's input | the microphone to use, by name, such as `"MacBook Pro Microphone"` |
| `-lang` | `en` | `en`, `sq` for Albanian, another language code, or `auto` |
| `-voice` | the language's | the voice to speak with; `voice voices` lists them |
| `-llm` | the language's | any chat model in Ollama |
| `-v` | off | print how long hearing and the first word took |

Each flag has an environment variable too, for a setting you always want:
`VOICE_LANG`, `VOICE_DEVICE`, `VOICE_LLM`, `VOICE_TTS`, `VOICE_VOICE`, `VOICE_WHISPER_MODEL`.
`voice COMMAND -h` lists a command's flags.

## Why these models, for 16 GB

| Piece | Model | Download | In memory | Speed on an M2 Pro |
|---|---|---|---|---|
| Hearing | Whisper large-v3-turbo, 8-bit | 834 MB | about 1 GB | a 6-second clip in 0.8 s |
| Thinking | Qwen 3.5 9B, NVFP4 on MLX | 7.6 GB | 7.7 GB | about 30 tokens a second, all on the GPU |
| Speaking | Phonon 31M | 112 MB | under 0.2 GB | a sentence in 0.15 s |

- **Whisper large-v3-turbo** is close to large-v3 in accuracy at several times the
  speed. The 8-bit file is half the size of the full one, with no loss of accuracy you would notice.
  `voice chat` keeps it loaded in a `whisper-server` for the length of the conversation.
- **Qwen 3.5 9B** is the largest Qwen that leaves room for the rest on 16 GB. Thinking
  is turned off, so it starts answering at once, and the context window is capped at
  8,192 tokens, which keeps the memory it needs for a conversation small.
- **Phonon** is the speech model Ollama ships. It is small enough that speaking never
  holds up the conversation.

Short on memory, or want faster replies? A smaller Qwen roughly halves the memory and
doubles the speed, for somewhat plainer answers:

```sh
ollama pull qwen3.5:4b
VOICE_LLM=qwen3.5:4b voice chat
```

## Albanian (shqip)

`-lang sq` swaps every piece for one that handles Albanian, because none of the English
ones does it well: Phonon cannot speak Albanian at all, Qwen 3.5 writes it poorly, and
stock Whisper mishears much of it.

```sh
./setup.sh --shqip     # once: about 4 GB of downloads
voice chat -lang sq    # or export VOICE_LANG=sq to make it the default
```

| Piece | Model | In memory | License |
|---|---|---|---|
| Hearing | [Whisper large-v3-turbo fine-tuned for Albanian](https://huggingface.co/Flutra/whisper-large-v3-turbo-sq-v2), converted for whisper.cpp | about 1 GB | none stated |
| Thinking | [Gemma 4 12B](https://ollama.com/library/gemma4) | 7.7 GB | Apache 2.0 |
| Speaking | [Kokoro shqip](https://huggingface.co/llafazani/kokoro-shqip) by Llafazani: men's voices Agon (default) and Dardan; women's voices Isabella, Alice and Heart (see below) | about 0.4 GB | Apache 2.0 |

How they compare with the English set, measured on this Mac:

- **Hearing.** On Albanian test sentences the fine-tune got about 13% of words wrong
  where stock Whisper got 29%. An independent test on real recorded speech found much
  the same: [19% against 45%](https://huggingface.co/antonbanderi/fjale). It is trained
  on Common Voice, which is mostly standard Albanian; Gheg is harder for it.
  `setup.sh --shqip` downloads it (3.2 GB), converts it with
  [`scripts/hf-whisper-to-ggml.py`](scripts/hf-whisper-to-ggml.py) and keeps an 834 MB
  8-bit copy.
- **Thinking.** Asked the same Albanian questions, Gemma 4 answered in natural Albanian
  where Qwen 3.5 made up words and grammar. It is not flawless: expect an odd word now
  and then, most often in numbers.
- **Speaking.** Kokoro shqip is Kokoro-82M fine-tuned for Albanian, with Albanian
  pronunciation rules for numbers, dates and abbreviations. It runs on the CPU, through
  onnxruntime in a small Python environment that `setup.sh --shqip` makes with uv, about
  four times faster than it speaks. voice speaks the answer a sentence at a time, so
  only the first sentence is waited for.

### Women's voices

Kokoro shqip's two voices are both men's, and no women's Albanian voice is published
under an open license. Kokoro shqip was trained from
[Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (Apache 2.0), though, and reads
Albanian with that model's voices too. Mixed with Dardan, a voice of Kokoro-82M keeps
its own sound and takes Dardan's Albanian. Whisper misheard these shares of the words in
the 70 lines of a children's space game:

| Voice | From Kokoro-82M | Words misheard | Pitch |
|---|---|---|---|
| `agon` | (Kokoro shqip's own) | 23% | 143 Hz |
| `isabella` | `bf_isabella`, 70% | 28% | 186 Hz |
| `alice` | `bf_alice`, 70% | 30% | 195 Hz |
| `heart` | `af_heart`, 50% | 21%, as below | 259 Hz, as below |
| | the same voices unmixed | 35–38% | 194–220 Hz |

`heart` takes half of Dardan, so it reads Albanian better (at the same pitch, 19% of words
misheard, against 24% with 30% of Dardan), but by itself it sounds lower than a woman's
voice: it is meant for `-pitch` (see [below](#a-livelier-voice-for-children)).

Short lines, such as a name alone, are hard for Whisper, so these shares are high for
every voice: compare them with each other. The voices were not trained on Albanian, so
let someone who speaks it listen before they go out. `setup.sh --shqip` downloads them.

```sh
voice say -lang sq -voice isabella "Mirë se erdhe!"
```

## Other languages

Whisper understands about 99 languages (`-lang auto`, or the language's code), and
Qwen answers in most of them. The default Phonon model speaks English only. Ollama
also has Phonon models for French, German, Spanish and Portuguese, and a multilingual
one (`phonon:multilingual`, with `-tts phonon:multilingual`), but those are licensed
for noncommercial use only (CC BY-NC 4.0).

## Voice lines for a game or an app

`voice clips` speaks each line of a script to its own file, named by the line's key:

```sh
voice clips -lang sq -voice isabella -o public/audio/sq lines.json
```

`lines.json` is a JSON object of key and text (`{"find-cow": "Ku është lopa?"}`), or a
file of lines with a key, a tab and the text. Every clip is cut to the words, with 50 ms
of quiet on each side (`-pad`), and brought to the same loudness, -17 LUFS (`-loudness`),
with its plosives limited so that no peak goes over -1 dBFS. It writes MP3 at 44.1 kHz
and 64 kb/s by default (`-format mp3|m4a|wav`, `-rate`, `-bitrate`). Clips that exist are
skipped, so a run that stopped can carry on; `-force` writes them again.

### A livelier voice, for children

People speak to small children high and sing-song, and voices made for reading aloud
do not. With the Albanian voices, `-pitch` raises the voice by some semitones and
`-range` widens how far it rises and falls, and `-speed 0.85` slows it down. They change
the melody the model hands its vocoder, so the voice and its words stay as they are.

```sh
voice clips -lang sq -voice heart -pitch 7 -range 1.8 -speed 0.9 -o public/audio/sq lines.json
```

Measured on the clips of a children's game, against a voice made for it with ElevenLabs:

| | Pitch | Range of pitch | Pace | Words misheard |
|---|---|---|---|---|
| ElevenLabs, a children's voice | 245–290 Hz | 10–12 semitones | 3.9–4.3 syllables a second | |
| `isabella` | 186 Hz | 5.7 semitones | | 28% |
| `isabella -pitch 6 -range 1.8` | 264 Hz | 10.9 semitones | | 29% |
| `heart -pitch 7 -range 1.8 -speed 0.9` | 259 Hz | 10.6 semitones | 4.2 syllables a second | 21% |

Further than that, such as `-pitch 8` or `-range 2.1` on a voice with 30% of Dardan, the
words begin to blur. `voice say` takes the same flags, to try a setting: `voice say -lang sq
-voice heart -pitch 7 -range 1.8 -speed 0.9 "Bravo, ia dole!"`. Ollama's voices speak as
they are.

The voices are Apache 2.0 (Phonon 31M, Kokoro shqip, Kokoro-82M), so the clips can go
into a game you sell. Phonon's French, German, Spanish and Portuguese models, and
`phonon:multilingual`, are for noncommercial use only.

## Privacy

Audio is recorded to a temporary file, transcribed on your Mac and deleted. The only
network traffic is downloading the models during setup, and Ollama's own update checks.

## Troubleshooting

Run `voice doctor` first: it lists anything missing and the command that fixes it.

- **It listens but does not react.** Run `voice mic` and speak. If the bar does not move,
  the microphone does not hear you: allow your terminal app in System Settings › Privacy
  & Security › Microphone, and check the input device and its volume in System Settings ›
  Sound › Input. A MacBook's own microphone is off while the lid is closed.
- **It keeps listening after you stop.** Something else in the room is loud enough to
  count as speech, often a television or other people. Use `-ptt`, or a headset's
  microphone, which hears you far louder than the room. After `-max` seconds the
  recording is sent anyway.
- **Bluetooth headphones.** While their microphone is in use, macOS plays audio through
  them in a lower-quality mode, and their microphone takes about a second to wake.
  voice keeps the microphone open for the whole conversation, so only the start of the
  first turn waits for it. To keep the headphones' full sound quality, listen with the
  Mac's microphone instead: `-device "MacBook Pro Microphone"`.
- **Whisper mishears you.** Raise the input volume in System Settings › Sound › Input,
  or move closer: a recording just above the room's noise is hard to make out.
- **The first answer is slow.** The first request after loading compiles the model for
  the GPU; replies after it are quick. `voice chat` loads the model while Whisper starts.

## Development

```sh
go test ./...          # includes an end-to-end test: Phonon speaks, Whisper hears it back
go test -short ./...   # unit tests only
```

The Albanian voice server, [`cmd/voice/shqip_tts.py`](cmd/voice/shqip_tts.py), is built
into the `voice` binary and run with setup.sh's Python when a conversation needs it.

## License

MIT, see [LICENSE](LICENSE). `cmd/voice/shqip_tts.py` adapts code from Kokoro shqip
under the Apache License 2.0, and `scripts/hf-whisper-to-ggml.py` follows a whisper.cpp
script under MIT: see [NOTICE](NOTICE).

setup.sh downloads the models; they are not part of this repository and keep their own
licenses. Whisper is MIT; Qwen 3.5, Gemma 4, Phonon 31M, Kokoro shqip and Kokoro-82M are
Apache 2.0.
The Albanian Whisper fine-tune states no license, so it is downloaded and converted on
your own Mac and not redistributed.
