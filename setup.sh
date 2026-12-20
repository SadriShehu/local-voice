#!/bin/sh
# setup.sh: install everything voice needs on an Apple silicon Mac.
# Safe to run again: it skips what is already there.
set -eu

LLM=${VOICE_LLM:-qwen3.5:9b}
TTS=${VOICE_TTS:-phonon}
WHISPER_DIR=$HOME/.local/share/whisper
WHISPER_MODEL=ggml-large-v3-turbo-q8_0.bin
WHISPER_SHA256=317eb69c11673c9de1e1f0d459b253999804ec71ac4c23c17ecf5fbe24e259a1
OLLAMA_MIN=0.40.11 # the first release with speech models

say() { printf '\n==> %s\n' "$*"; }
die() { printf 'setup: %s\n' "$*" >&2; exit 1; }

# version_ge A B: is version A at least B?
version_ge() {
	[ "$(printf '%s\n%s\n' "$2" "$1" | sort -t. -k1,1n -k2,2n -k3,3n | head -n1)" = "$2" ]
}

[ "$(uname -s)/$(uname -m)" = "Darwin/arm64" ] ||
	die "voice needs an Apple silicon Mac: Ollama runs its speech models only there."
command -v brew >/dev/null || die "install Homebrew first: https://brew.sh"
command -v ollama >/dev/null || die "install Ollama $OLLAMA_MIN or later: https://ollama.com/download"
have=$(ollama --version 2>/dev/null | awk '{print $NF}')
version_ge "$have" "$OLLAMA_MIN" ||
	die "Ollama $have is too old for speech models; update it to $OLLAMA_MIN or later."
curl -fsS "http://${OLLAMA_HOST:-127.0.0.1:11434}/api/version" >/dev/null 2>&1 ||
	die "Ollama is installed but not running: open the Ollama app, then run this again."

say "whisper.cpp, sox and ffmpeg (Homebrew)"
brew install whisper-cpp sox ffmpeg

say "$LLM and $TTS (Ollama)"
ollama pull "$LLM"
ollama pull "$TTS"

say "Whisper large-v3-turbo, 8-bit (834 MB)"
mkdir -p "$WHISPER_DIR"
if [ -f "$WHISPER_DIR/$WHISPER_MODEL" ]; then
	echo "already in $WHISPER_DIR"
else
	curl -fL --progress-bar -o "$WHISPER_DIR/$WHISPER_MODEL.part" \
		"https://huggingface.co/ggerganov/whisper.cpp/resolve/main/$WHISPER_MODEL"
	echo "$WHISPER_SHA256  $WHISPER_DIR/$WHISPER_MODEL.part" | shasum -a 256 -c - >/dev/null ||
		die "the download does not match its checksum; run this again."
	mv "$WHISPER_DIR/$WHISPER_MODEL.part" "$WHISPER_DIR/$WHISPER_MODEL"
fi

say "voice"
if command -v go >/dev/null; then
	go install ./cmd/voice
	bin=$(go env GOBIN)
	[ -n "$bin" ] || bin=$(go env GOPATH)/bin
	"$bin/voice" doctor
	case ":$PATH:" in
	*":$bin:"*) ;;
	*) echo "add $bin to your PATH to run voice from anywhere" ;;
	esac
else
	echo "install Go (brew install go), then: go install ./cmd/voice"
fi
