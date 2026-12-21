#!/bin/sh
# setup.sh: install everything voice needs on an Apple silicon Mac.
#
#   ./setup.sh           English: Whisper, Qwen 3.5 and Phonon
#   ./setup.sh --shqip   and Albanian too: an Albanian Whisper, Gemma 4 and Kokoro shqip
#
# Safe to run again: it skips what is already there. Every download is pinned
# to a revision and checked against its checksum.
set -eu

LLM=${VOICE_LLM:-qwen3.5:9b}
TTS=${VOICE_TTS:-phonon}
WHISPER_DIR=$HOME/.local/share/whisper
DATA=$HOME/.local/share/local-voice
OLLAMA_MIN=0.40.11 # the first release with speech models
HERE=$(cd "$(dirname "$0")" && pwd)

SHQIP=0
for arg in "$@"; do
	case $arg in
	--shqip | --albanian) SHQIP=1 ;;
	-h | --help) sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
	*) printf 'setup: unknown option %s\n' "$arg" >&2; exit 2 ;;
	esac
done

say() { printf '\n==> %s\n' "$*"; }
die() { printf 'setup: %s\n' "$*" >&2; exit 1; }

# version_ge A B: is version A at least B?
version_ge() {
	[ "$(printf '%s\n%s\n' "$2" "$1" | sort -t. -k1,1n -k2,2n -k3,3n | head -n1)" = "$2" ]
}

# fetch URL FILE SHA256: download URL to FILE, unless FILE is already there
# with that checksum, and check what arrives.
fetch() {
	if [ -f "$2" ] && [ "$(shasum -a 256 "$2" | cut -d' ' -f1)" = "$3" ]; then
		return 0
	fi
	mkdir -p "$(dirname "$2")"
	curl -fL --progress-bar -o "$2.part" "$1" || die "could not download $1"
	if [ "$(shasum -a 256 "$2.part" | cut -d' ' -f1)" != "$3" ]; then
		rm -f "$2.part"
		die "$1 does not match its checksum; run this again."
	fi
	mv "$2.part" "$2"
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
fetch https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q8_0.bin \
	"$WHISPER_DIR/ggml-large-v3-turbo-q8_0.bin" 317eb69c11673c9de1e1f0d459b253999804ec71ac4c23c17ecf5fbe24e259a1

if [ "$SHQIP" = 1 ]; then
	say "Albanian: gemma4:12b (Ollama), which writes Albanian far better than Qwen"
	ollama pull gemma4:12b

	say "Albanian: a Python environment for the voice (uv, numpy, onnxruntime)"
	command -v uv >/dev/null || brew install uv
	[ -x "$DATA/venv/bin/python" ] || uv venv -q --python 3.12 "$DATA/venv"
	uv pip install -q --python "$DATA/venv/bin/python" numpy onnxruntime safetensors

	say "Albanian: the voice, Kokoro shqip by Llafazani (Apache 2.0, 322 MB)"
	rev=d5a6ca48bcec92277ee34e68e7ab1bdfc8efffc1
	while read -r sum file; do
		fetch "https://huggingface.co/llafazani/kokoro-shqip/resolve/$rev/$file" "$DATA/kokoro-shqip/$file" "$sum"
	done <<-EOF
		b40930bbcf80744c86c46a12bc9da056641d722716c378f5659b9e555ef833e1 LICENSE
		dd04be69a1c8629e2f43e14f7f0e1ff886816a06aaef21f6a6ff709170969d21 NOTICE
		a0ff4cdb06a55677f0f2f01b02539f0607c9b529fd3a80387c676ddd25f31492 albanian_g2p.py
		dcb0f6ac0532f5b5c1a880d220ec8e68b721d767e3dec80e322ac9ddbf9c5e07 albanian_text.py
		70abefbe8a1c8865e43e0a43bbdc25b91a33e4aa053479d443ccf23e20a59e5d onnx/vocab.json
		c766b09f66d6bf5673f360fdd5889550887fbe250db66777f3228ca3e11c6f5c onnx/agon.npy
		28b7b95221684b2dfdc3db9954349780e08ebc0a3b8ef4838ec7271c69867e66 onnx/dardan.npy
		94e36c80cfefb77db1ce6840e652df7f02b6221e07ba818f63872ea4cb62ae14 onnx/llafazani_text.onnx
		53cae67a6cdded831f07486a472c4b9cab3633f3c741ab050cf99fc709982b67 onnx/llafazani_decoder.onnx
	EOF

	say "Albanian: three women's voices from Kokoro-82M (Apache 2.0), which the voice mixes with Dardan"
	rev=1939ad2a8e416c0acfeecc08a694d14ef25f2231
	while read -r sum name; do
		fetch "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/$rev/voices/$name.bin" \
			"$DATA/kokoro-shqip/kokoro-82m/$name.bin" "$sum"
	done <<-EOF
		3754352c4aaa46d17f27654ab7518d65b62ad6163a0f55a5f4330c2da2c4e94f bf_isabella
		08afa6ba24da61ea5e8efa139e5aadc938d83f0a6da5a900adaf763ac1da5573 bf_alice
		d583ccff3cdca2f7fae535cb998ac07e9fcb90f09737b9a41fa2734ec44a8f0b af_heart
	EOF

	sq_model=$WHISPER_DIR/ggml-large-v3-turbo-sq-q8_0.bin
	say "Albanian: Whisper turbo fine-tuned for Albanian by Flutra, converted for whisper.cpp"
	if [ -f "$sq_model" ]; then
		echo "already in $WHISPER_DIR"
	else
		echo "a 3.2 GB download, converted and quantized to 834 MB; the download is deleted afterwards"
		tmp=$(mktemp -d)
		trap 'rm -rf "$tmp"' EXIT
		rev=2e7b490ed9e8a8a07e0cd5f6b51d3566ddcf2363
		while read -r sum file; do
			fetch "https://huggingface.co/Flutra/whisper-large-v3-turbo-sq-v2/resolve/$rev/$file" "$tmp/hf/$file" "$sum"
		done <<-EOF
			a674199a752c3d5912e524c743732d915387d32657fd3af519e51f1c5546d5bd config.json
			e2aa043ef015641d363d8288e7c241c85e36a5c761fb303598e0710233344387 vocab.json
			e3ef0b8f1a380927262e4ef48aca16218937c64412b2af09fa915c5b0b7d0691 model.safetensors
		EOF
		fetch https://raw.githubusercontent.com/openai/whisper/86098128c0b4f24f0e2aa2994de830614b474227/whisper/assets/mel_filters.npz \
			"$tmp/mel_filters.npz" 7450ae70723a5ef9d341e3cee628c7cb0177f36ce42c44b7ed2bf3325f0f6d4c
		"$DATA/venv/bin/python" -I "$HERE/scripts/hf-whisper-to-ggml.py" "$tmp/hf" "$tmp/mel_filters.npz" "$tmp/f16.bin"
		whisper-quantize "$tmp/f16.bin" "$sq_model.part" q8_0 >/dev/null 2>&1 || die "whisper-quantize failed"
		mv "$sq_model.part" "$sq_model"
	fi
fi

say "voice"
if command -v go >/dev/null; then
	(cd "$HERE" && go install ./cmd/voice)
	bin=$(go env GOBIN)
	[ -n "$bin" ] || bin=$(go env GOPATH)/bin
	"$bin/voice" doctor
	[ "$SHQIP" = 1 ] && "$bin/voice" doctor -lang sq
	case ":$PATH:" in
	*":$bin:"*) ;;
	*) echo "add $bin to your PATH to run voice from anywhere" ;;
	esac
else
	echo "install Go (brew install go), then: go install ./cmd/voice"
fi
