# -*- coding: utf-8 -*-
"""Convert a Hugging Face Whisper fine-tune (safetensors) to whisper.cpp's ggml format, without PyTorch.

    python -I hf-whisper-to-ggml.py MODEL_DIR MEL_FILTERS.npz OUT.bin

MODEL_DIR holds config.json, vocab.json and model.safetensors; MEL_FILTERS.npz is whisper/assets/mel_filters.npz
from https://github.com/openai/whisper. The output is f16, as whisper.cpp's own models are; whisper-quantize makes
it smaller. This follows whisper.cpp's models/convert-h5-to-ggml.py (MIT) tensor for tensor, reading the weights
with safetensors and numpy where that script loads the whole model with transformers and PyTorch. It needs only
numpy and safetensors.
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

CONV_MAP = {
    "self_attn.k_proj": "attn.key",
    "self_attn.q_proj": "attn.query",
    "self_attn.v_proj": "attn.value",
    "self_attn.out_proj": "attn.out",
    "self_attn_layer_norm": "attn_ln",
    "encoder_attn.q_proj": "cross_attn.query",
    "encoder_attn.v_proj": "cross_attn.value",
    "encoder_attn.out_proj": "cross_attn.out",
    "encoder_attn_layer_norm": "cross_attn_ln",
    "fc1": "mlp.0",
    "fc2": "mlp.2",
    "final_layer_norm": "mlp_ln",
    "encoder.layer_norm.bias": "encoder.ln_post.bias",
    "encoder.layer_norm.weight": "encoder.ln_post.weight",
    "encoder.embed_positions.weight": "encoder.positional_embedding",
    "decoder.layer_norm.bias": "decoder.ln.bias",
    "decoder.layer_norm.weight": "decoder.ln.weight",
    "decoder.embed_positions.weight": "decoder.positional_embedding",
    "decoder.embed_tokens.weight": "decoder.token_embedding.weight",
}
# Kept in f32, as whisper.cpp expects.
F32_NAMES = {"encoder.conv1.bias", "encoder.conv2.bias", "encoder.positional_embedding", "decoder.positional_embedding"}


def bytes_to_unicode():
    """GPT-2's reversible map between bytes and the unicode characters of the BPE vocabulary."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(2 ** 8):
        if b not in bs:
            bs.append(b)
            cs.append(2 ** 8 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def ggml_name(name):
    """model.encoder.layers.0.self_attn.k_proj.weight -> encoder.blocks.0.attn.key.weight"""
    nn = name.split(".")[1:]                     # drop "model."
    if len(nn) > 1 and nn[1] == "layers":
        nn[1] = "blocks"
        inner = ".".join(nn[3:-1])
        if inner == "encoder_attn.k_proj":
            mapped = "attn.key" if nn[0] == "encoder" else "cross_attn.key"
        else:
            mapped = CONV_MAP[inner]
        return ".".join(nn[:3] + [mapped] + nn[-1:])
    joined = ".".join(nn)
    return CONV_MAP.get(joined, joined)


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    model_dir, mel_path, out_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    hp = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    max_length = hp.get("max_length") or hp.get("max_target_positions", 448)
    tokens = json.loads((model_dir / "vocab.json").read_text(encoding="utf-8"))
    weights = load_file(str(model_dir / "model.safetensors"))
    n_mels = hp["num_mel_bins"]
    with np.load(mel_path) as f:
        filters = f["mel_%d" % n_mels].astype(np.float32)

    with open(out_path, "wb") as out:
        out.write(struct.pack("i", 0x67676D6C))  # "ggml"
        for v in (hp["vocab_size"], hp["max_source_positions"], hp["d_model"], hp["encoder_attention_heads"],
                  hp["encoder_layers"], int(max_length), hp["d_model"], hp["decoder_attention_heads"],
                  hp["decoder_layers"], n_mels, 1):  # 1: f16
            out.write(struct.pack("i", v))
        out.write(struct.pack("ii", *filters.shape))
        filters.tofile(out)

        decode = {v: k for k, v in bytes_to_unicode().items()}
        out.write(struct.pack("i", len(tokens)))
        for text, _ in sorted(tokens.items(), key=lambda kv: kv[1]):
            b = bytes(decode[c] for c in text)
            out.write(struct.pack("i", len(b)))
            out.write(b)

        written = 0
        for src, tensor in weights.items():
            if src == "proj_out.weight":         # tied to the token embedding; whisper.cpp does not read it
                continue
            name = ggml_name(src)
            data = tensor.squeeze().astype(np.float16)
            if name in ("encoder.conv1.bias", "encoder.conv2.bias"):
                data = data.reshape(data.shape[0], 1)
            ftype = 1
            if data.ndim < 2 or name in F32_NAMES:
                data, ftype = data.astype(np.float32), 0
            encoded = name.encode("utf-8")
            out.write(struct.pack("iii", data.ndim, len(encoded), ftype))
            for i in range(data.ndim):
                out.write(struct.pack("i", data.shape[data.ndim - 1 - i]))
            out.write(encoded)
            data.tofile(out)
            written += 1
    print("%s: %d tensors" % (out_path, written))


if __name__ == "__main__":
    main()
