# -*- coding: utf-8 -*-
"""Albanian speech for voice: Llafazani's Kokoro shqip, served the way Ollama serves its speech models.

    python -I shqip_tts.py --model-dir ~/.local/share/local-voice/kokoro-shqip --port 8790

POST /v1/audio/speech takes {"input": "...", "voice": "agon" | "dardan" | ..., "response_format": "pcm" | "wav",
"speed": 1.0, "pitch": 0, "pitch_range": 1} and answers with 16-bit mono audio at 24 kHz, as Ollama does (pitch, in
semitones, and pitch_range, a share of the voice's own rise and fall, shape its melody: see shape_pitch). voice starts this server for an
Albanian conversation; it needs only numpy and onnxruntime.

The reading itself (the ghost words, one voice style for the whole text, the pauses, the levels evened out) is
adapted from lexo.py of llafazani/kokoro-shqip (https://huggingface.co/llafazani/kokoro-shqip), Copyright 2026
Llafazani, Apache License 2.0: the model calls go to its ONNX export instead of PyTorch. The Albanian text and
phoneme rules (albanian_text.py, albanian_g2p.py) are imported from the model's own directory.
"""
import argparse
import io
import json
import os
import sys
import wave
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import onnxruntime as ort

SR = 24000                                       # samples per second of the model's audio
H10 = 240                                        # 10 ms frames
NATURAL = 0.78                                   # the model's speed that sounds natural (Llafazani's 1.0)...
VOICE_PACE = {"agon": 1.154, "dardan": 1.168}    # ...times this for each voice: the same pace for both voices
# Women's voices. Kokoro shqip has two voices, both men's. It was trained from Kokoro-82M (Apache 2.0) and reads
# Albanian with that model's voices too, and a voice of Kokoro-82M mixed with Dardan keeps its own sound and takes
# Dardan's Albanian: on the 70 lines of a children's space game Whisper misheard 28-30% of their words with 30% of
# Dardan, against 35-38% unmixed and 23% for Agon. Heart takes half of Dardan, which reads Albanian better still
# (19% against 24% at 70/30, both raised to the same pitch) and wants -pitch to sound a woman's: it is the voice
# for children, with -pitch 7 -range 1.8. setup.sh --shqip downloads the three into kokoro-82m/ beside the model.
BORROWED = "kokoro-82m"
MIXES = {                     # name: (voice of Kokoro-82M, its share, the pace that matches Agon's)
    "isabella": ("bf_isabella", 0.7, 1.031),
    "alice": ("bf_alice", 0.7, 1.042),
    "heart": ("af_heart", 0.5, 1.063),
}
GHOST, GHOST_LONG = "Sot.", "Ishte një ditë e zakonshme."
PUNCT = set(",.;:!?—…")
PAUSE_PUNCT = set(";:…")                         # punctuation where the model itself makes the pause
VOWELS = set("aɛəiouyeɑɔæɪʊ")
SONORANTS = "lmnɲrɾjvwɰʎɫ"
PUNCT_OFFSET = 0.03                              # seconds added to the pause at ; :
VOICED_HZ = 10                                   # the vocoder hears F0 at or under this as unvoiced


def shape_pitch(F0, lift=0.0, spread=1.0):
    """The model's pitch curve raised by lift semitones, its rise and fall widened by spread around its median.

    The text model hands the decoder its pitch curve (F0, in Hz); the decoder takes the sounds of the words from
    its other inputs, so a new curve changes the melody and leaves the voice and the words as they are. Speech to
    a small child is high and sing-song: the voices read at about half its range of pitch."""
    if lift == 0 and spread == 1:
        return F0
    F0 = F0.copy()
    v = F0 > VOICED_HZ
    if v.any():
        lf = np.log(F0[v])
        c = np.median(lf)
        F0[v] = np.clip(np.exp(c + (lf - c) * spread + lift * np.log(2) / 12), 50, 800)
    return F0
LONG_REF, LONG_EXP = 150, 0.11                   # long sentences slowed to the pace of ordinary ones
MAX_INPUT = 4096                                 # characters in one request, as Ollama


def length_pace(n):
    return min(1.0, (LONG_REF / max(n, 1)) ** LONG_EXP)


def levels(a):
    n = len(a) // H10
    return 20 * np.log10(np.sqrt((a[:n * H10].reshape(n, H10) ** 2).mean(1)) + 1e-9)


def cut_after(b, P, k_approx, db, ref, thr=35):
    """Cut point in the pause after the punctuation near token k_approx (in samples)."""
    ks = [k for k in range(max(0, k_approx - 3), min(len(P), k_approx + 4)) if P[k] in ".!?…;:,"]
    k = min(ks, key=lambda x: abs(x - k_approx)) if ks else k_approx
    j = k + 1
    while j < len(P) and (P[j] in PUNCT or P[j] == " "):
        j += 1
    f0 = int(b[min(k + 1, len(b) - 1)] // H10)
    f1 = min(max(f0 + 1, int((b[min(j + 1, len(b) - 1)] - 0.02 * SR) // H10)), len(db))
    sil = db[f0:f1] < ref - thr
    best, run, bs = 0, 0, None
    for i, s in enumerate(sil):
        run = run + 1 if s else 0
        if run > best:
            best, bs = run, i - run + 1
    return (f0 + bs + best // 2) * H10 if bs is not None else (f0 + int(np.argmin(db[f0:f1]))) * H10


def trim(w):
    """Silence before and after the voice taken away (30 ms kept), short fades at both ends."""
    i = np.where(np.abs(w) > 0.004)[0]
    if not len(i):
        return w
    w = w[max(0, i[0] - 720):min(len(w), i[-1] + 720)].copy()
    r = np.linspace(0, 1, 240, dtype=np.float32)
    w[:240] *= r[:len(w[:240])]
    w[-240:] *= r[::-1][-len(w[-240:]):]
    return w


def voices(model_dir):
    """The voices there are: Kokoro shqip's own, then the mixes whose voice of Kokoro-82M is downloaded."""
    return list(VOICE_PACE) + [n for n, (source, _, _) in MIXES.items()
                               if os.path.isfile(os.path.join(model_dir, BORROWED, source + ".bin"))]


class Reader:
    def __init__(self, model_dir, threads=0):
        sys.path.insert(0, model_dir)            # albanian_text and albanian_g2p come with the model
        from albanian_text import normalize_text, phonemes, sentences
        self.normalize_text, self.phonemes, self.sentences = normalize_text, phonemes, sentences
        onnx = os.path.join(model_dir, "onnx")
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        if threads > 0:
            opts.intra_op_num_threads = threads
        cpu = ["CPUExecutionProvider"]
        self.text = ort.InferenceSession(os.path.join(onnx, "llafazani_text.onnx"), opts, providers=cpu)
        self.decoder = ort.InferenceSession(os.path.join(onnx, "llafazani_decoder.onnx"), opts, providers=cpu)
        with open(os.path.join(onnx, "vocab.json"), encoding="utf-8") as f:
            self.vocab = json.load(f)
        self.packs = {v: np.load(os.path.join(onnx, v + ".npy")).astype(np.float32) for v in VOICE_PACE}
        self.pace = dict(VOICE_PACE)
        for name in voices(model_dir)[len(VOICE_PACE):]:
            source, share, pace = MIXES[name]
            pack = np.fromfile(os.path.join(model_dir, BORROWED, source + ".bin"), dtype="<f4").reshape(-1, 1, 256)
            self.packs[name] = (share * pack[:510] + (1 - share) * self.packs["dardan"]).astype(np.float32)
            self.pace[name] = pace

    def blocks(self, text):
        """Text -> [(sentence, end_of_paragraph)]. One paragraph per line."""
        out = []
        for line in text.split("\n"):
            if not line.strip():
                continue
            s = self.sentences(self.normalize_text(line))
            out += [(t, k == len(s) - 1) for k, t in enumerate(s)]
        return out

    def tokens(self, t):
        return [p for p in self.phonemes(t) if p in self.vocab] if t else []

    def say(self, ph, style, speed, fast=(), pause=0.0, stops=(), stop_pause=0.0, lift=0.0, spread=1.0):
        """One model call: audio, start sample of every token, tokens."""
        P = [p for p in ph if p in self.vocab]
        ids = [self.vocab[p] for p in P]
        e = [1.0] * len(P)
        if abs(speed - 1) > 1e-3:          # the edges are slowed less than the rest
            i = 0
            while i < len(P) and (P[i] in PUNCT or P[i] == " "):
                e[i] = 0; i += 1
            while i < len(P) and P[i] != " ":
                e[i] = 0.5 * e[i]; i += 1
            j = len(P) - 1
            while j >= 0 and (P[j] in PUNCT or P[j] == " "):
                e[j] = 0; j -= 1
        sv = [speed ** x for x in e]
        for k in fast:                     # tokens brought back to their minimum length
            if 0 <= k < len(sv):
                sv[k] = 8.0
        frames = int(round(pause * SR / 600)) if pause > 0 else 0
        sframes = int(round(stop_pause * SR / 600))
        mins = [0] + [sframes if k in stops else frames if p in PAUSE_PUNCT else 0 for k, p in enumerate(P)] + [0]
        st = np.ascontiguousarray(style, dtype=np.float32).reshape(1, 256)
        asr, F0, N, d = self.text.run(None, {
            "input_ids": np.array([[0, *ids, 0]], dtype=np.int64),
            "style": st,
            "speed": np.array([[1.0] + sv + [1.0]], dtype=np.float32),
            "min_frames": np.array([mins], dtype=np.int64),
            "pitch": np.array([1.0], dtype=np.float32),
        })
        a = self.decoder.run(None, {"asr": asr, "F0": shape_pitch(F0, lift, spread), "N": N, "style": st,
                                    "valid": np.array([float(asr.shape[-1])], dtype=np.float32)})[0]
        a = a.astype(np.float32).reshape(-1)
        d = d.astype(np.float64)
        b = np.concatenate([[0.0], np.cumsum(d)]) * (len(a) / max(1.0, d.sum()))
        return a, b, P

    def read(self, text, voice="agon", speed=1.0, pause=0.30, punct_pause=0.20, lift=0.0, spread=1.0):
        """Albanian text -> float32 audio at 24 kHz. lift and spread shape the melody: see shape_pitch."""
        speed = speed * NATURAL * self.pace[voice]
        B = self.blocks(text)
        if not B:
            return np.zeros(SR // 10, np.float32)
        pack = self.packs[voice]
        ppause = punct_pause + PUNCT_OFFSET if punct_pause > 0 else 0.0
        items = []
        for t, par_end in B:
            pre, suf = (GHOST_LONG, GHOST) if len(self.tokens(t)) < 30 else (GHOST, "")
            items.append([t, par_end, pre, suf])
        L = [len(self.phonemes(" ".join(x for x in (p, t, s) if x))) for t, _, p, s in items]
        style = pack[min(509, max(0, int(np.median(L)) - 1))]       # one style, one timbre, for the whole text
        segs = []
        for t, par_end, pre, suf in items:
            txt = lambda: " ".join(x for x in (pre, t, suf) if x)
            ph = self.phonemes(txt())
            while len(ph) > 510 and (pre or suf):
                if suf:
                    suf = ""
                else:
                    pre = ""
                ph = self.phonemes(txt())
            ph = ph[:510]
            npre, nbody = len(self.tokens(pre)), len(self.tokens(t))
            p0 = (self.tokens(t) or [" "])[0]
            fast = (npre,) if pre and not (p0 in VOWELS or p0 in SONORANTS) else ()
            P0 = [p for p in ph if p in self.vocab]
            d0 = npre + (1 if pre else 0)
            stops = [k for k in range(d0, min(len(P0), d0 + nbody) - 1) if P0[k] in ".!?"]
            a, b, P = self.say(ph, style, speed * length_pace(len(P0)), fast, ppause, stops, pause + PUNCT_OFFSET,
                               lift, spread)
            db = levels(a)
            ref = np.percentile(db, 95)
            start, end = 0, len(a)
            if pre:                        # cut right after the ghost word, at most 120 ms before the voice
                start = int(b[min(npre, len(b) - 1)])
                k3 = start // H10
                while k3 < len(db) and db[k3] < ref - 35:
                    k3 += 1
                start = max(start, k3 * H10 - int(0.12 * SR))
            if suf:                        # cut in the pause before the ghost word
                end = cut_after(b, P, npre + (1 if pre else 0) + nbody - 1, db, ref)
            x = a[start:end].copy()
            if not pre:
                i0 = np.where(np.abs(x) > 0.004)[0]
                x = x[max(0, (i0[0] if len(i0) else 0) - 720):]
            if not suf:
                x = trim(x)
            if pre and len(x) > 240:
                x[:240] *= np.linspace(0, 1, 240, dtype=np.float32)
            segs.append((x, par_end))
        lv = []                            # the levels of the sentences evened out (within 3 dB of the median)
        for x, _ in segs:
            d = levels(x)
            d = d[d > np.percentile(d, 95) - 30] if len(d) else d
            lv.append(float(np.mean(d)) if len(d) else -60.0)
        target = float(np.median(lv))
        out = []
        for i, (x, par_end) in enumerate(segs):
            out.append(x * np.float32(10 ** (np.clip(target - lv[i], -3, 3) / 20)))
            out.append(np.zeros(int((pause + (0.20 if par_end else 0)) * SR), np.float32))
        return np.concatenate(out[:-1])


def pcm16(audio):
    return (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def wav16(audio):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm16(audio))
    return buf.getvalue()


def handler(reader):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def fail(self, code, msg):
            self.reply(code, json.dumps({"error": {"message": msg}}).encode(), "application/json")

        def do_GET(self):
            if self.path == "/health":
                return self.reply(200, b'{"status":"ok"}', "application/json")
            self.fail(404, "not found")

        def do_POST(self):
            if self.path != "/v1/audio/speech":
                return self.fail(404, "not found")
            try:
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) or b"{}")
            except (ValueError, json.JSONDecodeError):
                return self.fail(400, "the body is not JSON")
            text = req.get("input") or ""
            voice = (req.get("voice") or "agon").lower()
            fmt = req.get("response_format") or "wav"
            speed = float(req.get("speed") or 1.0)
            lift = float(req.get("pitch") or 0.0)
            spread = float(req.get("pitch_range") or 1.0)
            if not text.strip():
                return self.fail(400, "input is empty")
            if len(text) > MAX_INPUT:
                return self.fail(400, "input is longer than %d characters" % MAX_INPUT)
            if voice in ("default", ""):
                voice = "agon"
            if voice not in reader.packs:
                return self.fail(400, 'voice "%s" not found; available voices: %s' % (voice, ", ".join(reader.packs)))
            if fmt not in ("pcm", "wav"):
                return self.fail(400, "response_format must be pcm or wav")
            if not 0.5 <= speed <= 2.0:
                return self.fail(400, "speed must be between 0.5 and 2")
            if not -12 <= lift <= 12:
                return self.fail(400, "pitch must be between -12 and 12 semitones")
            if not 0.25 <= spread <= 3.0:
                return self.fail(400, "pitch_range must be between 0.25 and 3")
            try:
                audio = reader.read(text, voice, speed, lift=lift, spread=spread)
            except Exception as e:  # a reply, not a dead server
                return self.fail(500, "could not read the text: %s" % e)
            if fmt == "pcm":
                return self.reply(200, pcm16(audio), "audio/pcm")
            self.reply(200, wav16(audio), "audio/wav")

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model-dir", required=True, help="the kokoro-shqip download: albanian_text.py and onnx/")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--threads", type=int, default=0, help="CPU threads for the model; 0 lets onnxruntime choose")
    ap.add_argument("--voices", action="store_true", help="list the voices, one a line, and serve nothing")
    args = ap.parse_args()
    if args.voices:
        print("\n".join(voices(os.path.expanduser(args.model_dir))))
        return
    reader = Reader(os.path.expanduser(args.model_dir), args.threads)
    reader.read("Gati.", "agon")       # a first reading, so the first real one is quick
    server = HTTPServer((args.host, args.port), handler(reader))
    print("listening on %s:%d" % (args.host, args.port), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
