"""An OpenAI-style ``/v1/audio/speech`` server on Fun-CosyVoice3 (github.com/FunAudioLLM/CosyVoice), speaking the
dialect ``interaction_gym.clients.OpenAISpeech`` uses for cloning: ``task_type: "Base"``, ``ref_audio`` (a wav data
URI), ``ref_text``; replies with a 16-bit mono WAV at the model's rate. Without ``ref_audio`` it clones from
``--default-ref`` (a wav + its text), so it also serves as a plain TTS.

Run it inside the CosyVoice checkout's environment on a GPU node:

    python cosyvoice3_speech.py --repo ~/clonetts/CosyVoice --model /path/to/Fun-CosyVoice3-0.5B --port 8005

then point the gym at it: ``OpenAISpeech("http://host:8005/v1", "cosyvoice3", sr=16000)`` (``IG_CLONE_URL`` /
``IG_CLONE_MODEL`` in examples/real_user_pilot.py). One request at a time (the model is not thread-safe); a request
takes about the length of the sentence on a GH200.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

LANG = {"english": "en", "chinese": "zh", "mandarin": "zh"}


def wav_bytes(x: np.ndarray, sr: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(np.clip(np.round(x * 32767), -32768, 32767).astype(np.int16).tobytes())
    return buf.getvalue()


def read_wav_bytes(b: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(b)) as w:
        sr = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        if w.getnchannels() > 1:
            x = x.reshape(-1, w.getnchannels()).mean(axis=1)
    return x, sr


class Engine:
    def __init__(self, repo: str, model_dir: str, default_ref: tuple[str, str] | None):
        sys.path += [repo, f"{repo}/third_party/Matcha-TTS"]
        import soundfile as sf
        import torch
        import torchaudio

        # torchaudio >= 2.9 routes load/save through torchcodec (no aarch64 wheel): plain wav I/O is all CosyVoice needs
        def _load(path, *a, **k):
            x, sr = sf.read(str(path), dtype="float32", always_2d=True)
            return torch.from_numpy(x.T.copy()), sr

        def _save(path, x, sr, *a, **k):
            sf.write(str(path), x.detach().cpu().numpy().T, sr, subtype="PCM_16")

        torchaudio.load, torchaudio.save = _load, _save
        from cosyvoice.cli.cosyvoice import AutoModel

        self.model = AutoModel(model_dir=model_dir)
        self.sr = self.model.sample_rate
        self.default_ref = default_ref
        self.lock = threading.Lock()
        self.sf = sf

    def synth(self, text: str, ref_wav_path: str, ref_text: str) -> np.ndarray:
        import torch

        prompt = "You are a helpful assistant.<|endofprompt|>" + (ref_text or "")
        with self.lock:
            chunks = [c["tts_speech"] for c in self.model.inference_zero_shot(text, prompt, ref_wav_path, stream=False)]
        return torch.cat(chunks, dim=1)[0].cpu().numpy() if chunks else np.zeros(0, np.float32)


def make_handler(engine: Engine, tmp: str):
    class H(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # one line per request, with timing, on stderr
            sys.stderr.write("%s %s\n" % (time.strftime("%H:%M:%S"), fmt % args))

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.rstrip("/").endswith("/models"):
                self._send(200, json.dumps({"data": [{"id": "cosyvoice3", "object": "model"}]}).encode(), "application/json")
            else:
                self._send(200, b'{"status":"ok"}', "application/json")

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n) or b"{}")
            text = req.get("input") or req.get("text") or ""
            t0 = time.time()
            try:
                ref = req.get("ref_audio")
                if ref:
                    b64 = ref.split(",", 1)[1] if ref.startswith("data:") else ref
                    x, sr = read_wav_bytes(base64.b64decode(b64))
                    path = f"{tmp}/ref_{threading.get_ident()}.wav"
                    engine.sf.write(path, x, sr, subtype="PCM_16")
                    ref_text = req.get("ref_text") or ""
                elif engine.default_ref:
                    path, ref_text = engine.default_ref
                else:
                    raise ValueError("no ref_audio and no --default-ref")
                y = engine.synth(text, path, ref_text)
                self._send(200, wav_bytes(y, engine.sr), "audio/wav")
                self.log_message("synth %d chars -> %.1f s audio in %.1f s", len(text), len(y) / engine.sr, time.time() - t0)
            except Exception as e:  # noqa: BLE001
                self._send(500, json.dumps({"error": str(e)}).encode(), "application/json")
                self.log_message("ERROR %s", e)

    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True, help="the CosyVoice checkout (with third_party/Matcha-TTS)")
    ap.add_argument("--model", required=True, help="Fun-CosyVoice3 model directory")
    ap.add_argument("--port", type=int, default=8005)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--default-ref", nargs=2, metavar=("WAV", "TEXT"), default=None)
    ap.add_argument("--tmp", default="/tmp")
    a = ap.parse_args()
    engine = Engine(a.repo, a.model, tuple(a.default_ref) if a.default_ref else None)
    print(f"cosyvoice3 speech server on {a.host}:{a.port} (model rate {engine.sr} Hz)", flush=True)
    ThreadingHTTPServer((a.host, a.port), make_handler(engine, a.tmp)).serve_forever()


if __name__ == "__main__":
    main()
