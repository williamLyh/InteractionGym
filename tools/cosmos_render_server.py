"""Render server for ``backend/cosmos_transfer`` (docs/WORLDSIM.md §4): one Cosmos-Transfer streaming session per
episode, fed the robot camera's control frames chunk by chunk, returning generated RGB frames.

Protocol (JSON over HTTP; images are base64 PNG):

    POST   /sessions            {prompt, seed, width, height}                 -> {session}
    POST   /sessions/{id}/chunk {depth: [png16], seg: [png8], rgb: [png], seed, retry} -> {frames: [png], compute_ms}
    DELETE /sessions/{id}

Frames come back at the requested ``width`` x ``height`` (the client checks them against its segmentation map).
The first chunk of a session is the episode's first picture (one frame); every later chunk is one rendered chunk
(``render_every`` frames, 4 by default = one Transfer latent).

Modes:

- ``--mock``: no model. Returns each chunk's native RGB, slightly blurred (``--mock-recolor N``: the first N chunks
  with red and blue swapped, to exercise the client's re-sampling). For protocol tests on any machine.
- default: Cosmos-Transfer (cosmos-framework, OpenMDW-1.1) on one GPU with >= 40 GB. **Not yet run on hardware.**
  Each session runs ``transfer_streaming.generate_transfer_batch`` in a thread whose control video is a
  ``LazyControl``: slicing it blocks until the client has sent those frames, so the model's own autoregressive loop
  consumes the episode as it happens, with its own KV cache, and its decoded chunks are handed back to the waiting
  request. Streaming Transfer takes exactly one control hint: ``--hint seg`` (default) or ``depth``. A re-sample
  (``retry`` > 0) cannot rewind the causal cache, so it returns the same chunk; real re-sampling needs a cache
  snapshot per chunk (P2).

    python tools/cosmos_render_server.py --mock --port 8020
    python tools/cosmos_render_server.py --setup transfer_setup.json --sample sample_seg.json --port 8020
"""

from __future__ import annotations

import argparse
import base64
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from interaction_gym.world import png

PALETTE = [(0, 0, 0)] + [((37 * k) % 256, (91 * k + 60) % 256, (157 * k + 120) % 256) for k in range(1, 256)]


def _b64(b: bytes) -> str:
    return base64.b64encode(b).decode()


# ---------------------------------------------------------------- mock


class MockSession:
    def __init__(self, req: dict, recolor: int):
        self.w, self.h, self.recolor = req["width"], req["height"], recolor

    def chunk(self, req: dict) -> list[bytes]:
        out = []
        for b64 in req["rgb"]:
            w, h, px = png.decode(base64.b64decode(b64))
            if self.recolor > 0:
                px = [(b, g, r) for r, g, b in px]
            px = [px[i] if i % w in (0, w - 1) else tuple((a + b + c) // 3 for a, b, c in zip(px[i - 1], px[i], px[i + 1]))
                  for i in range(len(px))]
            out.append(png.encode(w, h, [c for p in px for c in p]))
        self.recolor -= 1
        return out

    def close(self):
        pass


# ---------------------------------------------------------------- Cosmos-Transfer


class SessionClosed(Exception):
    pass


class LazyControl:
    """A [3, T, H, W] uint8 control video whose frames arrive over time: ``[:, a:b]`` blocks until frame ``b - 1`` (or
    ``total``) has been put, then returns a torch tensor."""

    def __init__(self, total: int, h: int, w: int):
        import torch

        self.torch, self.total, self.h, self.w = torch, total, h, w
        self.frames: list = []
        self.cv = threading.Condition()
        self.closed = False
        self.shape = (3, total, h, w)

    def put(self, frames: list) -> None:
        with self.cv:
            self.frames.extend(frames)
            self.cv.notify_all()

    def close(self) -> None:
        with self.cv:
            self.closed = True
            self.cv.notify_all()

    def __getitem__(self, key):
        _, sl = key
        b = min(sl.stop if sl.stop is not None else self.total, self.total)
        with self.cv:
            while len(self.frames) < b and not self.closed:
                self.cv.wait()
            if len(self.frames) < b:
                raise SessionClosed()
            return self.torch.stack(self.frames[sl.start or 0 : b], dim=1)  # [3,T,H,W]


class CosmosSession:
    """One streaming Transfer rollout (see the module docstring)."""

    def __init__(self, server: "CosmosServer", req: dict):
        import torch

        from cosmos_framework.inference import transfer_streaming as ts

        self.server, self.torch, self.ts = server, torch, ts
        self.w, self.h = req["width"], req["height"]
        H, W = server.size
        self.control = LazyControl(server.max_frames, H, W)
        self.out: list = []  # decoded frames, [3,H,W] float in [-1, 1]
        self.cv = threading.Condition()
        self.error: BaseException | None = None
        sample = server.sample.model_copy(update={"prompt": req["prompt"], "seed": int(req["seed"])})
        media = ts._StreamingTransferMedia(hint_key=ts.TransferHintKey(server.hint), control_frames=self.control, input_frames=None,
                                           total_frames=server.max_frames, height=H, width=W, output_fps=float(server.fps),
                                           original_hw=(H, W))
        with server.prepare_lock:  # the media loader is module state: patched only while this sample is prepared
            orig = ts._load_streaming_transfer_media
            ts._load_streaming_transfer_media = lambda _sa: media
            try:
                self.prepared = ts._prepare_streaming_transfer_input(sample, server.model)
            finally:
                ts._load_streaming_transfer_media = orig
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            with self.server.gpu_lock:  # one active rollout per model (cosmos-framework's limit)
                self.ts.generate_transfer_batch(sample_args_list=[self.prepared.sample_args], model=self.server.model,
                                                on_output_video_chunk=self._got, materialize_outputs=False, _prepared_inputs=[self.prepared])
        except SessionClosed:
            pass
        except BaseException as e:  # noqa: BLE001 — reported to the waiting request
            self.error = e
        with self.cv:
            self.cv.notify_all()

    def _got(self, chunk):  # [1,3,T,H,W], [-1, 1]
        with self.cv:
            self.out.extend(chunk[0, :, k] for k in range(chunk.shape[2]))
            self.cv.notify_all()

    def _control(self, req: dict) -> list:
        torch = self.torch
        H, W = self.server.size
        frames = []
        for b64 in req[self.server.hint]:
            raw = base64.b64decode(b64)
            if self.server.hint == "seg":
                w, h, px = png.decode(raw)
                rgb = [c for p in px for c in PALETTE[p[0]]]
            else:  # depth: 16-bit mm -> near bright, far dark, over a fixed range so frames agree with each other
                w, h, px = _decode16(raw)
                rgb = [c for v in px for c in (0 if v == 0 else max(0, min(255, int(255 * (1500 - v) / 1200))),) * 3]
            t = torch.tensor(rgb, dtype=torch.uint8).view(h, w, 3).permute(2, 0, 1)
            frames.append(torch.nn.functional.interpolate(t[None].float(), size=(H, W), mode="nearest")[0].to(torch.uint8))
        return frames

    def chunk(self, req: dict) -> list[bytes]:
        frames = self._control(req)
        want = len(self.control.frames) + len(frames)
        self.control.put(frames)
        with self.cv:  # the model emits a chunk only once its latent is complete: wait for these frames, or the end
            while len(self.out) < want and self.error is None and self.thread.is_alive():
                self.cv.wait(timeout=1.0)
        if self.error is not None:
            raise RuntimeError(f"Cosmos rollout failed: {self.error!r}")
        got = self.out[want - len(frames) : want] or self.out[-len(frames):]
        return [self._png(f) for f in got]

    def _png(self, f) -> bytes:
        torch = self.torch
        x = ((f.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)[None].float()
        x = torch.nn.functional.interpolate(x, size=(self.h, self.w), mode="area")[0].to(torch.uint8)
        return png.encode(self.w, self.h, x.permute(1, 2, 0).reshape(-1).tolist())

    def close(self):
        self.control.close()


def _decode16(raw: bytes):
    """A 16-bit grey PNG as ``Raster.depth_png`` writes it (filter 0 on every row): (w, h, values)."""
    import struct
    import zlib

    i, data, w, h = 8, b"", 0, 0
    while i < len(raw):
        n = struct.unpack(">I", raw[i : i + 4])[0]
        kind = raw[i + 4 : i + 8]
        if kind == b"IHDR":
            w, h = struct.unpack(">II", raw[i + 8 : i + 16])
        elif kind == b"IDAT":
            data += raw[i + 8 : i + 8 + n]
        i += 12 + n
    flat = zlib.decompress(data)
    stride = 1 + 2 * w
    return w, h, [struct.unpack(">H", flat[y * stride + 1 + 2 * x : y * stride + 3 + 2 * x])[0] for y in range(h) for x in range(w)]


class CosmosServer:
    def __init__(self, args):
        from cosmos_framework.inference.args import OmniSampleArgs
        from cosmos_framework.inference.inference import OmniInference

        setup = json.loads(open(args.setup).read())
        self.inference = OmniInference(**setup) if isinstance(setup, dict) else OmniInference(setup)  # adapt to the release's setup API
        self.model = self.inference.model
        self.sample = OmniSampleArgs.model_validate(json.loads(open(args.sample).read()))
        self.hint, self.fps, self.max_frames = args.hint, args.fps, args.max_frames
        self.size = (args.height, args.width)
        self.gpu_lock, self.prepare_lock = threading.Lock(), threading.Lock()

    def open(self, req: dict):
        return CosmosSession(self, req)


# ---------------------------------------------------------------- HTTP


def serve(port: int, make_session) -> ThreadingHTTPServer:
    sessions: dict[str, object] = {}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code: int, body: dict | None = None):
            data = json.dumps(body).encode() if body is not None else b""
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            parts = self.path.strip("/").split("/")
            try:
                if parts == ["sessions"]:
                    sid = uuid.uuid4().hex[:12]
                    sessions[sid] = make_session(req)
                    return self._send(200, {"session": sid})
                if len(parts) == 3 and parts[0] == "sessions" and parts[2] == "chunk" and parts[1] in sessions:
                    t0 = time.perf_counter()
                    frames = sessions[parts[1]].chunk(req)
                    return self._send(200, {"frames": [_b64(f) for f in frames], "compute_ms": int((time.perf_counter() - t0) * 1000)})
                return self._send(404, {"error": f"no such route or session: {self.path}"})
            except Exception as e:  # noqa: BLE001
                return self._send(500, {"error": repr(e)})

        def do_DELETE(self):
            parts = self.path.strip("/").split("/")
            s = sessions.pop(parts[1], None) if len(parts) == 2 else None
            if s is not None:
                s.close()
            self._send(200)

    httpd = ThreadingHTTPServer(("0.0.0.0", port), H)
    return httpd


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8020)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--mock-recolor", type=int, default=0)
    ap.add_argument("--setup", help="cosmos-framework inference setup (JSON) with condition_stream_encode on")
    ap.add_argument("--sample", help="a Transfer sample spec (JSON, OmniSampleArgs) with one control hint, autoregressive")
    ap.add_argument("--hint", choices=("seg", "depth"), default="seg")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--max-frames", type=int, default=601, help="the longest episode in frames (1 + 4k)")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=640)
    args = ap.parse_args(argv)
    if args.mock:
        make = lambda req: MockSession(req, args.mock_recolor)  # noqa: E731
    else:
        if not (args.setup and args.sample):
            ap.error("--setup and --sample are needed without --mock")
        make = CosmosServer(args).open
    httpd = serve(args.port, make)
    print(f"render server on :{args.port} ({'mock' if args.mock else 'cosmos-transfer, hint ' + args.hint})", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
