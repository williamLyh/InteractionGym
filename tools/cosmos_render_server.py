"""Render server for ``backend/cosmos_transfer`` (docs/WORLDSIM.md §4): one Cosmos-Transfer streaming session per
episode, fed the robot camera's control frames chunk by chunk, returning generated RGB frames.

Protocol (JSON over HTTP; images are base64 PNG):

    POST   /sessions            {prompt, seed, width, height}                 -> {session}
    POST   /sessions/{id}/chunk {depth: [png16], seg: [png8], rgb: [png], t_ms?, seed, retry} -> {frames: [png], compute_ms}
                         (or {control: [png]}: control frames already encoded, e.g. a model card example)
    DELETE /sessions/{id}

Frames come back at the requested ``width`` x ``height`` (the client checks them against its segmentation map).
The first chunk of a session is the episode's first picture (one frame); every later chunk is one rendered chunk
(``render_every`` frames, 4 by default = one Transfer latent).

Modes:

- ``--mock``: no model. Returns each chunk's native RGB, slightly blurred (``--mock-recolor N``: the first N chunks
  with red and blue swapped, to exercise the client's re-sampling). For protocol tests on any machine.
- default: Cosmos3-Nano-Sim-Transfer (cosmos-framework, OpenMDW-1.1) on one GPU. The model loads from the arguments
  of the framework's own inference CLI (after ``--``); the request file given there (``-i``) is the sample template:
  its control hint (``seg``, ``depth``, ``blur`` or ``edge``; streaming Transfer takes exactly one) and sampling.
  Each session runs ``transfer_streaming.generate_transfer_batch`` in a thread whose control video is a
  ``LazyControl``: slicing it blocks until the client has sent those frames, so the model's own autoregressive loop
  consumes the episode as it happens, with its own KV cache, and its decoded chunks are handed back to the waiting
  request. Controls are encoded as the model card's examples are (``control_frame``). A chunk that does not fill
  the 4-frame latent (a stop, a skill's end) is padded with its last frame. A re-sample (``retry`` > 0) cannot
  rewind the causal cache, so it returns the same chunk; real re-sampling needs a cache snapshot per chunk (P2).
  One rollout per model at a time: run one server per GPU and the driver's concurrency at most the servers.

    python tools/cosmos_render_server.py --mock --port 8020
    python tools/cosmos_render_server.py --port 8020 --save-dir runs/cosmos -- -i req_seg.json -o out/ \\
        --checkpoint-path ... --experiment-overrides ... --autoregressive=True --kv-cache-inference-size 30 ...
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
TABLE = (221, 53, 118)  # label 0 where there is depth: the table top (the rest of label 0 is the void behind it)


def control_frame(hint: str, seg_png: bytes | None, depth_png: bytes | None, rgb_png: bytes | None):
    """One control frame as Sim-Transfer's examples encode it, [H, W, 3] uint8 (numpy): ``seg`` a saturated colour
    per label on black, the table its own colour; ``depth`` near bright, far dark, nothing (the void) black, over a
    fixed 300-1500 mm so frames agree; ``blur`` / ``edge`` the RGB (the model's own transform runs on it later)."""
    import io

    import numpy as np
    from PIL import Image

    if hint in ("blur", "edge"):
        return np.asarray(Image.open(io.BytesIO(rgb_png)).convert("RGB"))
    depth = np.asarray(Image.open(io.BytesIO(depth_png))).astype(np.float32)  # mm, 0 = nothing
    if hint == "depth":
        g = np.where(depth == 0, 0, np.clip(255 * (1500 - depth) / 1200, 0, 255)).astype(np.uint8)
        return np.repeat(g[..., None], 3, axis=2)
    seg = np.asarray(Image.open(io.BytesIO(seg_png)))
    out = np.asarray(PALETTE, dtype=np.uint8)[seg]
    out[(seg == 0) & (depth > 0)] = TABLE
    return out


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
    ``total``) has been put, then returns a torch tensor. ``idle_s`` without a frame closes it (an abandoned session
    must not hold the GPU)."""

    def __init__(self, total: int, h: int, w: int, idle_s: float = 300.0):
        import torch

        self.torch, self.total, self.h, self.w, self.idle_s = torch, total, h, w, idle_s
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
                if not self.cv.wait(timeout=self.idle_s):  # the client went away without closing: free the GPU
                    self.closed = True
            if len(self.frames) < b:
                raise SessionClosed()
            return self.torch.stack(self.frames[sl.start or 0 : b], dim=1)  # [3,T,H,W]


class CosmosSession:
    """One streaming Transfer rollout (see the module docstring). Frames past the model's horizon (``--max-frames``)
    come back as the native RGB, flagged ``beyond_horizon``."""

    def __init__(self, server: "CosmosServer", req: dict):
        import torch

        from cosmos_framework.inference import transfer_streaming as ts
        from cosmos_framework.inference.args import TransferHintKey

        self.server, self.torch, self.ts = server, torch, ts
        self.w, self.h = req["width"], req["height"]
        H, W = server.size
        self.control = LazyControl(server.max_frames, H, W)
        self.out: list = []  # decoded frames, [3,H,W] float in [-1, 1]
        self.sent = 0  # frames handed back to the client
        self.last: list[bytes] = []  # the last chunk's answer (a retry gets it again: the causal cache cannot rewind)
        self.cv = threading.Condition()
        self.error: BaseException | None = None
        self.n = 0
        self.dir = None
        if server.save_dir:
            import pathlib

            self.dir = pathlib.Path(server.save_dir) / f"{time.strftime('%H%M%S')}_{uuid.uuid4().hex[:6]}"
            for sub in ("gen", "ctl", "rgb"):
                (self.dir / sub).mkdir(parents=True)
            (self.dir / "prompt.json").write_text(json.dumps({"prompt": req["prompt"], "seed": req["seed"]}))
        sample = server.sample.model_copy(update={"prompt": req["prompt"], "seed": int(req["seed"])})
        media = ts._StreamingTransferMedia(hint_key=TransferHintKey(server.hint), control_frames=self.control, input_frames=None,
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
            import traceback

            traceback.print_exc()
            self.error = e
        with self.cv:
            self.cv.notify_all()

    def _got(self, chunk):  # [1,3,T,H,W], [-1, 1]
        with self.cv:
            self.out.extend(chunk[0, :, k] for k in range(chunk.shape[2]))
            self.cv.notify_all()

    def _control(self, req: dict) -> list:
        """The chunk's control frames at the model's canvas, [3,H,W] uint8 each: seg resized nearest, depth bilinear,
        RGB bicubic (then the model's own blur / edge transform, as its CLI does)."""
        import base64 as b64

        import numpy as np

        torch, F = self.torch, self.torch.nn.functional
        H, W = self.server.size
        hint = self.server.hint
        n = len(req.get("control") or req["rgb"])
        frames = []
        for k in range(n):
            get = lambda key: b64.b64decode(req[key][k]) if req.get(key) else None  # noqa: E731
            if req.get("control"):  # already encoded (e.g. a model card example's control video, frame by frame)
                import io

                from PIL import Image

                a = np.asarray(Image.open(io.BytesIO(get("control"))).convert("RGB"))
            else:
                a = control_frame(hint, get("seg"), get("depth"), get("rgb"))  # [h,w,3] uint8
            t = torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1)[None].float()  # [1,3,h,w]
            if hint == "seg":
                t = F.interpolate(t, size=(H, W), mode="nearest")
            elif hint == "depth":
                t = F.interpolate(t, size=(H, W), mode="bilinear", antialias=True, align_corners=False)
            else:
                t = F.interpolate(t, size=(H, W), mode="bicubic", antialias=True, align_corners=False)
            frames.append(t[0].round().clamp(0, 255).to(torch.uint8))
        if hint in ("blur", "edge"):
            from cosmos_framework.inference.transfer import apply_transfer_control_augmentor
            from cosmos_framework.inference.args import PresetBlurStrength, PresetEdgeThreshold, TransferHintKey

            x = apply_transfer_control_augmentor(torch.stack(frames, dim=1), hint_key=TransferHintKey(hint),
                                                 preset_edge_threshold=PresetEdgeThreshold.MEDIUM,
                                                 preset_blur_strength=PresetBlurStrength.MEDIUM)  # [3,T,H,W]
            frames = [x[:, k] for k in range(x.shape[1])]
        return frames

    def chunk(self, req: dict) -> list[bytes]:
        if req.get("retry", 0) and self.last:
            return self.last
        frames = self._control(req)
        n, have = len(frames), len(self.control.frames)
        if have + n > self.control.total:  # past the horizon: the native picture
            self.last = [_resize_png(base64.b64decode(x), self.w, self.h) for x in req.get("rgb") or req["control"]]
            return self.last
        pad = 0 if have == 0 else (-(have - 1 + n)) % 4  # a partial chunk (a stop, a skill's end): hold the last frame to fill the latent
        pad = min(pad, self.control.total - have - n)
        self.control.put(frames + [frames[-1]] * pad)
        want = have + n
        with self.cv:  # the model emits a chunk only once its latent is complete: wait for these frames, or the end
            while len(self.out) < want and self.error is None and self.thread.is_alive():
                self.cv.wait(timeout=1.0)
        if self.error is not None:
            raise RuntimeError(f"Cosmos rollout failed: {self.error!r}")
        got = self.out[have:want]
        if self.dir is not None:  # named by the frame's simulated time when the client sends it, else by index
            names = [f"t{t:08d}" for t in req["t_ms"]] if req.get("t_ms") else [f"i{have + k:05d}" for k in range(n)]
            for k, name in enumerate(names):
                self._save(got[k], self.dir / "gen" / f"{name}.png")
                self._save_u8(frames[k], self.dir / "ctl" / f"{name}.png")
                if req.get("rgb"):
                    (self.dir / "rgb" / f"{name}.png").write_bytes(base64.b64decode(req["rgb"][k]))
        self.last = [self._png(f) for f in got]
        return self.last

    def _png(self, f) -> bytes:
        torch = self.torch
        x = ((f.clamp(-1, 1) + 1) * 127.5).round()[None].float()
        x = torch.nn.functional.interpolate(x, size=(self.h, self.w), mode="area")[0].clamp(0, 255).to(torch.uint8)
        return _png_np(x.permute(1, 2, 0).numpy())

    def _save(self, f, path):
        x = ((f.clamp(-1, 1) + 1) * 127.5).round().clamp(0, 255).to(self.torch.uint8)
        path.write_bytes(_png_np(x.permute(1, 2, 0).numpy()))

    def _save_u8(self, f, path):
        path.write_bytes(_png_np(f.permute(1, 2, 0).numpy()))

    def close(self):
        self.control.close()


def _png_np(a) -> bytes:
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def _resize_png(raw: bytes, w: int, h: int) -> bytes:
    import io

    from PIL import Image

    im = Image.open(io.BytesIO(raw)).convert("RGB")
    if im.size != (w, h):
        im = im.resize((w, h), Image.BICUBIC)
    buf = io.BytesIO()
    im.save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


class CosmosServer:
    """Loads the model as ``python -m cosmos_framework.scripts.inference`` does, from the same arguments (everything
    after ``--``: checkpoint, experiment overrides, sampling and window settings, and ``-i`` one request file whose
    sample is the template: its control hint, resolution, steps; each session sets the prompt and seed)."""

    def __init__(self, args, cosmos_argv: list[str]):
        from cosmos_framework.inference.common.init import init_script

        init_script()
        import tyro

        from cosmos_framework.inference.common.args import sample_output_dir, tyro_cli
        from cosmos_framework.inference.common.init import init_output_dir
        from cosmos_framework.scripts.inference import InferenceArgs

        ia = tyro_cli(InferenceArgs, args=cosmos_argv,
                      config=(tyro.conf.OmitArgPrefixes, tyro.conf.CascadeSubcommandArgs, tyro.conf.OmitSubcommandPrefixes))
        setup = ia.setup.build_setup()
        init_output_dir(setup.output_dir)
        (ov,) = setup.get_sample_overrides_cls().from_files(ia.input_files, overrides=setup.sample_overrides)
        ov.output_dir = sample_output_dir(setup.output_dir, ov.name)
        self.pipe = setup.get_inference_cls().create(setup)
        self.model = self.pipe.model
        self.sample = ov.build_sample(model_config=self.pipe.model_config)
        self.hint = next(iter(self.sample.transfer_hints)).value
        self.fps, self.max_frames, self.save_dir = args.fps, args.max_frames, args.save_dir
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
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--max-frames", type=int, default=1201, help="the longest episode in frames (1 + 4k); later frames come back native")
    ap.add_argument("--width", type=int, default=736, help="the model's canvas (480 tier: 736 x 544 for 4:3)")
    ap.add_argument("--height", type=int, default=544)
    ap.add_argument("--save-dir", help="keep every session's generated and control frames (PNG) here")
    argv = list(__import__("sys").argv[1:] if argv is None else argv)
    cosmos_argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    args = ap.parse_args(argv[: argv.index("--")] if "--" in argv else argv)
    if args.mock:
        make = lambda req: MockSession(req, args.mock_recolor)  # noqa: E731
    else:
        if not cosmos_argv:
            ap.error("give the cosmos-framework inference arguments after --, or --mock")
        server = CosmosServer(args, cosmos_argv)
        make = server.open
    httpd = serve(args.port, make)
    print(f"render server on :{args.port} ({'mock' if args.mock else 'cosmos-transfer, hint ' + server.hint})", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
