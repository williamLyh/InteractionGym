"""Record a run's replay page (``viewer.player``) as MP4 videos: the screen, the timeline, what is said, thought and
called, frame by frame, with the call's audio track.

    python -m interaction_gym.viewer.record RUN_DIR [--fps 5] [--scale 0.667] [--jobs 4] [--kbps 300] [--only ID ...]

Writes ``RUN_DIR/videos/<episode>.mp4``. Builds ``player.html`` first if it is missing. Frames are taken at exact
simulated times (the page is seeked, not played), so the video is in step with the audio however slow the capture.
Needs Google Chrome (headless, driven over the DevTools protocol) and ffmpeg.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import websockets

CHROME = os.environ.get("IG_CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")


def _h264(kbps: int) -> list[str]:
    """The best H.264 encoder this ffmpeg has (conda's builds lack libx264), at about ``kbps`` (the page is mostly
    still: 300 kbit/s keeps text readable at 720p, ~13 MB for 6 minutes)."""
    enc = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    rate = ["-b:v", f"{kbps}k", "-maxrate", f"{2 * kbps}k", "-bufsize", f"{4 * kbps}k"]
    if " libx264 " in enc:
        return ["-c:v", "libx264", "-preset", "veryfast", *rate]
    if " h264_videotoolbox " in enc:
        return ["-c:v", "h264_videotoolbox", *rate]
    return ["-c:v", "libopenh264", *rate]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _Page:
    def __init__(self, ws):
        self.ws, self.n = ws, 0

    async def call(self, method: str, **params) -> dict:
        self.n += 1
        n = self.n
        await self.ws.send(json.dumps({"id": n, "method": method, "params": params}))
        while True:
            msg = json.loads(await self.ws.recv())
            if msg.get("id") == n:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error']}")
                return msg.get("result", {})

    async def eval(self, expr: str):
        r = await self.call("Runtime.evaluate", expression=expr, awaitPromise=True, returnByValue=True)
        if "exceptionDetails" in r:
            raise RuntimeError(r["exceptionDetails"].get("text", "") + " " + expr)
        return r.get("result", {}).get("value")


async def _record(page_url: str, run: Path, fps: int, size: tuple[int, int], only: list[str] | None, scale: float = 1.0,
                  kbps: int = 300, max_mb: float | None = None) -> list[Path]:
    port = _free_port()
    profile = tempfile.mkdtemp(prefix="ig_rec_")
    chrome = subprocess.Popen([CHROME, "--headless=new", f"--remote-debugging-port={port}", f"--user-data-dir={profile}",
                               "--hide-scrollbars", "--mute-audio", "--allow-file-access-from-files", "about:blank"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    out_dir = run / "videos"
    out_dir.mkdir(exist_ok=True)
    done = []
    try:
        for _ in range(100):
            try:
                targets = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json"))
                ws_url = next(t["webSocketDebuggerUrl"] for t in targets if t["type"] == "page")
                break
            except Exception:
                time.sleep(0.1)
        else:
            raise RuntimeError("Chrome did not start")
        async with websockets.connect(ws_url, max_size=2**28) as ws:
            p = _Page(ws)
            await p.call("Emulation.setDeviceMetricsOverride", width=size[0], height=size[1], deviceScaleFactor=scale, mobile=False)
            await p.call("Page.enable")
            await p.call("Page.navigate", url=page_url)
            for _ in range(200):
                if await p.eval("!!window.__player"):
                    break
                await asyncio.sleep(0.1)
            eps = await p.eval("window.__player.episodes")
            for i, e in enumerate(eps):
                if only and e["id"] not in only:
                    continue
                await p.eval(f"window.__player.record({i})")
                await asyncio.sleep(1.0)  # fonts and first frames
                out = out_dir / f"{e['id'].replace('/', '_')}.mp4"  # (a seed suffix like /s0 is not a folder)
                n = int(e["dur"] / 1000 * fps) + 1
                rate = kbps if not max_mb else max(150, min(kbps, int(max_mb * 8000 / max(e["dur"] / 1000, 1)) - 48))  # (fits max_mb)
                # (+discardcorrupt, ignore_err: a corrupt audio packet must not end the video)
                enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "image2pipe", "-framerate", str(fps), "-i", "-",
                                        "-fflags", "+discardcorrupt", "-err_detect", "ignore_err", "-i", str(run / e["audio"]), "-map", "0:v", "-map", "1:a", *_h264(rate), "-pix_fmt", "yuv420p", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                                        "-c:a", "aac", "-b:a", "48k", "-ac", "1", "-shortest", str(out)], stdin=subprocess.PIPE)
                t0 = time.monotonic()
                for k in range(n):
                    await p.eval(f"window.__player.at({k * 1000 / fps:.1f})")
                    shot = await p.call("Page.captureScreenshot", format="jpeg", quality=88)
                    enc.stdin.write(base64.b64decode(shot["data"]))
                enc.stdin.close()
                enc.wait()
                print(f"{out}  {n} frames in {time.monotonic() - t0:.0f} s", flush=True)
                done.append(out)
    finally:
        chrome.terminate()
        chrome.wait()
        shutil.rmtree(profile, ignore_errors=True)
    return done


def record(run: str | Path, fps: int = 5, size: str = "1920x1080", only: list[str] | None = None, scale: float = 0.667,
           jobs: int = 4, kbps: int = 300, max_mb: float | None = None) -> list[Path]:
    """``size``: the page's layout (CSS pixels); ``scale``: the video's pixels per CSS pixel (0.667: 1920x1080 laid out,
    1280x720 recorded — a frame costs much less); ``jobs``: episodes recorded at once, one browser each."""
    run = Path(run).resolve()
    if not (run / "player.html").exists():
        from .player import build
        build(run)
    w, h = (int(x) for x in size.split("x"))
    url = (run / "player.html").as_uri()
    if jobs <= 1:
        return asyncio.run(_record(url, run, fps, (w, h), only, scale, kbps, max_mb))
    import re
    ids = only or json.loads(re.search(r"const DATA = (.*?);\nconst MEDIA", (run / "player.html").read_text(), re.S).group(1)).get("episodes", [])
    ids = [i if isinstance(i, str) else i["id"] for i in ids]

    async def all_of():
        sem = asyncio.Semaphore(jobs)

        async def one(i):
            async with sem:
                return await _record(url, run, fps, (w, h), [i], scale, kbps, max_mb)
        return [p for ps in await asyncio.gather(*(one(i) for i in ids)) for p in ps]
    return asyncio.run(all_of())


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m interaction_gym.viewer.record")
    ap.add_argument("run")
    ap.add_argument("--fps", type=int, default=5)
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--scale", type=float, default=0.667, help="video pixels per page pixel (0.667: 1280x720 from a 1920x1080 page)")
    ap.add_argument("--jobs", type=int, default=4, help="episodes recorded at once")
    ap.add_argument("--kbps", type=int, default=300, help="video bitrate (at most)")
    ap.add_argument("--max-mb", type=float, help="keep each file under this size (the bitrate is lowered for long calls)")
    a = ap.parse_args()
    record(a.run, a.fps, a.size, a.only, a.scale, a.jobs, a.kbps, a.max_mb)


if __name__ == "__main__":
    main()
