"""A replay page for a run: the shared screen as video, the call as one audio track, the agent's thinking and tool
calls, all on one timeline with a scrubber.

    python -m interaction_gym.viewer.player RUN_DIR [--speak say|none] [--only EPISODE_ID ...]

``RUN_DIR`` holds ``episodes.jsonl`` (and ``notes.json``, ``media/``) as written by the demos. The page goes to
``RUN_DIR/player.html`` with its files in ``RUN_DIR/player_media/`` (frames as JPEG, one MP3 per episode),
so the two can be copied or published together.

Audio: a turn with recorded audio (``media``) plays that. A text-only run has none; ``--speak say`` (default) then
voices each spoken part with the macOS ``say`` voices, fitted to the turn's time slot and cut where the turn was cut,
and the page labels the track as a preview: it is not what an audio agent would have heard. Needs ffmpeg (``$IG_FFMPEG``,
the PATH, or imageio-ffmpeg's).
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

TEMPLATE = Path(__file__).with_name("player.html")


def _ffmpeg() -> str:
    """``$IG_FFMPEG``, else ``ffmpeg`` on the PATH, else imageio-ffmpeg's binary (hosts without ffmpeg, e.g. Isambard)."""
    exe = os.environ.get("IG_FFMPEG") or shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


FFMPEG = _ffmpeg
SR = 16000
VOICES = {"user": "Samantha", "agent": "Daniel"}
PEAK_MS = 100


def _decode(src: str | Path, start_ms: int = 0, end_ms: int | None = None) -> np.ndarray:
    cmd = [FFMPEG(), "-v", "error", "-ss", f"{start_ms / 1000:.3f}"]
    if end_ms is not None:
        cmd += ["-to", f"{end_ms / 1000:.3f}"]
    cmd += ["-i", str(src), "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, dtype=np.float32)


def _say(text: str, role: str, slot_ms: int, tmp: Path) -> np.ndarray:
    """``text`` in the role's voice, at a rate that fits ``slot_ms`` where it can (120–300 words/min)."""
    words = max(1, len(text.split()))
    rate = int(min(300, max(120, words / max(slot_ms, 1) * 60000)))
    out = tmp / (hashlib.sha1(f"{role}|{rate}|{text}".encode()).hexdigest() + ".aiff")
    subprocess.run(["say", "-v", VOICES.get(role, "Samantha"), "-r", str(rate), "-o", str(out), text], check=True)
    return _decode(out)


def _place(mix: np.ndarray, clip: np.ndarray, at_ms: int, until_ms: int | None = None) -> None:
    a = int(at_ms * SR / 1000)
    n = len(clip) if until_ms is None else min(len(clip), int((until_ms - at_ms) * SR / 1000))
    n = min(n, len(mix) - a)
    if n <= 0:
        return
    clip = clip[:n].copy()
    fade = min(n, SR // 50)  # 20 ms, so a cut does not click
    clip[n - fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
    mix[a:a + n] += clip


def _audio(ep: dict, root: Path, out: Path, speak: str, tmp: Path) -> dict:
    """Mix the episode's audio into ``out`` (mp3); returns how it was made and the waveform peaks."""
    dur = ep["meta"]["duration_ms"]
    mix = np.zeros(int(dur * SR / 1000) + SR, dtype=np.float32)
    kinds = set()
    for bg in ep.get("background") or []:
        m = bg.get("media")
        if not m or m.get("kind") != "audio":
            continue
        clip = _decode(root / m["uri"], m.get("start_ms", 0), m.get("end_ms"))
        if len(clip) and bg.get("loop"):
            clip = np.tile(clip, len(mix) // len(clip) + 1)
        _place(mix, clip, 0)
    jobs = []
    for t in ep["turns"]:
        if t["end_time"] <= t["start_time"] or not t.get("text"):
            continue
        if "media" in t:
            m = t["media"]
            jobs.append((t, lambda m=m: _decode(root / m["uri"], m.get("start_ms", 0), m.get("end_ms"))))
            kinds.add("sim")
        elif speak == "say":
            jobs.append((t, lambda t=t: _say(t["text"], t["role"], t["end_time"] - t["start_time"], tmp)))
            kinds.add("say")
    with ThreadPoolExecutor(8) as pool:
        clips = list(pool.map(lambda j: j[1](), jobs))
    for (t, _), clip in zip(jobs, clips):
        _place(mix, clip, t["start_time"], t["end_time"])
    peak = float(np.abs(mix).max() or 1)
    if peak > 0.98:
        mix *= 0.98 / peak
    subprocess.run([FFMPEG(), "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-",
                    "-c:a", "libmp3lame", "-b:a", "48k", str(out)], input=mix.tobytes(), check=True)
    hop = SR * PEAK_MS // 1000
    env = np.abs(mix[: len(mix) // hop * hop]).reshape(-1, hop).max(1)
    env = env / (env.max() or 1)
    return {"kind": "sim" if kinds == {"sim"} else "say" if kinds == {"say"} else "mixed" if kinds else "none",
            "peaks": [round(float(x), 2) for x in env]}


def _frame(src: Path, dst_dir: Path, width: int | None = None) -> str:
    """The frame as a JPEG named by its content (the same picture is written once); ``width``: scaled down to it."""
    name = src.stem[:16] + ".jpg"
    dst = dst_dir / name
    if not dst.exists():
        scale = ["-vf", f"scale='min({width},iw)':-2"] if width else []
        subprocess.run([FFMPEG(), "-v", "error", "-y", "-i", str(src), *scale, "-q:v", "4", str(dst)], check=True)
    return name


# the coordinate space of each environment's actions (pixels), where it differs from the stored frames'
TOUCH = {"androidworld", "cuttlefish"}  # phones: a glowing touch point, not a mouse pointer
SCREEN_PX = {"androidworld": (1080, 2400)}  # (OSWorld's actions are in the screenshots' pixels, or on a 0-1000 scale)
POINT = {"click", "double_click", "right_click", "move", "long_press", "input_text", "scroll", "drag", "swipe"}


def _png_size(path: Path) -> tuple[int, int] | None:
    head = path.read_bytes()[:24]
    return (int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")) if head[:8] == b"\x89PNG\r\n\x1a\n" else None


def _xy(args: dict, keys=("x", "y")) -> tuple[float, float] | None:
    """Coordinates as the model wrote them (numbers, numeric strings, or both in the first field)."""
    import re
    a, b = (re.findall(r"-?\d+(?:\.\d+)?", str(args.get(k, ""))) for k in keys)
    if len(a) >= 2 and not b:
        a, b = a[:1], a[1:2]
    return (float(a[0]), float(b[0])) if a and b else None


def pointer_track(ep: dict, size: tuple[int, int]) -> list[dict]:
    """Where the agent's pointer (a mouse; on a phone, a finger) is after each of its actions, in fractions of the
    screen: actions with coordinates (OSWorld) use them; actions on an element number (AndroidWorld) are placed at
    that element in the last element table the agent got (``N: ... at (x, y)``). The pointer stays where it is
    otherwise."""
    import re
    w, h = size
    table: dict[str, tuple[float, float]] = {}
    out = []
    for t in ep["turns"]:
        for c in t.get("tool_calls") or []:
            a, name = c.get("arguments") or {}, c["name"]
            xy = None
            if name in POINT:
                if name in ("drag", "swipe"):
                    xy = _xy(a, ("x2", "y2"))
                elif "x" in a:
                    xy = _xy(a)
                elif "index" in a and str(a["index"]) in table:
                    xy = table[str(a["index"])]
            if xy is not None:
                out.append({"t": c["call_time"], "x": round(min(max(xy[0] / w, 0), 1), 4), "y": round(min(max(xy[1] / h, 0), 1), 4),
                            "kind": "move" if name in ("move", "scroll") else "click"})
            for line in (c.get("content") or "").splitlines():  # the screen's elements after this action
                m = re.match(r"^(\d+): .* at \((\d+), (\d+)\)", line)
                if m:
                    table[m.group(1)] = (float(m.group(2)), float(m.group(3)))
    return sorted(out, key=lambda p: p["t"])


def _short(x, n: int) -> str:
    s = x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)
    return s if len(s) <= n else s[:n] + " …"


def episode_view(ep: dict, root: Path, media_dir: Path, note: str | None, speak: str, tmp: Path, width: int | None = None) -> dict:
    m = ep["meta"]
    eid = m["episode_id"]
    turns, calls = [], []
    for t in ep["turns"]:
        turns.append({"id": t["id"], "role": t["role"], "s": t["start_time"], "e": t["end_time"],
                      "text": t.get("text") or "", "unsaid": t.get("unsaid") or ""})
        for c in t.get("tool_calls") or []:
            content = c.get("content") or ""
            calls.append({"turn": t["id"], "role": t["role"], "name": c["name"], "args": c.get("arguments") or {},
                          "s": c["call_time"], "e": c.get("result_time"),
                          "error": bool(c.get("error")) or content.startswith("Error"), "result": _short(content, 600)})
    frames, size = [], None
    for v in ep.get("video") or []:
        img = (v.get("image") or {}).get("uri")
        if img:
            size = size or _png_size(root / img)
            frames.append({"t": v["t"], "img": _frame(root / img, media_dir, width), "note": v.get("note") or "", "stream": v["stream"]})
    cua = m.get("cua") or {}
    spec = {(c["kind"], c["at_ms"]): c for c in (m.get("task") or {}).get("scenario", {}).get("screen_cues") or []}
    cues = []
    for c in cua.get("screen_cues") or []:
        s = spec.get((c["kind"], c["at_ms"]), {})
        cues.append({**c, "sender": s.get("sender", ""), "text": s.get("text", "")})
    # Reactive policies log one call per decision, without a model round or a camera timestamp.
    rounds = [{"t": r["t"], "ms": r.get("ms") or 0, "kind": r.get("kind", "policy"), "frame_t": r.get("frame_t"),
               "frames": r.get("frames") if r.get("frames") is not None else ([r["frame_t"]] if r.get("frame_t") is not None else []),
               "said": r.get("said") or "", "calls": r.get("calls") or ([r["call"]] if r.get("call") else [])}
              for r in m.get("agent_rounds") or []]
    video = (m.get("agent") or {}).get("video") or {}
    env_name = ((m.get("task") or {}).get("scenario") or {}).get("cua", {}).get("env")
    px = (1000, 1000) if m.get("coords") == "norm1000" else SCREEN_PX.get(env_name) or size
    pointer = pointer_track(ep, px) if px else []
    audio_name = hashlib.sha1(eid.encode()).hexdigest()[:12] + ".mp3"
    audio = _audio(ep, root, media_dir / audio_name, speak, tmp)
    clock = cua.get("clock") or {}
    return {"id": eid, "note": note or m.get("note") or "", "dur": m["duration_ms"], "end": m.get("end_reason"),
            "goal": m.get("goal") or "", "agent": (m.get("agent") or {}).get("model") or (m.get("agent") or {}).get("name", ""),
            "fps": video.get("fps"), "stream": bool(video),
            "success": cua.get("success"), "clock": {"mode": clock.get("mode"), "max_ahead_ms": clock.get("max_ahead_ms")},
            "turns": turns, "calls": calls, "frames": frames, "cues": cues, "rounds": rounds,
            "screen": list(size) if size else None, "touch": env_name in TOUCH or (m.get("task") or {}).get("scenario", {}).get("cua", {}).get("device") == "phone", "pointer": pointer,
            "audio": audio_name, "audio_kind": audio["kind"], "peaks": audio["peaks"], "peak_ms": PEAK_MS}


def build(run: str | Path, speak: str = "say", only: list[str] | None = None, title: str | None = None, width: int | None = None) -> Path:
    run = Path(run)
    media_dir = run / "player_media"
    media_dir.mkdir(exist_ok=True)
    notes = json.loads((run / "notes.json").read_text()) if (run / "notes.json").exists() else {}
    eps = [json.loads(line) for line in (run / "episodes.jsonl").read_text().splitlines() if line.strip()]
    if only:
        eps = [e for e in eps if e["meta"]["episode_id"] in only]
    tmp = Path(tempfile.mkdtemp(prefix="ig_player_"))
    try:
        views = [episode_view(e, Path(e["meta"].get("media_root") or run), media_dir, notes.get(e["meta"]["episode_id"]), speak, tmp, width)
                 for e in eps]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    data = json.dumps({"title": title or run.name, "episodes": views}, ensure_ascii=False).replace("</", "<\\/")
    page = TEMPLATE.read_text().replace("__TITLE__", html.escape(title or "Simulation replay")).replace("__DATA__", data)
    out = run / "player.html"
    out.write_text("<!doctype html>\n<meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n" + page)
    return out


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m interaction_gym.viewer.player")
    p.add_argument("run", help="a run directory with episodes.jsonl")
    p.add_argument("--speak", choices=["say", "none"], default="say", help="voice text-only turns with macOS say")
    p.add_argument("--only", nargs="*", help="episode ids to include")
    p.add_argument("--title")
    p.add_argument("--frame-width", type=int, help="scale the screen frames down to this width (smaller to copy and publish)")
    a = p.parse_args()
    print(build(a.run, a.speak, a.only, a.title, a.frame_width))


if __name__ == "__main__":
    main()
