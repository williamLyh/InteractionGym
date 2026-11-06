"""A watchable MP4 per robot-world episode: the head camera as the agent saw it (each frame held until the next), both
voices mixed at their times, and captions — who is speaking and what (the part actually said), the running skill and
the latest world event — on simulated time.

    python tools/robot_video.py RUN_DIR [--out DIR] [--font PATH] [--scale 2]

RUN_DIR is an ``ig run --out`` directory (its trajectory JSONL and media/). Needs ffmpeg and Pillow.
"""

from __future__ import annotations

import argparse
import glob
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from interaction_gym.media import MediaStore
from interaction_gym.traj import load

SR = 16000
FONTS = ("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", "/System/Library/Fonts/PingFang.ttc")
WHO = {"user": "用户", "agent": "机器人"}
EVENTS = {"skill_started": "开始", "skill_done": "完成", "skill_failed": "失败", "skill_stopped": "被停止", "skill_preempted": "被打断",
          "skill_paused": "暂停", "skill_resumed": "继续", "grasped": "抓住", "released": "放下", "dropped": "掉落", "grasp_empty": "没抓到",
          "stopped": "停止", "blocked": "够不到", "human_moved": "用户动手挪了"}


def _font(path: str | None, size: int):
    for p in ([path] if path else []) + list(FONTS):
        if p and os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _mix(ep: dict, media: MediaStore, dur_ms: int) -> np.ndarray:
    out = np.zeros(int(dur_ms * SR / 1000) + SR, dtype=np.float32)
    for t in ep["turns"]:
        if "media" not in t:
            continue
        a = media.load(t["media"])
        x = np.asarray(a.samples, dtype=np.float32)
        if x.size and np.abs(x).max() > 2.0:  # 16-bit PCM
            x = x / 32768.0
        if a.sr != SR:
            x = np.interp(np.arange(0, len(x), a.sr / SR), np.arange(len(x)), x).astype(np.float32)
        x = x[: int((t["end_time"] - t["start_time"]) * SR / 1000)]  # the part actually played
        i = int(t["start_time"] * SR / 1000)
        out[i : i + len(x)] += x[: len(out) - i]
    return np.clip(out, -1, 1)


def _label(ev: dict) -> str:
    what = EVENTS.get(ev.get("type"), ev.get("type", ""))
    if ev.get("type") == "human_moved":
        return f"{EVENTS['human_moved']} {ev.get('object') or ev.get('place')}" + (f"（从{ev['from_hand']}手里）" if ev.get("from_hand") else "")
    bits = [ev.get("skill") or "", ev.get("target") or ev.get("object") or "", ("→ " + ev["dest"]) if ev.get("dest") else "",
            ("(" + ev["hand"] + ")") if ev.get("hand") else ""]
    return f"{what} " + " ".join(b for b in bits if b)


def render(ep: dict, root: Path, out: Path, font_path: str | None, scale: int) -> Path:
    media = MediaStore(root)
    frames = [v for v in ep.get("video", []) if v.get("stream") == "robot.camera" and "image" in v]
    if not frames:
        raise ValueError(f"{ep.get('meta', {}).get('task_id')}: no robot.camera frames")
    dur = max([ep.get("meta", {}).get("duration_ms") or 0] + [t["end_time"] for t in ep["turns"]] + [frames[-1]["t"] + 500])
    events = [e for e in ep.get("world", {}).get("events", []) if e.get("type") in EVENTS]
    cuts = sorted({0, dur} | {f["t"] for f in frames} | {t["start_time"] for t in ep["turns"]} | {t["end_time"] for t in ep["turns"]}
                  | {e["t"] for e in events})
    cuts = [c for c in cuts if 0 <= c <= dur]
    w0 = Image.open(root / frames[0]["image"]["uri"]).size
    W, H = w0[0] * scale, w0[1] * scale
    big, small = _font(font_path, max(14, H // 22)), _font(font_path, max(12, H // 30))
    tmp = Path(tempfile.mkdtemp(prefix="robot_video_"))
    lines, cache = [], {}
    for k, (a, b) in enumerate(zip(cuts, cuts[1:])):
        if b <= a:
            continue
        fr = max((f for f in frames if f["t"] <= a), key=lambda f: f["t"], default=frames[0])
        img = cache.get(fr["image"]["uri"])
        if img is None:
            img = cache[fr["image"]["uri"]] = Image.open(root / fr["image"]["uri"]).convert("RGB").resize((W, H), Image.BICUBIC)
        im = img.copy()
        d = ImageDraw.Draw(im, "RGBA")
        y = H - 8
        for t in sorted((t for t in ep["turns"] if t["start_time"] <= a < t["end_time"]), key=lambda t: t["role"] != "user"):
            text = f"{WHO.get(t['role'], t['role'])}：{t['text']}"
            box = d.textbbox((0, 0), text, font=big)
            y -= box[3] - box[1] + 12
            d.rectangle((6, y - 4, 14 + box[2], y + box[3] - box[1] + 8), fill=(0, 0, 0, 160))
            d.text((10, y), text, font=big, fill=(255, 230, 120) if t["role"] == "user" else (150, 220, 255))
        last = [e for e in events if e["t"] <= a][-2:]
        d.rectangle((6, 6, W - 6, 10 + (len(last) + 1) * (small.size + 6)), fill=(0, 0, 0, 120))
        d.text((10, 8), f"t = {a / 1000:6.2f} s  (仿真时间)", font=small, fill=(255, 255, 255))
        for i, e in enumerate(last):
            d.text((10, 8 + (i + 1) * (small.size + 6)), f"{e['t'] / 1000:6.2f}s  {_label(e)}", font=small, fill=(200, 255, 200))
        p = tmp / f"{k:05d}.png"
        im.save(p)
        lines.append(f"file '{p}'\nduration {(b - a) / 1000:.3f}\n")
    lines.append(f"file '{p}'\n")
    (tmp / "list.txt").write_text("".join(lines))
    wav = tmp / "mix.wav"
    import wave

    pcm = (_mix(ep, media, dur) * 32767).astype("<i2").tobytes()
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm)
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(tmp / "list.txt"), "-i", str(wav),
                    "-vf", "fps=25,format=yuv420p", "-c:v", "libx264", "-crf", "23", "-c:a", "aac", "-b:a", "96k", "-shortest", str(out)], check=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out")
    ap.add_argument("--font")
    ap.add_argument("--scale", type=int, default=2)
    a = ap.parse_args()
    root = Path(a.run)
    files = sorted(glob.glob(str(root / "*.jsonl")))
    if not files:
        raise SystemExit(f"no trajectory .jsonl in {root}")
    for f in files:
        for ep in load(f):
            m = ep.get("meta", {})
            eid = ep.get("id") or f"{m.get('task_id')}_s{m.get('seed', 0)}"
            out = Path(a.out or root / "video") / f"{eid}.mp4"
            print(render(ep, root, out, a.font, a.scale))


if __name__ == "__main__":
    main()
