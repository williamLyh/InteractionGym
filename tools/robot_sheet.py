"""Keyframe contact sheets per robot-world episode (for review): the head camera at the start, at every skill event and at
the end, 4 per row, each captioned with its time and event.

    python tools/robot_sheet.py RUN_DIR [--out DIR]
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

from PIL import Image, ImageDraw

KEY = ("skill_started", "skill_paused", "skill_resumed", "skill_preempted", "skill_stopped", "grasped", "released", "dropped",
       "skill_done", "skill_failed", "human_moved", "blocked")


def sheet(ep: dict, root: Path, out: Path, w: int = 256, h: int = 192) -> Path:
    fr = [v for v in ep["video"] if v["stream"] == "robot.camera" and "image" in v]
    marks = [(0, "start")] + [(e["t"], f"{e['type']} {e.get('object') or e.get('target') or e.get('place') or ''} {e.get('hand') or ''}")
                              for e in ep.get("world", {}).get("events", []) if e["type"] in KEY] + [(fr[-1]["t"], "end")]
    tiles = []
    for t, label in marks:
        f = max((v for v in fr if v["t"] <= t + 200), key=lambda v: v["t"], default=fr[0])
        im = Image.open(root / f["image"]["uri"]).convert("RGB").resize((w, h))
        d = ImageDraw.Draw(im, "RGBA")
        d.rectangle((0, 0, w, 14), fill=(0, 0, 0, 150))
        d.text((3, 1), f"{len(tiles) + 1}. {t / 1000:.2f}s {label}"[:48], fill=(255, 255, 255))
        tiles.append(im)
    W = Image.new("RGB", (w * 4, h * ((len(tiles) + 3) // 4)))
    for i, im in enumerate(tiles):
        W.paste(im, ((i % 4) * w, (i // 4) * h))
    W.save(out, quality=70)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out")
    a = ap.parse_args()
    root = Path(a.run)
    od = Path(a.out or root / "video")
    od.mkdir(parents=True, exist_ok=True)
    for f in sorted(glob.glob(str(root / "*.jsonl"))):
        for line in open(f):
            ep = json.loads(line)
            print(sheet(ep, root, od / f"{ep['meta'].get('task_id')}_sheet.jpg"))


if __name__ == "__main__":
    main()
