"""Catching thrown balls with a robot arm, two ways (``interaction_gym.cua``, adapter ``catch``, bundle ``cua_catch``).

The same agent runs every task twice on the same throws: once with the world paused while it decides (IG's data mode:
thinking costs no simulated time), once with ``--think-ms`` of simulated time per decision (eval mode: about what a
vision LLM's round takes), the ball flying meanwhile. Each call is recorded (side view | the robot's head camera) and
the two recordings of a task are stacked into one labelled comparison video.

    IG_PANDA_DIR=<dir with arm.xml + meshes> python examples/catch_demo.py --out runs/catch_demo
    python examples/catch_demo.py --ids catch_fast --seeds 0,1,2 --think-ms 0,600,2500

No model is called: the agent is the adapter's own policy (``agent/cua_reactive``) on the tracker's readout. A model
goes in its place with ``agent/screen_tool`` (``llm_ms: 0`` for the paused world, ``"measured"`` for eval).
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from interaction_gym.plugins.cli import main as ig

FONT = "/System/Library/Fonts/Helvetica.ttc"


def label(ms: int) -> str:
    return "World paused while the agent thinks (data mode)" if ms == 0 else f"World keeps running: {ms / 1000:g} s per decision (eval mode)"


def stack(videos: list[tuple[Path, str, bool]], out: Path, start_s: float, verdicts=("caught", "missed"),
          end_s: float | None = None) -> None:
    """The recordings one above the other, each with its label, its verdict and the world's clock (from ``start_s``
    to ``end_s``, the end if None)."""
    from interaction_gym.cua.adapters.catch import _encoder
    font = f"fontfile={FONT}:" if Path(FONT).exists() else ""
    ins, parts = [], []
    for i, (v, text, ok) in enumerate(videos):
        ins += ["-ss", str(start_s), *(["-t", str(end_s - start_s)] if end_s else []), "-i", str(v)]
        verdict = verdicts[0] if ok else verdicts[1]
        color = "0x1b7a2f" if ok else "0xb3261e"
        text = text.replace(":", "\\:")  # (drawtext's option separator)
        parts.append(f"[{i}:v]drawtext={font}text='{text}':x=12:y=10:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=6,"
                     f"drawtext={font}text='{verdict}':x=w-tw-14:y=10:fontsize=26:fontcolor=white:box=1:boxcolor={color}@0.9:boxborderw=6,"
                     f"drawtext={font}text='t = %{{eif\\:t+{start_s}\\:d}}.%{{eif\\:mod((t+{start_s})*10\\,10)\\:d}} s':x=12:y=h-36:fontsize=20:"
                     f"fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=5[v{i}]")
    graph = ";".join(parts) + ";" + "".join(f"[v{i}]" for i in range(len(videos))) + f"vstack=inputs={len(videos)}[out]"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *ins, "-filter_complex", graph, "-map", "[out]", "-pix_fmt", "yuv420p",
                    *_encoder(), str(out)], check=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ids", default="catch_lob,catch_fast,catch_color,catch_two")
    p.add_argument("--seeds", default="0")
    p.add_argument("--think-ms", default="0,2500", help="simulated time per decision, one run per value (0: paused world)")
    p.add_argument("--throw-at-ms", type=int, default=8000)
    p.add_argument("--start-s", type=float, default=6.5, help="the comparison video starts here (before: the caller's request)")
    p.add_argument("--out", default="runs/catch_demo")
    a = p.parse_args()
    out = Path(a.out)
    thinks = [int(x) for x in a.think_ms.split(",")]
    ids, seeds = a.ids.split(","), [int(x) for x in a.seeds.split(",")]
    results: dict[tuple, dict] = {}
    for ms in thinks:
        rec = out / f"think{ms}"
        kw = {"record_dir": str(rec / "video"), "throw_at_ms": a.throw_at_ms}
        ig(["run", "cua_catch", "--set", f"tasks.ids={json.dumps(ids)}", "--set", f"tasks.seeds={json.dumps(seeds)}",
            "--set", f"tasks.env_kw={json.dumps({'throw_at_ms': a.throw_at_ms})}", "--set", f"machine.env_kw={json.dumps(kw)}",
            "--set", f"agent.think_ms={ms}", "--out", str(rec)])
        for line in (rec / "episodes.jsonl").read_text().splitlines():
            ep = json.loads(line)
            sc = ep["meta"]["cua"]
            key = (ep["meta"]["benchmark"].split(".")[-1], ep["meta"]["task"]["scenario"]["cua"]["seed"], ms)
            results[key] = {"caught": ep["eval"]["reward"]["total"] >= 1, "decisions": len(ep["meta"].get("agent_rounds", [])),
                            "max_ahead_ms": sc.get("clock", {}).get("max_ahead_ms")}
    print(f"\n{'task':12s} {'seed':>4s} " + " ".join(f"{f'think {ms} ms':>16s}" for ms in thinks))
    for tid in ids:
        for seed in seeds:
            row = [results.get((tid, seed, ms), {}) for ms in thinks]
            print(f"{tid:12s} {seed:4d} " + " ".join(f"{('caught' if r.get('caught') else 'missed') + f' ({r.get('decisions', 0)} acts)':>16s}" for r in row))
            vids = [(out / f"think{ms}" / "video" / f"{tid}_s{seed}.mp4", label(ms), r.get("caught", False)) for ms, r in zip(thinks, row)]
            if all(v.exists() for v, _, _ in vids):
                stack(vids, out / f"{tid}_s{seed}_compare.mp4", a.start_s)
    print(f"\ncomparison videos: {out}/*_compare.mp4")


if __name__ == "__main__":
    main()
