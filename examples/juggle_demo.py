"""Two robot arms passing balls, two ways (``interaction_gym.cua``, adapter ``juggle``, bundle ``cua_juggle``) — the
second demo after ``catch_demo.py``, with the same comparison: the world paused while the agent decides (IG's data
mode) against ``--think-ms`` of simulated time per decision (eval mode), the balls flying meanwhile. Each call is
recorded (side view | the overview the agent sees) and a task's recordings are stacked into one labelled video.

    IG_PANDA_DIR=<dir with arm.xml + meshes> python examples/juggle_demo.py --out runs/juggle_demo
    python examples/juggle_demo.py --ids juggle_three --seeds 0,1 --think-ms 0,150,300

No model is called: the agent is the adapter's own policy (``agent/cua_reactive``) on the tracker's readout.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from interaction_gym.plugins.cli import main as ig

sys.path.insert(0, str(Path(__file__).parent))
from catch_demo import label, stack


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ids", default="pass_two,juggle_three,juggle_three_fast")
    p.add_argument("--seeds", default="0")
    p.add_argument("--think-ms", default="0,300,1000", help="simulated time per decision, one run per value (0: paused world)")
    p.add_argument("--start-s", type=float, default=3.0, help="the comparison video starts here (before: the caller's request)")
    p.add_argument("--out", default="runs/juggle_demo")
    a = p.parse_args()
    out = Path(a.out)
    thinks = [int(x) for x in a.think_ms.split(",")]
    ids, seeds = a.ids.split(","), [int(x) for x in a.seeds.split(",")]
    results: dict[tuple, dict] = {}
    for ms in thinks:
        rec = out / f"think{ms}"
        ig(["run", "cua_juggle", "--set", f"tasks.ids={json.dumps(ids)}", "--set", f"tasks.seeds={json.dumps(seeds)}",
            "--set", f"machine.env_kw={json.dumps({'record_dir': str(rec / 'video')})}", "--set", f"agent.think_ms={ms}",
            "--out", str(rec)])
        for line in (rec / "episodes.jsonl").read_text().splitlines():
            ep = json.loads(line)
            key = (ep["meta"]["benchmark"].split(".")[-1], ep["meta"]["task"]["scenario"]["cua"]["seed"], ms)
            log = json.loads((rec / "video" / f"{key[0]}_s{key[1]}.json").read_text())
            results[key] = {"ok": ep["eval"]["reward"]["total"] >= 1, "passes": log["passes"], "dropped": bool(log["dropped"])}
    print(f"\n{'task':18s} {'seed':>4s} " + " ".join(f"{f'think {ms} ms':>18s}" for ms in thinks))
    for tid in ids:
        for seed in seeds:
            row = [results.get((tid, seed, ms), {}) for ms in thinks]
            print(f"{tid:18s} {seed:4d} " + " ".join(f"{('done' if r.get('ok') else 'dropped' if r.get('dropped') else 'short') + f' ({r.get('passes', 0)} caught)':>18s}" for r in row))
            vids = [(out / f"think{ms}" / "video" / f"{tid}_s{seed}.mp4", label(ms), r.get("ok", False)) for ms, r in zip(thinks, row)]
            if all(v.exists() for v, _, _ in vids):
                stack(vids, out / f"{tid}_s{seed}_compare.mp4", a.start_s, verdicts=("done", "dropped"))
    print(f"\ncomparison videos: {out}/*_compare.mp4")


if __name__ == "__main__":
    main()
