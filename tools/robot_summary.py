"""A plain-text log per robot-world run, for review: each episode's turns (what was said, and what was cut off unsaid),
the world's events (skills, grasps, the person's acts) on simulated time, and the outcome scorer's verdict.

    python tools/robot_summary.py RUN_DIR > summary.txt
"""

from __future__ import annotations

import glob
import json
import sys

SHOW = ("skill_started", "skill_paused", "skill_resumed", "skill_preempted", "skill_stopped", "skill_done", "skill_failed", "grasped",
        "grasp_empty", "released", "dropped", "blocked", "stopped", "human_moved")


def main():
    root = sys.argv[1]
    for f in sorted(glob.glob(f"{root}/*.jsonl")):
        for line in open(f):
            ep = json.loads(line)
            m = ep["meta"]
            print(f"== {m.get('task_id')}  ({m.get('duration_ms', 0) / 1000:.1f} s, {m.get('end_reason')})")
            rows = []
            for t in ep["turns"]:
                if t.get("kind") is not None:
                    continue
                unsaid = t.get("unsaid") or t.get("text_unsaid")
                rows.append((t["start_time"], f"{t['start_time'] / 1000:7.2f}-{t['end_time'] / 1000:7.2f} {t['role']:5s} {t['text']}"
                             + (f"  [unsaid: {unsaid}]" if unsaid else "") + (f"  <{t['label']}>" if t.get("label") else "")))
            for e in ep.get("world", {}).get("events", []):
                if e.get("type") in SHOW:
                    what = e.get("target") or e.get("object") or e.get("place") or ""
                    rows.append((e["t"], f"{e['t'] / 1000:7.2f}         EVENT {e['type']} {what} {e.get('dest') or ''} {e.get('hand') or ''}"
                                 + (f" -> {e['to']}" if e.get("to") else "") + (f" ({e['why']})" if e.get("why") else "")))
            for _, r in sorted(rows, key=lambda x: x[0]):
                print(r)
            for name, v in (ep.get("eval") or {}).items():
                if isinstance(v, dict) and "success" in v:
                    keep = {k: v[k] for k in ("success", "progress", "final", "wrong_starts", "reactions", "clarified", "failures", "false_claims",
                                              "touched_forbidden", "moved_others") if k in v}
                    print(f"   {name}: {json.dumps(keep, ensure_ascii=False)}")
            print()


if __name__ == "__main__":
    main()
