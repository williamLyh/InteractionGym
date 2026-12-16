"""Scoring a CUA call: the benchmark's own check of the end state against what the caller *meant*, plus how the call
went — corrections and whether they came in time, whether the agent asked for a held-back value or guessed it."""

from __future__ import annotations

import re

from .backend import backend_state
from .caller import problems

VERIFIER = {
    "name": "CUA call: the benchmark's checker on the end state, the caller's intent and the timeline of the shared screen",
    "description": ("The environment's own checker judges the final state against every task as the caller meant it (which may "
                    "differ from what they first said). The same checker, run after every action on the misspoken and decoy "
                    "variants, gives when something wrong first showed, when the caller said so, and whether it could still be "
                    "undone; for a held-back value, whether the agent asked for it before acting."),
    "checks": {
        "success": "the checker passes every task as the caller meant it at the end",
        "late_correction": "the caller saw a mistake only after an action that cannot be undone",
        "asked": "withheld: the caller gave the held-back value (because the agent asked) before the task showed done",
        "guessed": "withheld: the screen showed the task done with another value before the caller gave it",
    },
}


def _said(text: str, value: str) -> bool:
    return re.search(r"(?<![\w])" + re.escape(str(value)) + r"(?![\w])", text or "", re.I) is not None


def evaluate(env, task, node: str = "user", tools: str = "tools") -> dict:
    c = env.sim.states[node]["co"]
    st = backend_state(env, tools)
    view = st["backend"].finish(st) if "backend" in st else st["view"]
    steps = c["steps"]
    for s in steps:
        s["asked"] = True  # at the end, everything the caller wanted counts
    left = problems(steps, view, final=True)
    out = {"success": all(r["want"] >= 1 for r in view["steps"]), "want": [r["want"] for r in view["steps"]], "left": left,
           "as_meant": not left, "cue": task.scenario.get("cue"), "slip": task.scenario.get("slip"),
           "withheld": task.scenario.get("withheld"), "corrections": list(c["corrections"]),
           "late_correction": any(x["late"] for x in c["corrections"]), "asks": list(c.get("asks", [])),
           "actions": st["n"], "irreversible": list(st["irreversible"]), "user_llm": list(c.get("raw", []))}
    frames = c["frames"]
    out["first_wrong_t"] = next((f["t"] for f in frames if f["problems"]), None)
    out["all_done_t"] = c.get("all_done_t")
    held = task.scenario.get("withheld")
    if held:
        turns = sorted((s for s in env.sim.states[node]["mine"].values() if s.kind is None), key=lambda s: s.t0)
        fixes = {x["t"] for x in c["corrections"]}
        given = next((s.t0 for s in turns[1:] if s.t0 not in fixes and _said(s.text or (s.data if isinstance(s.data, str) else ""), held["value"])), None)
        agent = [s for s in env.sim.states[node]["agent"].values() if (s.text or (s.data if isinstance(s.data, str) else ""))] if "agent" in env.sim.states[node] else []
        asked_q = given is not None and any("?" in (s.text or s.data) and turns[0].t0 < s.t0 < given for s in agent)
        done = next((x["n"] for x in st["checks"] if x["steps"][held["step"]]["want"] >= 1), None)
        wrong = next((f["t"] for f in frames if f["problems"]), None)
        out["given_t"] = given
        out["asked"] = asked_q and (out["all_done_t"] is None or given <= out["all_done_t"])  # the agent asked, then got it
        out["guessed"] = wrong is not None and (given is None or wrong < given)
        out["held_done_action"] = done
    return out
