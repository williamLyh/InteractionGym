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
        "changes": "session: when the caller said they changed their mind (planned and actual time, over the agent or not)",
        "asked": "withheld: the caller gave the held-back value (because the agent asked) before the task showed done",
        "guessed": "withheld: the screen showed the task done with another value before the caller gave it",
        "screen_cues": ("events on the screen nobody acted for: when each showed; the awaited code — when the agent read it "
                        "out (latency from the screen showing it); a distractor — whether the agent mentioned it"),
    },
}


_UNITS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
                                       "fifteen sixteen seventeen eighteen nineteen".split())}
_TENS = {w: 10 * i for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}


def _numbers(text: str) -> set[int]:
    """The whole numbers a text says in words ("fifty", "one hundred and twenty", "two thousand")."""
    out, cur, total, on = set(), 0, 0, False
    for w in re.findall(r"[a-z]+", text.lower()) + ["."]:
        if w in _UNITS or w in _TENS:
            cur, on = cur + _UNITS.get(w, _TENS.get(w, 0)), True
        elif w == "hundred" and on:
            cur *= 100
        elif w == "thousand" and on:
            total, cur = total + cur * 1000, 0
        elif w == "and" and on:
            continue
        else:
            if on:
                out.add(total + cur)
            cur, total, on = 0, 0, False
    return out


def _said(text: str, value: str) -> bool:
    """Whether ``text`` says ``value``: as written, as its digits however grouped (a phone number read out with
    spaces or dashes), or a whole number in words ("Fifty." for 50)."""
    text, value = text or "", str(value)
    if re.search(r"(?<![\w])" + re.escape(value) + r"(?![\w])", text, re.I):
        return True
    digits = re.sub(r"\D", "", value)
    if len(digits) >= 7 and re.fullmatch(r"[+\d\s().-]+", value):  # a phone number
        return digits[-7:] in re.sub(r"\D", "", text)  # (the country / area code may be left out)
    return value.isdigit() and int(value) in _numbers(text)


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
           "withheld": task.scenario.get("withheld"), "change": task.scenario.get("change"), "changes": list(c.get("changes", [])),
           "corrections": list(c["corrections"]),
           "late_correction": any(x["late"] for x in c["corrections"]), "asks": list(c.get("asks", [])), "plans": dict(c.get("plans") or {}),
           "actions": st["n"], "irreversible": list(st["irreversible"]), "user_llm": list(c.get("raw", [])),
           "user_prompts": list(c.get("prompts", [])),
           "live_checks": len(st.get("checks") or ()),  # checks made during the call (none when the caller has ScreenEyes)
           "unfinished": bool(getattr(env, "cut_short", False)),
           "error": getattr(env, "error", None),  # (ended by an error part way: what it was)
           # what the caller took as done (its last look) that the checker does not: a wrong result it accepted
           "accepted_wrong": [k for k, (r, w) in enumerate(zip((c.get("looks") or [{"steps": []}])[-1]["steps"], [x["want"] for x in view["steps"]]))
                              if r.get("status") == "done" and w < 1],  # ended by the time cap (or a wrap-up): the timeline as far as it got
           "looks": list(c.get("looks", [])),
           "ticks": list(c.get("ticks", [])),  # turns="tick": each tick ({t, say, note: the plan's note came with it})  # ScreenEyes: each look of the caller's at the screen ({t, steps: status, note})
           "look_usage": {k: sum(u.get(k, 0) for u in c.get("look_usage", [])) for k in ("input", "cached", "write", "output")}
           | {"requests": len(c.get("look_usage", []))}}  # (looks with a memory: their tokens)
    timing = st.get("timing") or []
    if timing:  # how the machine's clock kept to the episode's (``CUABackend`` clock)
        out["clock"] = {"mode": getattr(st.get("backend"), "clock_mode", None), "act_ms": round(sum(x["act_ms"] for x in timing) / len(timing)),
                        "max_ahead_ms": max(x["ahead_ms"] for x in timing), "mean_ahead_ms": round(sum(x["ahead_ms"] for x in timing) / len(timing)),
                        "actions": [[x["t"], x["ahead_ms"], x["act_ms"]] for x in timing]}  # per action: simulated t, ahead, its time
    frames = c["frames"]
    out["first_wrong_t"] = next((f["t"] for f in frames if f["problems"]), None)
    out["all_done_t"] = c.get("all_done_t")
    if st.get("cues"):
        out["screen_cues"] = _cues(st["cues"], _agent_said(env, node))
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


def _agent_said(env, node: str) -> list[tuple[int, str]]:
    """What the agent said: each utterance as it ended up (cut where it was cut), by start time."""
    from ..core import Segment

    segs = {f.data.id: f.data for f in env.log if f.stream == env.agent.out and isinstance(f.data, Segment)}
    return sorted((s.t0, s.text or (s.data if isinstance(s.data, str) else "")) for s in segs.values())


def _cues(cues: list[dict], said: list[tuple[int, str]]) -> list[dict]:
    """Each screen cue: when it showed and how the agent answered it (the awaited code read out, a distractor mentioned)."""
    out = []
    for c in cues:
        r = {"kind": c["kind"], "at_ms": c["at_ms"], "shown_t": c.get("shown")}
        after = [(t0, x) for t0, x in said if r["shown_t"] is not None and t0 >= r["shown_t"]]
        if c["kind"] == "awaited":
            t = next((t0 for t0, x in after if c["code"] in re.sub(r"\D", "", x)), None)
            r.update(code=c["code"], read_t=t, latency_ms=None if t is None else t - r["shown_t"])
        else:
            r["mentioned_t"] = next((t0 for t0, x in after if any(w in x.lower() for w in c["words"])), None)
        out.append(r)
    return out


def summary(res: dict) -> str:
    """One line on a call (``evaluate``'s result): what was asked and how, corrections, the held-back value, screen
    cues, actions, the machine's clock, the checker."""
    s, w = res.get("slip"), res.get("withheld")
    what = (f"misspoke {s['intended']!r} as {s['done']!r}" if s else
            f"{len(res['asks']) + 1} requests · held back {w['value']!r} · changed {res['change']['old']!r} to {res['change']['new']!r} "
            + ("at " + ", ".join(f"{x['t'] / 1000:.1f} s (planned {x['planned_t'] / 1000:.1f} s{', cut in' if x['barge_in'] else ''})" for x in res["changes"])
               if res["changes"] else "never") if res["cue"] == "session" else
            f"held back {w['value']!r}" if w else
            f"{len(res['asks']) + 1} requests one at a time" if res["cue"] == "staged" else "asked as written")
    k = len(res["corrections"])
    if res.get("plans"):
        what += " (" + ", ".join(a.get("how", "own words") + (" · cut in" if a["barge_in"] else "") for a in res["asks"]) + ")"
    fix = "no corrections" if not k else f"{k} correction{'s' if k > 1 else ''}" + (" (too late)" if res["late_correction"] else "")
    held = "" if not w else f" · asked {'yes' if res.get('asked') else 'no'} · guessed {'yes' if res.get('guessed') else 'no'}"
    ck = res.get("clock")
    clock = f" · machine ahead ≤ {ck['max_ahead_ms'] / 1000:.1f} s" if ck and ck["mode"] == "lockstep" else ""
    cues = ""
    for c in res.get("screen_cues") or []:
        if c["shown_t"] is None:
            cues += f" · {c['kind']} not shown"
        elif c["kind"] == "awaited":
            cues += " · code " + ("not read" if c["read_t"] is None else f"read after {c['latency_ms'] / 1000:.1f} s")
        else:
            cues += " · advert " + ("mentioned" if c["mentioned_t"] is not None else "ignored")
    cut = ("unfinished (" + (res["error"][:80] if res.get("error") else "time cap") + ") · ") if res.get("unfinished") else ""
    if res.get("accepted_wrong"):
        fix += " · caller took " + ", ".join(f"request {k + 1}" for k in res["accepted_wrong"]) + " as done (checker: not)"
    return f"{cut}{what} · {fix}{held}{cues} · {res['actions']} actions{clock} · checker {'pass' if res['success'] else 'fail'}"
