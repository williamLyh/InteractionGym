"""The caller of a CUA call: asks for the task, watches the shared screen, corrects what the world shows wrong.

``CUACaller`` is the co-browsing caller (``integrations.cobrowse.CoUser``, with the staged requests of
``integrations.openapps.AppUser``) with eyes that work for any adapter: ``CheckEyes`` reads only the checker's
verdicts that ``cua.backend.CUABackend`` puts in each frame's ``view``. A problem is a variant of an asked task —
the misspoken value, or a decoy — that the state satisfies while the true task is not: "the screen shows it done with
Bob, where you want Alice". Nothing is judged by the LLM, which only words the turn.
"""

from __future__ import annotations

import re

from ..integrations import cobrowse as co
from ..integrations import openapps as oa


class Problem(str):
    """A problem the caller sees; ``final``: it can no longer be undone (an irreversible action came after it)."""

    final = False


def _value(step: dict, name: str) -> tuple[str, str]:
    """(what the screen shows, what the caller wants) for variant ``name`` of ``step``."""
    v = step["variants"][name]
    slot = step["slots"][v["slot"]]
    return str(v["value"]), slot["text"]


def problems(steps: list[dict], view: dict, final: bool = False) -> list[str]:
    out = []
    for k, (step, row) in enumerate(zip(steps, view["steps"])):
        if not step.get("asked", True) or row["want"] >= 1:
            continue
        for name, score in row["variants"].items():
            if score >= 1:
                shown, want = _value(step, name)
                p = Problem(f"the screen shows it done with {shown!r} where you want {want!r} ({step['want']})")
                p.final = bool(view.get("irreversible"))
                out.append(p)
    if final:
        out += [Problem(f"not done: {s['want']}") for s, row in zip(steps, view["steps"]) if s.get("asked", True) and row["want"] < 1
                and not any(v >= 1 for v in row["variants"].values())]
    return out


def describe(steps: list[dict], view: dict | None) -> str:
    if view is None:
        return "The shared screen shows the start screen."
    lines = []
    for k, (step, row) in enumerate(zip(steps, view["steps"])):
        if not step.get("asked", True):
            continue
        lines.append(f"- {step['want']}: " + ("done, as you want it" if row["want"] >= 1 else
                                                "done, but not as you want it" if any(v >= 1 for v in row["variants"].values()) else
                                                "not shown done yet (the check can lag a few seconds behind the screen)"
                                                if k in view.get("lagging", ()) else "not done yet"))
    return "The shared screen shows:\n" + "\n".join(lines)


class CheckEyes:
    """How the caller reads the screen of any CUA adapter (for ``cobrowse.CoUser``): from the checker's verdicts."""

    problems = staticmethod(problems)
    describe = staticmethod(describe)

    @staticmethod
    def satisfied(step: dict, view: dict) -> bool:
        return view["steps"][step["stage_index"]]["want"] >= 1

    @staticmethod
    def want(steps: list[dict]) -> str:
        return "; ".join(s["want"] for s in steps)

    @staticmethod
    def misspoke(slip: dict | None, steps: list[dict], view: dict) -> bool:
        return bool(slip) and view["steps"][slip["step"]]["variants"].get("slip", 0) >= 1

    @staticmethod
    def late(view: dict, problems: list[str]) -> bool:
        return bool(problems) and all(getattr(p, "final", False) for p in problems)

    late_note = ("(You look at the shared screen: {problems}. It cannot be undone any more. Say so briefly, and say "
                 "what you want now.)")


class CUASource(co.CoSource):
    """``CoSource`` that shows the caller LLM its own first turn as it *meant* it. A person who misspoke a value does
    not notice until the screen shows it, or the agent reads it back; an LLM that reads its own wrong words next to
    what it wants corrects itself at once (seen on AndroidWorld, 2026-12-17: seven unprompted corrections)."""

    def messages(self, task, convo, barge_in=False):
        msgs = super().messages(task, convo, barge_in)
        said, meant = task.scenario.get("first_turn"), task.scenario.get("first_turn_meant")
        if said and meant and said != meant:
            for m in msgs[1:]:
                if m["role"] == "assistant" and said in m["content"]:
                    m["content"] = m["content"].replace(said, meant)
                    break
        return msgs


STILL_WAITING = ("(What you asked for is done on the shared screen, but nobody has read the verification code out to you "
                 "yet: you stay on the line and wait for it.)")


_STOP = {"could", "would", "please", "help", "thanks", "thank", "also", "that", "this", "with", "from", "have", "your",
         "make", "want", "like", "just", "about", "there", "their", "they", "them", "then", "next", "great", "okay"}


class CUACaller(oa.AppUser):
    """The caller on any CUA adapter's screen. Staged calls: the next task is asked ``think_ms`` after the screen shows
    the ones asked so far done (and nothing wrong); when all is done they thank and hang up — but a caller waiting for
    a code on the screen (``screen_cues``) stays on the line until the agent has read it out, or ``wait_ms`` after it
    arrived."""

    eyes = CheckEyes

    def __init__(self, *args, wait_ms: int = 30_000, lag_ms: int = 10_000, **kw):
        super().__init__(*args, **kw)
        self.wait_ms, self.lag_ms = wait_ms, lag_ms

    def init_state(self, task, rng):
        st = super().init_state(task, rng)
        for k, s in enumerate(st["co"]["steps"]):
            s["stage_index"] = k
        awaited = [c for c in task.scenario.get("screen_cues") or [] if c["kind"] == "awaited"]
        st["co"]["awaited"] = {"code": awaited[0]["code"], "until": awaited[0]["at_ms"] + self.wait_ms, "heard_t": None} if awaited else None
        return st

    @staticmethod
    def _waiting(c, t) -> bool:
        a = c.get("awaited")
        return a is not None and a["heard_t"] is None and t < a["until"]

    async def step(self, st, t, inbox):
        st["co"]["agent_t0"] = sorted(s.t0 for s in st["agent"].values())  # (for _see: when the agent spoke)
        return await super().step(st, t, inbox)

    def _see(self, c, t, view):
        # a step not shown done may only be the check lagging until lag_ms after the agent first spoke since it was asked
        lagging = set()
        for k, s in enumerate(c["steps"]):
            asked_t = 0 if s["stage"] == 0 else next((a["t"] for a in c["asks"] if a["stage"] == s["stage"]), None)
            spoke = next((x for x in c.get("agent_t0", ()) if asked_t is not None and x > asked_t), None)
            if asked_t is not None and (spoke is None or t - spoke < self.lag_ms):
                lagging.add(k)
        view = {**view, "lagging": lagging}
        super()._see(c, t, view)
        if c["all_done_t"] is not None and self._waiting(c, t):
            c["extra"] = "\n\n" + STILL_WAITING

    @staticmethod
    def _content(text: str) -> set[str]:
        return {w for w in re.findall(r"[a-z0-9']+", (text or "").lower()) if len(w) > 3 and w not in _STOP}

    def _asked_already(self, st) -> None:
        """A caller LLM that sees the screen may ask for the next step in its own words before the scripted ask: a line
        of its own that carries most of a pending step's content words counts as asking it (no second ask)."""
        c = st["co"]
        pending = [s for s in c["steps"] if not s["asked"]]
        if not pending or c.get("note"):  # (told to ask it: that line is the request, ``AppUser._took``)
            return
        nxt = min(s["stage"] for s in pending)
        since = c["asks"][-1]["t"] if c["asks"] else 0
        lines = [seg for seg in st["mine"].values() if seg.kind is None and seg.t0 > since]  # (a turn said in pieces: together)
        if not lines or all(seg.id in c.setdefault("read_ids", set()) for seg in lines):
            return
        c["read_ids"] |= {seg.id for seg in lines}
        words = set().union(*(self._content(seg.text) for seg in lines))
        last = max(lines, key=lambda seg: seg.t0)
        for s in pending:
            # (against the request as scripted, or as the goal says it: a long scripted sentence has words they need not use)
            wants = [w for w in (self._content(s.get("said")), self._content(s.get("want"))) if w]
            if s["stage"] == nxt and any(len(words & w) >= max(2, 0.6 * len(w)) for w in wants):
                s["asked"] = True
                c["asks"].append({"t": last.t0, "stage": nxt, "barge_in": False, "said": " ".join(seg.text for seg in lines), "own_words": True})
        if all(s["asked"] for s in c["steps"]) and c.get("next_at") is not None and c.get("all_done_t") is None:
            c["next_at"] = None

    async def _notice(self, st, t):
        self._asked_already(st)
        c, a = st["co"], st["co"].get("awaited")
        if a is not None and a["heard_t"] is None:
            said = next((x for x in st["agent"].values() if x.t0 <= t and a["code"] in re.sub(r"\D", "", x.text or "")), None)
            if said is not None:
                a["heard_t"] = said.t0
                if c["all_done_t"] is not None:
                    c["extra"], c["next_at"] = "\n\n" + oa.ALL_DONE, t + self.idle_ms
        if c["all_done_t"] is not None and self._waiting(c, t) and (c["next_at"] is None or c["next_at"] < a["until"]):
            c["next_at"] = a["until"]  # (hang up when the wait is over, unless the code comes first)
        return await super()._notice(st, t)


class RuleCaller:
    """A caller "LLM" without a model, for plumbing runs: it reads only what the prompt tells it (the problem the
    screen shows, everything done, a held-back value) and answers by rule; otherwise it stays silent."""

    model = "rule-caller"

    def __init__(self):
        self.calls = 0

    async def chat(self, msgs, **kw) -> str:
        import re

        self.calls += 1
        last, system = msgs[-1]["content"], msgs[0]["content"]
        if "cannot be undone" in last:
            return "Oh no, that's not what I wanted, and it can't be undone now. ###STOP###"
        if "Tell the assistant right away" in last:
            m = re.search(r"where you want '([^']*)'", last)
            return f"Wait, that's wrong: it should be {m.group(1)}." if m else "Wait, that's not what I wanted."
        if "Everything you wanted is now done" in last:
            return "Great, thanks! ###STOP###"
        held = re.search(r"it is (.+?)\. Do not offer it", system)
        if held and "?" in last.split("(")[0]:
            return f"It's {held.group(1)}."
        return "[silent]"
