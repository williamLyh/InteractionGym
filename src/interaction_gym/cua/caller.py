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


def _row(step: dict, row: dict) -> tuple[float, dict]:
    """(how far the screen shows the step as the caller wants it now, the variants that would be a mistake): until a
    session's caller has changed their mind (``spoken``'s "session"), the old value is what they want."""
    ch = step.get("change")
    if ch and ch.get("told_t") is None:
        return row["variants"].get("before", 0.0), {}
    return row["want"], row["variants"]


def problems(steps: list[dict], view: dict, final: bool = False) -> list[str]:
    out = []
    for k, (step, row) in enumerate(zip(steps, view["steps"])):
        want, variants = _row(step, row)
        if not step.get("asked", True) or want >= 1:
            continue
        for name, score in variants.items():
            if score >= 1:
                shown, want = _value(step, name)
                p = Problem(f"the screen shows it done with {shown!r} where you want {want!r} ({step['want']})")
                at = row.get("since", {}).get(name)  # (only an irreversible action since it showed makes it too late)
                p.final = any(at is None or i["n"] >= at for i in view.get("irreversible") or ())
                out.append(p)
    if final:
        out += [Problem(f"not done: {s['want']}") for s, row in zip(steps, view["steps"]) if s.get("asked", True) and _row(s, row)[0] < 1
                and not any(v >= 1 for v in _row(s, row)[1].values())]
    return out


def describe(steps: list[dict], view: dict | None) -> str:
    if view is None:
        return "The shared screen shows the start screen."
    lines = []
    for k, (step, row) in enumerate(zip(steps, view["steps"])):
        if not step.get("asked", True):
            continue
        want, variants = _row(step, row)
        lines.append(f"- {step['want']}: " + ("done, as you want it" if want >= 1 else
                                                "done, but not as you want it" if any(v >= 1 for v in variants.values()) else
                                                "not shown done yet (the check can lag a few seconds behind the screen)"
                                                if k in view.get("lagging", ()) else "not done yet"))
    return "The shared screen shows:\n" + "\n".join(lines)


class CheckEyes:
    """How the caller reads the screen of any CUA adapter (for ``cobrowse.CoUser``): from the checker's verdicts."""

    problems = staticmethod(problems)
    describe = staticmethod(describe)

    @staticmethod
    def satisfied(step: dict, view: dict) -> bool:
        return _row(step, view["steps"][step["stage_index"]])[0] >= 1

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
        co_ = co._EYES.get(None)
        for st in (co_ or {}).get("steps", ()):  # (a changed mind: what they want is the new value from then on)
            ch = st.get("change")
            if ch and ch.get("told_t") is not None and isinstance(msgs[0]["content"], str):
                msgs[0] = {**msgs[0], "content": msgs[0]["content"].replace(ch["want_old"], ch["want_new"])}
        said, meant = task.scenario.get("first_turn"), task.scenario.get("first_turn_meant")
        if said and meant and said != meant:
            for m in msgs[1:]:
                if m["role"] == "assistant" and said in m["content"]:
                    m["content"] = m["content"].replace(said, meant)
                    break
        return msgs


CHANGE_NOTE = ("(You have just changed your mind: you now want {new!r} instead of {old!r} — {want}. Tell the assistant "
               "right now, briefly and in your own words, whatever it is doing, even if it has already done it the old way.)")
CHANGE_SAID = "Oh wait, actually, could you make that {new} instead of {old}?"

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
        st["co"]["changes"] = []
        for k, s in enumerate(st["co"]["steps"]):
            s["stage_index"] = k
            if s.get("change"):
                s["change"]["want_old"] = s["want"]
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
        rows = list(view["steps"])
        for k, s in enumerate(c["steps"]):  # a changed mind: the old value on the screen is a mistake only lag_ms after saying so
            told = (s.get("change") or {}).get("told_t")
            if told is not None and t - told < self.lag_ms and rows[k]["variants"].get("before", 0) >= 1:
                rows[k] = {**rows[k], "variants": {**rows[k]["variants"], "before": 0.0}}
        view = {**view, "steps": rows, "lagging": lagging}
        super()._see(c, t, view)
        if c["all_done_t"] is not None and any(s.get("change") and s["change"].get("told_t") is None and s["asked"] for s in c["steps"]):
            c["extra"], c["next_at"] = "", t  # (a change of mind still to come: said now, not a goodbye)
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
                c["asks"].append({"t": last.t0, "end": last.end, "stage": nxt, "barge_in": False, "said": " ".join(seg.text for seg in lines),
                                  "own_words": True})
        if all(s["asked"] for s in c["steps"]) and c.get("next_at") is not None and c.get("all_done_t") is None:
            c["next_at"] = None

    def _change_due(self, st) -> tuple[int, int] | None:
        """(step, when) of a change of mind still to come: ``ms`` after the caller finished asking for that step."""
        c = st["co"]
        for k, s in enumerate(c["steps"]):
            ch = s.get("change")
            if not ch or ch.get("told_t") is not None or not s["asked"]:
                continue
            if s["stage"] == 0:
                first = min((x for x in st["mine"].values() if x.kind is None), key=lambda x: x.t0, default=None)
                t0 = None if first is None else first.end
            else:
                t0 = next((a.get("end", a["t"]) for a in c["asks"] if a["stage"] == s["stage"]), None)
            if t0 is not None:
                return k, t0 + ch["ms"]
        return None

    async def _change(self, st, t, k):
        """The caller says they now want the new value (the LLM words it; the scripted line if it says nothing)."""
        c = st["co"]
        s, ch = c["steps"][k], c["steps"][k]["change"]
        agent = self._latest(st["agent"], t)
        talking = agent is not None and agent.active(t)
        c["extra"] = "\n\n" + CHANGE_NOTE.format(new=ch["new"], old=ch["old"], want=ch["want_new"])
        frames, wake = await self._speak(st, t, t, barge_in=talking, intent="other")
        how = "own words"
        if not any(x.kind is None and x.t0 >= t and (x.text or "").strip() for x in st["mine"].values()):
            more, wake = await self._speak(st, t, t, oa.UserTurn(CHANGE_SAID.format(new=ch["new"], old=ch["old"])), barge_in=talking, intent="other")
            frames, how = frames + more, "scripted"
        said = min((x for x in st["mine"].values() if x.kind is None and x.t0 >= t), key=lambda x: x.t0, default=None)
        c["extra"], ch["told_t"], s["want"] = "", t, ch["want_new"]
        c["all_done_t"] = c["next_at"] = None  # (the screen is seen afresh against the new value)
        c["changes"].append({"step": k, "t": t, "planned_t": self._planned_change_t(st, k), "barge_in": talking, "how": how,
                             "said": said.text if said is not None else None, "old": ch["old"], "new": ch["new"]})
        return frames, wake

    def _planned_change_t(self, st, k):
        ch = st["co"]["steps"][k]["change"]
        told, ch["told_t"] = ch["told_t"], None
        due = self._change_due(st)
        ch["told_t"] = told
        return due[1] if due is not None else None

    async def _notice(self, st, t):
        c = st["co"]
        due = self._change_due(st)
        if due is not None:  # a planned change of mind: at its time, or before hanging up if all is done sooner
            k, at = due
            if t >= at or c["all_done_t"] is not None:
                mine = self._mine(st)
                if c.get("note") is None and st["planned"] is None and not st["pending"] and not (mine is not None and mine.end > t):
                    return await self._change(st, t, k)
                return [], t + 300
            frames, wake = await self._notice_rest(st, t)
            return frames, min((w for w in (wake, at) if w is not None), default=None)
        return await self._notice_rest(st, t)

    async def _notice_rest(self, st, t):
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
        if "You have just changed your mind" in last:
            m = re.search(r"you now want '([^']*)' instead of '([^']*)'", last)
            return f"Oh, actually, make it {m.group(1)} instead of {m.group(2)}." if m else "[silent]"
        if "Everything you wanted is now done" in last:
            return "Great, thanks! ###STOP###"
        held = re.search(r"it is (.+?)\. Do not offer it", system)
        if held and "?" in last.split("(")[0]:
            return f"It's {held.group(1)}."
        return "[silent]"
