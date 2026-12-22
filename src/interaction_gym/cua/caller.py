"""The caller of a CUA call: asks for the task, watches the shared screen, corrects what the world shows wrong.

``CUACaller`` is the co-browsing caller (``integrations.cobrowse.CoUser``, with the staged requests of
``integrations.openapps.AppUser``) with eyes that work for any adapter, one of two:

- ``ScreenEyes`` (``eyes="screen"``): as a person on the call sees it — the caller LLM looks at the shared screen's
  picture with what it has heard, and says of each request whether it looks done, wrong (what it sees) or not done
  yet. What the screen does not show (inside a file) they take the assistant's word for; they can be wrong, as a
  person can. Whether the work was really done is the framework's to say (the final check), not the caller's.
- ``CheckEyes`` (``eyes="check"``): the checker's verdicts that ``cua.backend.CUABackend`` puts in each frame's
  ``view`` (it needs ``live_check``). A problem is a variant of an asked task — the misspoken value, or a decoy — that
  the state satisfies while the true task is not: "the screen shows it done with Bob, where you want Alice". Nothing
  is judged by the LLM, which only words the turn.
"""

from __future__ import annotations

import json
import re
import time

from ..agents.memory import Pictures, cutoff
from ..integrations import cobrowse as co
from ..integrations import openapps as oa
from ..tools import CALL, RESULT
from ..user import STOP, UserTurn, _pause, _spoken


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


LOOK = ("You are on a phone call with an assistant who is using your computer for you; you watch its screen, shared "
        "on the call (the image). You have asked for:\n{asked}\n\nWhat was said lately:\n{heard}\n\nFor each request, "
        "say how it looks to you now, from what the screen shows and what you have heard — you see only the screen, "
        "not inside files or anything off it: what the screen cannot show, you take the assistant's word for, unless "
        "the screen says otherwise.\n- done: it looks done as you want it (or the assistant said so and nothing on the "
        "screen says otherwise)\n- wrong: the screen shows it done differently from what you want (another value, "
        "name or place)\n- not_yet: not done yet, or still under way\n\nReply with JSON only: "
        '[{{"n": 1, "status": "done" | "wrong" | "not_yet", "note": "what you see, a few words"}}, ...]')


# the looks with a memory (CUACaller(look_llm=...)): what it saw and heard, in order, then the question
LOOK_SYSTEM = ("You are on a phone call with an assistant who is using your computer for you; you watch its screen, shared "
               "on the call. Below, in order: the screen each time you looked at it (each picture followed by its time) and "
               "what was said in between (You: / Assistant:). Only the last few seconds of pictures are kept.")
LOOK_ASK = ("You have asked for:\n{asked}\n\nFor each request, say how it looks to you now, from the latest screen and what "
            "you have heard — you see only the screen, not inside files or anything off it: what the screen cannot show, you "
            "take the assistant's word for, unless the screen says otherwise.\n- done: it looks done as you want it (or the "
            "assistant said so and nothing on the screen says otherwise)\n- wrong: the screen shows it done differently "
            "from what you want (another value, name or place)\n- not_yet: not done yet, or still under way\n\nReply with "
            'JSON only: [{{"n": 1, "status": "done" | "wrong" | "not_yet", "note": "what you see, a few words"}}, ...]')


# the caller's tick (CUACaller(turns="tick")): a fixed-rate look at the screen and the call that also decides whether
# to say something now
TICK_SYSTEM = ("{persona}\n\nThe call goes on in real time. About once a second you look at the shared screen and listen, "
               "and decide whether to say something right now. Below, in order: the screen each time you looked (each "
               "picture followed by its time), what was said in between (You: / Assistant:) and what you decided each "
               "time. Only the last few seconds of pictures are kept.")
TICK_ASK = ("It is now {now:.1f} s into the call. {state}\n\nYou have asked for:\n{asked}{note}\n\nFirst, for each request, "
            "how it looks to you now, from the latest screen and what you have heard — you see only the screen, not inside "
            "files or anything off it: what the screen cannot show, you take the assistant's word for, unless the screen "
            "says otherwise.\n- done: it looks done as you want it (or the assistant said so and nothing on the screen says "
            "otherwise)\n- wrong: the screen shows it done differently from what you want (another value, name or place)\n"
            "- not_yet: not done yet, or still under way\n\nThen decide whether to speak now, as a real caller would. Most "
            "of the time you just watch and say nothing. Speak when the assistant asked you something, when the screen "
            "shows something wrong, when a note in brackets above tells you to, or when you have waited long with nothing "
            "happening. You may cut in while the assistant is talking if it matters now. Spoken words only, one or two "
            "short sentences; no thanks or pleasantries unless you are ending the call. To end the call, say goodbye and "
            "end with " + STOP + ".\n\nReply with JSON only: "
            '{{"steps": [{{"n": 1, "status": "done" | "wrong" | "not_yet", "note": "what you see, a few words"}}, ...], '
            '"say": "your words, or [silent]"}}')
SILENT = "[silent]"
UNSEEN_WORD_MS = 8000  # a goodbye on a request the screen cannot show needs the assistant's word this recently


class ScreenEyes:
    """How the caller reads the screen as a person on the call does (``CUACaller(eyes="screen")``): the view is the
    caller LLM's own look (``LOOK``) — per step ``{"status": "done" | "wrong" | "not_yet", "note"}`` — not the
    checker's."""

    @staticmethod
    def problems(steps: list[dict], view: dict, final: bool = False) -> list[str]:
        out = []
        for step, row in zip(steps, view["steps"]):
            if step.get("asked", True) and row["status"] == "wrong":
                out.append(Problem(f"the screen shows {row['note'] or 'it done another way'}, where you want: {step['want']}"))
            elif final and step.get("asked", True) and row["status"] != "done":
                out.append(Problem(f"not done: {step['want']}"))
        return out

    @staticmethod
    def describe(steps: list[dict], view: dict | None) -> str:
        if view is None:
            return "The shared screen shows the start screen."
        words = {"done": "done, as you want it", "wrong": "done, but not as you want it", "not_yet": "not done yet"}
        lines = [f"- {s['want']}: {words[row['status']]}" + (f" ({row['note']})" if row["note"] else "")
                 for s, row in zip(steps, view["steps"]) if s.get("asked", True)]
        return "The shared screen, as you see it:\n" + "\n".join(lines)

    @staticmethod
    def satisfied(step: dict, view: dict) -> bool:
        return view["steps"][step["stage_index"]]["status"] == "done"

    want = CheckEyes.want

    @staticmethod
    def misspoke(slip: dict | None, steps: list[dict], view: dict) -> bool:
        """The screen shows what the caller misspoke (they see their own words there)."""
        if not slip:
            return False
        said = str(slip.get("said") or slip.get("value") or "").lower()
        return bool(said) and said in (view["steps"][slip["step"]]["note"] or "").lower()

    @staticmethod
    def late(view: dict, problems: list[str]) -> bool:
        return False  # (whether it can still be undone is not on the screen)


SPOKEN_FIRST = ("Rewrite this request as the caller would actually say it at the start of a phone call to an assistant "
                "using their computer: casual and spoken, contractions, one or two short sentences, any natural opening "
                "(not always a greeting). Keep every name, number, file name, setting and value exactly as written; drop "
                "nothing the assistant needs. Reply with the words only.\n\nRequest: {text}")


def _keep(text: str) -> set[str]:
    """What a rewording must keep: numbers, quoted names, names in capitals or with _ . / %, mid-sentence."""
    quoted = {q.lower() for q in re.findall(r"[\"“'‘]([^\"”'’]{2,})[\"”'’]", text)}
    words = re.findall(r"[\w./%+:-]+", text)
    out = {w.lower() for k, w in enumerate(words) if re.search(r"\d|[_./%]", w) or (k and w[:1].isupper() and w.lower() not in ("i", "i'm"))}
    return {w.strip(".:") for w in out | quoted if w.strip(".:")}


class CUASource(co.CoSource):
    """``CoSource`` that shows the caller LLM its own first turn as it *meant* it. A person who misspoke a value does
    not notice until the screen shows it, or the agent reads it back; an LLM that reads its own wrong words next to
    what it wants corrects itself at once (seen on AndroidWorld, 2026-12-17: seven unprompted corrections).

    ``spoken_first``: the caller says the first request in their own spoken words (the LLM rewords the benchmark's
    written instruction, ``SPOKEN_FIRST``), kept only when every value ``_keep`` finds survives (else as written); the
    written one stays in ``scenario["first_turn_written"]``."""

    def __init__(self, llm, *args, spoken_first: bool = False, instructions: str = "", **kw):
        super().__init__(llm, *args, **kw)
        self.spoken_first = spoken_first
        self.instructions = instructions

    async def next(self, i, task, convo, **kw):
        if i == 0 and self.spoken_first and "first_turn_written" not in task.scenario:
            await self._reword_first(task.scenario)
        return await super().next(i, task, convo, **kw)

    async def _reword_first(self, sc: dict) -> None:
        if sc.get("slip") or (sc.get("withheld") and sc.get("cue") != "session") or sc["first_turn"] != sc.get("first_turn_meant", sc["first_turn"]):
            return  # (a session's held-back value is in a later request's wording or a vague phrase the rewrite may say its own way)
        text = sc["first_turn"].removeprefix("Hi! ")
        want = _keep(text)
        for _ in range(2):
            try:
                llm = getattr(self.llm, "inner", self.llm)  # (not one of the call's lines: kept off its record)
                new = (await llm.chat([{"role": "user", "content": SPOKEN_FIRST.format(text=text)}])).strip().strip('"')
            except Exception:  # noqa: BLE001 — (e.g. the reasoning used up max_tokens: the request is said as written)
                continue
            if new and all(w in new.lower() for w in want):
                sc["first_turn_written"], sc["first_turn"], sc["first_turn_meant"] = sc["first_turn"], new, new
                return

    def messages(self, task, convo, barge_in=False):
        msgs = super().messages(task, convo, barge_in)
        if self.instructions:
            msgs[0] = {**msgs[0], "content": msgs[0]["content"] + "\n" + self.instructions}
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
    arrived.

    The caller hangs up (``st["hung_up"]``: the time; ``Env`` ends the call there): ``bye_ms`` after the last words
    once they have said goodbye and the agent's answer, if any, has ended; or, with every request asked, after
    ``quiet_ms`` in which nobody spoke and the agent did nothing on the screen (done, or given up on) — never while an
    action of the agent's is still under way (typing a long text, say: they see it at work). None: never. And,
    with ``end_on_ended_ms``, that long after the machine says the task has ended (``Obs.ended``: a game won or lost,
    say), whatever was said.

    ``eyes``: "check" (``CheckEyes``: the checker's verdicts, which the backend must make during the call) or "screen"
    (``ScreenEyes``: the caller LLM looks at the screen — when the screen has changed or someone has spoken since its
    last look, at most every ``look_ms``). ``look_llm`` (a ``ToolChat``, ideally with ``cache`` and ``upload``): the
    looks keep a short-term memory (``agents.memory``) — every picture it looked at and every line heard, in order,
    pictures kept ``look_memory_ms`` and dropped ``look_step_ms`` at a time — so a look reads the last one from the
    prompt cache; without it each look is alone (one picture, the last lines heard) on the caller's LLM.

    ``turns``: "events" — the caller speaks when something happens (the agent's line ends, a nudge, the listener's
    cut-in, a problem on the screen, the plan's next request), each line written by its LLM; "tick" — every
    ``tick_ms`` (while not speaking itself) one call of ``look_llm``, in the looks' memory, judges the requests and
    decides whether to say something now (``say``, or ``[silent]``): an answer, a correction, a cut-in while the agent
    talks. The plan's events (the next request, a change of mind, goodbye) still come at their times, as a tick
    with the plan's note. The listener, if any, only backchannels."""

    eyes = CheckEyes

    def __init__(self, *args, wait_ms: int = 30_000, lag_ms: int = 10_000, bye_ms: int | None = None, quiet_ms: int | None = None,
                 eyes: str = "check", look_ms: int = 3000, look_llm=None, look_memory_ms: int = 20_000, look_step_ms: int = 5000,
                 turns: str = "events", tick_ms: int = 1000, end_on_ended_ms: int | None = None,
                 tick_system: str = TICK_SYSTEM, tick_ask: str = TICK_ASK, **kw):
        super().__init__(*args, **kw)
        self.end_on_ended_ms = end_on_ended_ms
        assert eyes in ("check", "screen"), eyes
        self.wait_ms, self.lag_ms, self.bye_ms, self.quiet_ms, self.look_ms = wait_ms, lag_ms, bye_ms, quiet_ms, look_ms
        self.look_llm, self.look_memory_ms, self.look_step_ms = look_llm, look_memory_ms, look_step_ms
        assert turns in ("events", "tick"), turns
        if turns == "tick" and (eyes != "screen" or look_llm is None):
            raise ValueError("CUACaller(turns='tick') needs eyes='screen' and a look_llm")
        self.turns, self.tick_ms = turns, tick_ms
        self.tick_system, self.tick_ask = tick_system, tick_ask
        self.replies = turns == "events"  # (tick: the caller's lines come from its ticks, not from replying to each line)
        if eyes == "screen":
            self.eyes = ScreenEyes
        self.reads = self.reads + (CALL["agent"], RESULT["agent"])  # (only to see when the agent is at work on the screen)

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
        c = st["co"]
        c["agent_t0"] = sorted(s.t0 for s in st["agent"].values())  # (for _see: when the agent spoke)
        work = c.setdefault("working", set())
        for f in inbox:
            if f.stream == CALL["agent"]:
                work.add(f.data.id)
            elif f.stream == RESULT["agent"]:
                work.discard(f.data.id)
                c["acted_t"] = max(c.get("acted_t") or 0, f.t)
        inbox = [f for f in inbox if f.stream not in (CALL["agent"], RESULT["agent"])]
        for f in inbox:  # (the machine's own state comes with its pictures, whatever eyes the caller judges with)
            view = getattr(f.data, "view", None) if f.stream == self.screen else None
            if view and view.get("ended") and c.get("ended_t") is None:
                c["ended_t"] = f.t
        look = None
        if self.eyes is ScreenEyes:
            for f in inbox:
                if f.stream == self.screen and getattr(f.data, "png", None) is not None:
                    c["png"] = f.data.png
            if self.turns == "events":
                look = await self._look(st, t)
        frames, wake = await super().step(st, t, inbox)
        if look is not None and look > t:
            wake = look if wake is None else min(wake, look)
        if self.turns == "tick" and not frames and not st["done"] and st.get("hung_up") is None:
            more, w = await self._tick(st, t)
            frames += more
            wake = w if wake is None else (wake if w is None else min(wake, w))
        end = self._hang_up_at(st, t)
        if end is not None and st.get("hung_up") is None:
            if t >= end:
                st["hung_up"] = t
            else:
                wake = end if wake is None else min(wake, end)
        return frames, wake

    def _hang_up_at(self, st, t) -> int | None:
        """When the caller will hang up, as things stand (None: not now)."""
        c = st["co"]
        said = [x for x in (*st["mine"].values(), *st["agent"].values()) if getattr(x, "kind", None) is None]  # (its own sounds aside)
        last = max((x.end for x in said), default=0)
        if self.end_on_ended_ms is not None and c.get("ended_t") is not None:
            return c["ended_t"] + self.end_on_ended_ms
        if self.bye_ms is not None and st["done"] and not st["pending"]:
            return last + self.bye_ms  # (after its goodbye, and after an answer of the agent's still playing)
        if self.quiet_ms is not None and all(s["asked"] for s in c["steps"]) and not self._waiting(c, t) and not c.get("working"):
            return max(last, c.get("acted_t") or 0) + self.quiet_ms
        return None

    async def _look(self, st, t) -> int | None:
        """``ScreenEyes``: the caller looks at the screen now if it has changed or someone has spoken since the last
        look and ``look_ms`` has passed (else: when it will look next)."""
        c = st["co"]
        words = lambda x: (x.text or (x.data if isinstance(x.data, str) else "") or "").strip()  # noqa: E731
        lines = sorted((x for x in (*st["mine"].values(), *st["agent"].values()) if x.kind is None and words(x) and x.end <= t),
                       key=lambda x: x.t0)
        seen = (c.get("png"), len(lines))
        if c.get("png") is None or seen == c.get("looked"):
            return None
        if t < c.get("look_t", -10**9) + self.look_ms:
            return c["look_t"] + self.look_ms
        c["look_t"], c["looked"] = t, seen
        asked = [(k, s) for k, s in enumerate(c["steps"]) if s["asked"]]
        mine = {x.id for x in st["mine"].values()}
        said = lambda x: ("You: " if x.id in mine else "Assistant: ") + words(x)  # noqa: E731
        wants = "\n".join(f"{n}. {s['want']}" for n, (_, s) in enumerate(asked, 1))
        try:
            if self.look_llm is not None:
                raw = await self._look_with_memory(c, t, [said(x) for x in lines if x.id not in c.setdefault("heard_ids", set())],
                                                   LOOK_ASK.format(asked=wants))
                c["heard_ids"] |= {x.id for x in lines}
            else:
                heard = "\n".join(said(x) for x in lines[-8:]) or "(nothing yet)"
                import base64
                msg = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(c["png"]).decode()}},
                                                    {"type": "text", "text": LOOK.format(asked=wants, heard=heard)}]}]
                llm = getattr(self.source.llm, "inner", self.source.llm)  # (not one of the call's lines: kept off its record)
                raw = await llm.chat(msg)
            got = {int(r["n"]): r for r in json.loads(raw[raw.index("["): raw.rindex("]") + 1])}
        except Exception:  # noqa: BLE001 — (no answer, or not JSON: the last look stands)
            return None
        self._judge(c, t, asked, got)
        return None

    async def _tick(self, st, t):
        """``turns="tick"``: every ``tick_ms`` the caller looks and decides whether to speak (not while it is speaking
        or has a line on the way, nor before its first line)."""
        c = st["co"]
        due = c.get("tick_t", -10**9) + self.tick_ms
        if t < due:
            return [], due
        mine = self._mine(st)
        if mine is not None and mine.end > t:
            return [], mine.end
        if st["planned"] is not None or st["pending"] or st["n"] == 0 or c.get("png") is None:
            return [], t + self.tick_ms
        agent = self._latest(st["agent"], t)
        talking = agent is not None and agent.active(t)
        turn = await self._decide(st, t)
        if turn is not None and not turn.text:
            return [], t + self.tick_ms
        frames, wake = await self._speak(st, t, t, turn, barge_in=talking, intent="tick")
        return frames, (t + self.tick_ms if wake is None else min(wake, t + self.tick_ms))

    async def _speak(self, st, t0, t, turn=None, barge_in=False, resumed=False, intent=None):
        if self.turns == "tick" and turn is None and st["n"] > 0:  # a line the plan or the eyes call for: a tick, at once
            c, note = st["co"], st["co"].get("extra", "")
            if c.get("noticing"):
                note += "\n\n" + co.NOTICE.format(problems="; and ".join(c["noticing"]), why="That is not what you want.")
            turn = await self._decide(st, t, note)
            if turn is not None and not turn.text:
                self._chose_quiet(st, t)
                return [], t + self.tick_ms
        return await super()._speak(st, t0, t, turn, barge_in=barge_in, resumed=resumed, intent=intent)

    async def _decide(self, st, t, note: str = ""):
        """One tick: the judgement of each request (as a look) and what to say now — a ``UserTurn`` (empty text:
        nothing; None: the caller has nothing more to say and ends)."""
        c = st["co"]
        c["tick_t"], t0 = t, time.monotonic()
        words = lambda x: (x.text or (x.data if isinstance(x.data, str) else "") or "").strip()  # noqa: E731
        mine = {x.id for x in st["mine"].values()}
        lines = sorted((x for x in (*st["mine"].values(), *st["agent"].values()) if x.kind is None and words(x) and x.end <= t),
                       key=lambda x: x.t0)
        new = [("You: " if x.id in mine else "Assistant: ") + words(x) for x in lines if x.id not in c.setdefault("heard_ids", set())]
        c["heard_ids"] |= {x.id for x in lines}
        agent = self._latest(st["agent"], t)
        if agent is not None and agent.active(t):
            state = f'The assistant is talking right now; so far you have heard: "{agent.heard_text(t)}"'
        else:
            state = "Nobody is talking right now."
        if c.get("working"):
            state += " The assistant is still at work on the screen."
        first = min((x for x in st["mine"].values() if x.kind is None and words(x)), key=lambda x: x.t0, default=None)
        if first is not None and first.end <= t:  # (a time they asked for runs from their request, not from the call's start:
            # Tyrian r14, 2026-12-21, "that's 45 seconds, bye" 45 s into the call, 39 s after the request)
            state += f" You finished your first request {(t - first.end) / 1000:.0f} s ago."
        last_mine = max((x for x in st["mine"].values() if x.kind is None and words(x) and x.end <= t), key=lambda x: x.end, default=None)
        if last_mine is not None and last_mine is not first:  # (how long since its own last line: a caller told to speak
            # seldom can keep to it; Tyrian 2026-12-22, the caller's pace set by its prompt alone)
            state += f" Your last line ended {(t - last_mine.end) / 1000:.0f} s ago."
        held = self._not_finished(st, t)
        if held:
            state += " You are not finished with this call yet: do not say goodbye."
        asked = [(k, s) for k, s in enumerate(c["steps"]) if s["asked"]]
        wants = "\n".join(f"{n}. {s['want']}" for n, (_, s) in enumerate(asked, 1))
        persona = self.source.messages(st["task"], [])[0]["content"]
        for x in c["steps"]:  # (a changed mind: what they want is the new value from then on, as CUASource.messages)
            ch = x.get("change")
            if ch and ch.get("told_t") is not None:
                persona = persona.replace(ch["want_old"], ch["want_new"])
                state += f" You have changed your mind: you now want {ch['new']!r}, not {ch['old']!r}."
        if any(not x["asked"] for x in c["steps"]) and not note.strip():
            state += " Ask for nothing new now: you ask for your next request only when a note tells you to."
        system = self.tick_system.format(persona=persona)
        ask = self.tick_ask.format(now=t / 1000, state=state, asked=wants, note=("\n" + note.strip()) if note.strip() else "")
        try:
            raw = await self._look_with_memory(c, t, new, ask, system)
            out = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
            got = {int(r["n"]): r for r in out.get("steps") or []}
            say = str(out.get("say") or "")
        except Exception:  # noqa: BLE001 — (no answer, or not JSON: the last look stands, nothing said)
            return UserTurn("")
        c.setdefault("ticks", []).append({"t": t, "say": say, "note": bool(note.strip()), "ms": round((time.monotonic() - t0) * 1000)})
        asking = c.get("note")
        self._judge(c, t, asked, got)
        if asking is not None and c.get("note") is None:  # (the plan's ask this tick carries: the eyes' view of the earlier
            c["note"] = asking  # steps must not drop it before the line is said, or the line is not taken as the request)
        if SILENT in say or not _spoken(say.replace(STOP, "")) and STOP not in say:
            return UserTurn("")
        problems = self.eyes.problems(c["steps"], c["view"])
        if problems and not c.get("noticing") and not note.strip():  # a correction of its own (one the eyes called for
            # is recorded by _notice; a line the plan called for — a request, a changed mind — is not one)
            agent = self._latest(st["agent"], t)
            c["corrections"].append({"t": t, "problems": list(problems), "late": self.eyes.late(c["view"], problems),
                                     "barge_in": agent is not None and agent.active(t), "said": say.replace(STOP, "").strip(), "by": "tick"})
        if c.get("notice_at") is not None:  # (it says what it sees itself: no second line about the same problem)
            c["raised"], c["notice_at"] = tuple(problems), None
        text = _spoken(say, keep_pauses=True)
        if STOP in say:
            pending = any(r["status"] != "done" for s, r in zip(c["steps"], c["view"]["steps"]) if s["asked"])
            # what the screen cannot show (CUAEnv.unseen) is the assistant's word: no goodbye without having heard
            # from it in the last few seconds (Tyrian r15, 2026-12-21: "that's 45 seconds, bye" 39 s in, unasked)
            heard_late = [x for x in st["agent"].values() if x.kind is None and words(x) and t - UNSEEN_WORD_MS <= x.t0 <= t]
            pending = pending or (any(s.get("unseen") for s in c["steps"] if s["asked"]) and not heard_late)
            if held or c.get("working") or pending:  # (a goodbye with the plan not played out, the agent still at work,
                # or what it asked for not done as it sees it: not said)
                c["ticks"][-1]["held_bye"] = True
                return UserTurn("")
            text = text.replace(STOP, "").strip()
            return UserTurn(text, final=True, pause=_pause(say)) if _spoken(text) else None
        return UserTurn(text, pause=_pause(say))

    def _not_finished(self, st, t) -> bool:
        """The plan still has something for the caller (a request not asked, a change of mind to come, a code awaited),
        or the agent has not said a word since the caller's latest request."""
        c = st["co"]
        last_ask = max((a["t"] for a in c["asks"]), default=None)
        heard = [x.t0 for x in st["agent"].values() if x.kind is None and x.t0 <= t]
        unanswered = last_ask is not None and not any(x > last_ask for x in heard)
        return any(not s["asked"] for s in c["steps"]) or self._change_due(st) is not None or self._waiting(c, t) or unanswered

    def _judge(self, c, t, asked, got) -> None:
        """A look's judgement of each asked request, as the view the eyes read (``ScreenEyes``)."""
        rows = [dict(r) for r in (c["view"] or {"steps": [{"status": "not_yet", "note": ""} for _ in c["steps"]]})["steps"]]
        for n, (k, s) in enumerate(asked, 1):
            r = got.get(n) or {}
            status = r.get("status") if r.get("status") in ("done", "wrong", "not_yet") else "not_yet"
            told = (s.get("change") or {}).get("told_t")
            if status == "wrong" and told is not None and t - told < self.lag_ms:
                status = "not_yet"  # (just told of a changed mind: the old way on the screen is not yet a mistake)
            rows[k] = {"status": status, "note": str(r.get("note") or "")[:200]}
        c.setdefault("looks", []).append({"t": t, "steps": rows})
        self._see(c, t, {"steps": rows, "ended": False, "looked": True})

    async def _look_with_memory(self, c, t, new_lines: list[str], ask: str, system: str = LOOK_SYSTEM) -> str:
        """One look in the looks' conversation: the lines heard since the last look and the screen now join its history
        (for good), ``ask`` last; its answer joins the history too."""
        if "eye" not in c:
            c["eye"] = {"pics": Pictures(self.look_llm), "hist": [{"role": "system", "content": system}]}
        c["eye"]["hist"][0] = {"role": "system", "content": system}  # (it changes only with a changed mind)
        eye = c["eye"]
        msg = await eye["pics"].message([(t, c["png"])])
        if new_lines:
            msg["content"] = [{"type": "text", "text": "\n".join(new_lines)}] + msg["content"]
        eye["hist"].append(msg)
        msgs, eye["hist"] = eye["pics"].render(eye["hist"], cutoff(t, self.look_memory_ms, self.look_step_ms))
        r = await self.look_llm.complete(msgs + [{"role": "user", "content": ask}], [])
        if r.get("usage"):
            c.setdefault("look_usage", []).append(r["usage"])
        eye["hist"].append({"role": "assistant", "content": r["content"] or "[]"})
        return r["content"] or ""

    def _see(self, c, t, view):
        if self.eyes is ScreenEyes:  # (only its own looks: the checker's view, if the backend makes one, is not seen)
            if not view.get("looked"):
                return
        else:
            view = self._lagging(c, t, view)
        super()._see(c, t, view)
        if c["all_done_t"] is not None and any(s.get("change") and s["change"].get("told_t") is None and s["asked"] for s in c["steps"]):
            c["extra"], c["next_at"] = "", t  # (a change of mind still to come: said now, not a goodbye)
        if c["all_done_t"] is not None and self._waiting(c, t):
            c["extra"] = "\n\n" + STILL_WAITING

    def _lagging(self, c, t, view):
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
        return {**view, "steps": rows, "lagging": lagging}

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
        self.calls += 1
        last, system = msgs[-1]["content"], msgs[0]["content"]
        if isinstance(last, list):  # (a look at the screen, ScreenEyes: it cannot see, so it goes by what it heard —
            text = last[-1]["text"]   # all done once the assistant's last line reports it)
            n = len(re.findall(r"^\d+\. ", text.split("What was said lately:")[0], re.M))
            heard = [x for x in text.split("What was said lately:")[1].split("\n\n")[0].splitlines() if x.strip()]
            report = heard and heard[-1].startswith("Assistant:") and re.search(r"\b(done|finished|saved|sent|set|added)\b", heard[-1], re.I)
            status = "done" if report else "not_yet"
            return json.dumps([{"n": k, "status": status, "note": ""} for k in range(1, n + 1)])
        return self._say(last, system)

    def _say(self, last: str, system: str) -> str:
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

    async def complete(self, msgs, tools, **kw) -> dict:
        """A look or a tick (``CUACaller(look_llm=...)``): all done once the assistant's last line reports it; a tick
        says what ``chat`` would to the note it carries (the next request in the task's words), else nothing."""
        self.calls += 1
        ask = msgs[-1]["content"]
        heard = [ln for m in msgs[1:-1] if m["role"] == "user" for p in m["content"] if p.get("type") == "text"
                 for ln in p["text"].splitlines() if ln.startswith(("Assistant:", "You:"))]
        n = len(re.findall(r"^\d+\. ", ask.split("You have asked for:")[1].split("\n\n")[0], re.M))
        report = heard and heard[-1].startswith("Assistant:") and re.search(r"\b(done|finished|saved|sent|set|added)\b", heard[-1], re.I)
        steps = [{"n": k, "status": "done" if report else "not_yet", "note": ""} for k in range(1, n + 1)]
        if "decide whether to speak" not in ask:
            return {"content": json.dumps(steps), "tool_calls": []}
        m = re.search(r"Now ask the assistant for the next thing you want: (.+?)\. Say it", ask)
        if m:
            from .spoken import request
            say = request(m.group(1))
        else:
            say = self._say(ask, msgs[0]["content"] if isinstance(msgs[0]["content"], str) else "")
        return {"content": json.dumps({"steps": steps, "say": say}), "tool_calls": []}
