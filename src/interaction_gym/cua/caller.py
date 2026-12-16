"""The caller of a CUA call: asks for the task, watches the shared screen, corrects what the world shows wrong.

``CUACaller`` is the co-browsing caller (``integrations.cobrowse.CoUser``, with the staged requests of
``integrations.openapps.AppUser``) with eyes that work for any adapter: ``CheckEyes`` reads only the checker's
verdicts that ``cua.backend.CUABackend`` puts in each frame's ``view``. A problem is a variant of an asked task —
the misspoken value, or a decoy — that the state satisfies while the true task is not: "the screen shows it done with
Bob, where you want Alice". Nothing is judged by the LLM, which only words the turn.
"""

from __future__ import annotations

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
    for step, row in zip(steps, view["steps"]):
        if not step.get("asked", True):
            continue
        lines.append(f"- {step['want']}: " + ("done, as you want it" if row["want"] >= 1 else
                                                "done, but not as you want it" if any(v >= 1 for v in row["variants"].values()) else
                                                "not done yet"))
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


class CUACaller(oa.AppUser):
    """The caller on any CUA adapter's screen. Staged calls: the next task is asked ``think_ms`` after the screen shows
    the ones asked so far done (and nothing wrong); when all is done they thank and hang up."""

    eyes = CheckEyes

    def init_state(self, task, rng):
        st = super().init_state(task, rng)
        for k, s in enumerate(st["co"]["steps"]):
            s["stage_index"] = k
        return st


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
