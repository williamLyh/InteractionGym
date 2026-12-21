"""What the user says to the robot: ``RobotLines``, a source for ``UserSim`` that takes what the user perceives.

Every object it names is named through ``refer`` on the latest view, so it is visible in the agent's picture and
singled out (or ambiguous on purpose: ``scenario["ambiguous"]``, then the agent is expected to ask). The goal is the
user's current one (``notes["goal"]``: a change of mind replaces it).

- first turn: the request ("put <object> in <place>"; "with your left hand", when the goal names a hand; a multi-step
  task's as ``scenario["request"]`` says: a rule by colour or category, everything, or steps in order — ``request_text``);
- the agent asked something: the answer — the unambiguous reference ("the red mug on the left"); "yes, that one"
  when the robot is pointing at the right object;
- the robot is moving: nothing (the user watches);
- the goal holds in the view: nothing (``behaviours.ConfirmDone`` ends the conversation, silently, once the user has had a look);
- otherwise a reminder (several objects: the ones not yet in their place), at most ``max_reminders`` times, then the
  user gives up.

With ``llm`` (a backend/chat), the LLM words each turn from the same facts: the reference it must use is given to
it, so the wording varies but what is referred to does not.
"""

from __future__ import annotations

import re

from ..user import UserTurn, Utterance
from . import refer as R
from .refer import name
from .behaviours import goal as _goal_of, goal_holds, latest_view, pairs, placed

ASKS = re.compile(r"[?？]|\b(which|what|where)\b|哪|吗|呢")


class RobotLines:
    def __init__(self, llm=None, max_reminders: int = 2, idle_ms: int = 2500):
        self.llm, self.max_reminders, self.idle_ms = llm, max_reminders, idle_ms

    def profile(self) -> dict:
        return {"mode": "online" if self.llm is not None else "semi_online", "source": "robot_lines",
                "llm": getattr(self.llm, "model", None)}

    async def next(self, i: int, task, convo: list[Utterance], barge_in: bool = False, perceived: dict | None = None) -> UserTurn | None:
        perceived = perceived if perceived is not None else {"latest": {}, "notes": {}}
        st = {"task": task, "perceived": perceived}
        g, v, lg = _goal_of(None, st), latest_view(st), task.scenario.get("language", "en")
        notes = perceived["notes"]
        if not v["objects"]:  # nothing seen yet (the first picture arrives in this instant): look first
            return UserTurn("")
        multi = "objects" in g
        if notes.get("quiet"):  # the person asked the robot to wait (a call, a check): they say nothing until they go on
            return UserTurn("")
        if i == 0 and not notes.get("asked") and "opening" in task.scenario:  # the task words the request itself ("" : the
            # person's first words come with an act of theirs, ``behaviour/human_acts``)
            notes["asked"] = True
            return await self._say(task, convo, "request", task.scenario["opening"], {}) if task.scenario["opening"] else UserTurn("")
        if task.scenario.get("opening") == "" and not notes.get("requested"):  # the request is still to come, with an act
            return UserTurn("")
        if i == 0 and not notes.get("asked") and multi:
            notes["asked"] = True
            return await self._say(task, convo, "request", request_text(task, v, lg), {})
        if i == 0 and not notes.get("asked"):
            notes["asked"] = True
            obj = R.refer(v, g["object"], lg, ambiguous=bool(task.scenario.get("ambiguous"))) or name(v, g["object"], lg, task)
            place, hand = name(v, g["place"], lg, task), R.by_hand(g, lg)
            return await self._say(task, convo, "request", f"请{hand}把{obj}放到{place}里。" if lg == "zh" else f"Please put {obj} in {place}{hand}.",
                                   {"object": obj, "place": place, **({"hand": hand.strip()} if hand else {})})
        if goal_holds(v, g):  # the end is confirm_done's, after it has had a look
            return UserTurn("")
        agent = [u for u in convo if u.role == "agent" and u.kind is None]
        last = agent[-1].text if agent else ""
        sk = notes.get("running")
        if last and ASKS.search(last) and convo and convo[-1].role == "agent" and multi:
            return await self._say(task, convo, "answer", left_text(task, v, g, lg, reminder=False), {})
        if last and ASKS.search(last) and convo and convo[-1].role == "agent":
            if sk and sk["skill"] == "point" and sk["target"] == g["object"]:
                return await self._say(task, convo, "confirm", "对，就是那个。" if lg == "zh" else "Yes, that one.", {})
            obj = name(v, g["object"], lg, task)
            place, hand = name(v, g["place"], lg, task), R.by_hand(g, lg)
            return await self._say(task, convo, "answer", f"{hand}把{obj}放到{place}里。" if lg == "zh" and hand else
                                   f"{obj}，放到{place}里。" if lg == "zh" else f"{obj[0].upper() + obj[1:]}, into {place}{hand}.",
                                   {"object": obj, "place": place})
        if sk is not None:  # the robot is working: watch
            return UserTurn("")
        if perceived.get("t", 0) - notes.get("idle_since", -10**9) < self.idle_ms:  # it just stopped: give it a moment
            return UserTurn("")
        n = notes.get("reminders", 0)
        if n >= self.max_reminders:
            return await self._say(task, convo, "give_up", "算了，不用了。" if lg == "zh" else "Never mind, forget it.", {}, final=True)
        notes["reminders"] = n + 1
        if multi:
            return await self._say(task, convo, "remind", left_text(task, v, g, lg), {})
        obj = name(v, g["object"], lg, task)
        place, hand = name(v, g["place"], lg, task), R.by_hand(g, lg)
        return await self._say(task, convo, "remind", f"还没好呢，请{hand}把{obj}放到{place}里。" if lg == "zh" else f"It's not done yet: please put {obj} in {place}{hand}.",
                               {"object": obj, "place": place})

    async def _say(self, task, convo, act: str, text: str, refs: dict, final: bool = False) -> UserTurn:
        if self.llm is None:
            return UserTurn(text, final=final)
        lg = "Chinese" if task.scenario.get("language") == "zh" else "English"
        history = "\n".join(f"{u.role}: {u.text}" for u in convo[-8:] if u.kind is None)
        must = "; ".join(f"call the {k} exactly '{v}'" for k, v in refs.items())
        prompt = (f"You are a person in a room talking to a robot arm at a table. Write your next line, in {lg}, one short "
                  f"spoken sentence, no stage directions. What you want to say ({act}): {text}\n"
                  + (f"When you name things, {must}.\n" if must else "") + f"Conversation so far:\n{history or '(none)'}")
        try:
            said = (await self.llm.chat([{"role": "user", "content": prompt}])).strip().strip('"')
        except Exception:  # noqa: BLE001 — the fixed line stands in
            said = ""
        if not said or any(v not in said for v in refs.values()):  # the wording may vary, the references may not
            said = text
        return UserTurn(said, final=final)


PLURAL = {"glass": "glasses"}


def request_text(task, v: dict, lg: str) -> str:
    """A multi-step request as ``scenario["request"]`` puts it (every place, and each object of a ``steps`` request,
    named through ``name`` on the view)."""
    rq, zh = task.scenario["request"], lg == "zh"
    goal = task.criteria["goal"]["objects"]
    if rq["rule"] == "all":
        place = name(v, rq["place"], lg, task)
        return f"请把桌上的东西都收进{place}里。" if zh else f"Please put everything on the table in {place}."
    if rq["rule"] == "steps":
        (o1, p1), (o2, p2) = [(name(v, o, lg, task), name(v, p, lg, task)) for o, p in rq["steps"]]
        return f"请先把{o1}放到{p1}里，再把{o2}放到{p2}里。" if zh else f"Please first put {o1} in {p1}, then put {o2} in {p2}."
    parts = []
    for k, grp in enumerate(rq["groups"]):
        place = name(v, grp["place"], lg, task)
        n = sum(1 for o in task.initial_state["objects"] if o["id"] in goal and goal[o["id"]] == grp["place"])
        if rq["rule"] == "color":
            col = R.COLOR_ZH.get(grp["color"], grp["color"])
            what = (f"{col}的东西都" if k == 0 else f"{col}的") if zh else (f"the {grp['color']} things" if k == 0 else f"the {grp['color']} one" + ("s" if n > 1 else ""))
        else:
            cls = grp["cls"]
            what = (R.CLS_ZH.get(cls, cls) + ("都" if n > 1 else "")) if zh else ("the " + (PLURAL.get(cls, cls + "s") if n > 1 else cls))
        parts.append(f"{what}放到{place}里" if zh else f"{what} in {place}")
    return (f"请把{parts[0]}，{parts[1]}。" if zh else f"Please put {parts[0]} and {parts[1]}.")


def left_text(task, v: dict, g: dict, lg: str, reminder: bool = True) -> str:
    """What is still to do in a multi-step request: each goal object not yet in its place, and where it goes."""
    todo = [(name(v, o, lg, task), name(v, p, lg, task)) for o, p in pairs(g) if not placed(v, o, p)]
    if lg == "zh":
        body = "，".join(f"{o}还要放到{p}里" if reminder else f"把{o}放到{p}里" for o, p in todo)
        return (f"还没好呢，{body}。" if reminder else f"{body}。")
    body = "; ".join(f"{o} still goes in {p}" if reminder else f"{o} in {p}" for o, p in todo)
    return f"It's not done yet: {body}." if reminder else f"Put {body}."
