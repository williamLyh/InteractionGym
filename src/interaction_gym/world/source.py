"""What the user says to the robot: ``RobotLines``, a source for ``UserSim`` that takes what the user perceives.

Every object it names is named through ``refer`` on the latest view, so it is visible in the agent's picture and
singled out (or ambiguous on purpose: ``scenario["ambiguous"]``, then the agent is expected to ask). The goal is the
user's current one (``notes["goal"]``: a change of mind replaces it).

- first turn: the request ("put <object> in <place>"; "with your left hand", when the goal names a hand);
- the agent asked something: the answer — the unambiguous reference ("the red mug on the left"); "yes, that one"
  when the robot is pointing at the right object;
- the robot is moving: nothing (the user watches);
- the goal holds in the view: nothing (``behaviours.ConfirmDone`` ends the conversation, silently, once the user has had a look);
- otherwise a reminder, at most ``max_reminders`` times, then the user gives up.

With ``llm`` (a backend/chat), the LLM words each turn from the same facts: the reference it must use is given to
it, so the wording varies but what is referred to does not.
"""

from __future__ import annotations

import re

from ..user import UserTurn, Utterance
from . import refer as R
from .refer import name
from .behaviours import goal as _goal_of, goal_holds, latest_view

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
