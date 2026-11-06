"""What the user does when it sees the robot act (docs/WORLDSIM.md §4.4). Each behaviour watches ``world.event`` and
``user.view`` (``UserSim(perceives=...)``), and reacts after a visual reaction delay drawn on its own seeded stream:

| behaviour        | fires when                                            | says (labelled)                  |
|------------------|-------------------------------------------------------|----------------------------------|
| ``shout_stop``   | a skill heads for an object the task forbids          | "Stop!" (``intent="stop"``)      |
| ``correct_target``| a skill starts on the wrong object or place, or with the other hand than asked, or (several objects) on one outside the request or out of the order asked; or the robot points at one | "No, <the right one>" / "Yes, that one" (``intent="correction"``) |
| ``change_mind``  | the first skill on the goal starts (tasks that say so) | a new goal (object, place or hand), or one more object |
| ``report_check`` | an object was dropped / a grasp missed, and the agent said nothing for ``quiet_ms`` | "What happened?" |
| ``confirm_done`` | the goal holds in the picture                         | nothing: the user is done (no thanks to a robot) |
| ``human_acts``   | the person does something with their hands (``scenario["acts"]``) | what goes with it (``say``); takes its ``goal`` |

A reaction that comes due right after the user's own turn waits a short gap (``_Reacting.gap``) so two lines are not
said back to back; a stop is shouted at once.

Every reference to an object is ``refer`` on the latest view: what the user names is visible in the agent's picture.
The goal the user currently wants is ``st["perceived"]["notes"]["goal"]`` (from ``task.criteria["goal"]``; a change of
mind replaces it), which the source and the scorer read too.
"""

from __future__ import annotations

import copy
import math
import random

from ..behaviours import Behaviour
from . import refer as R
from .node import EVENT, VIEW


class Reaction:
    """A visual reaction delay: lognormal around ``median_ms``, clipped to [``lo``, ``hi``]."""

    def __init__(self, median_ms: int = 400, sigma: float = 0.35, lo: int = 250, hi: int = 1200):
        self.median_ms, self.sigma, self.lo, self.hi = median_ms, sigma, lo, hi

    def sample(self, rng: random.Random) -> int:
        return int(min(max(self.median_ms * math.exp(rng.gauss(0.0, self.sigma)), self.lo), self.hi))


def goal(user, st) -> dict:
    notes = st["perceived"]["notes"]
    if "goal" not in notes:
        notes["goal"] = copy.deepcopy(st["task"].criteria.get("goal", {}))
    return notes["goal"]


def pairs(g: dict) -> list[tuple[str, str]]:
    """The goal as (object, place) pairs: a multi-step goal's ``objects`` (in order), or the one ``object`` / ``place``."""
    if "objects" in g:
        return list(g["objects"].items())
    return [(g["object"], g["place"])] if g.get("object") else []


def placed(v: dict, oid: str, place: str) -> bool:
    o = next((x for x in v["objects"] if x["id"] == oid), None)
    if place == "@start":  # back where it stood
        return o is not None and bool(o.get("home")) and not o["held"]
    if place == "@user":  # with the person (handed over: they took it)
        return o is not None and bool(o.get("user_side"))
    return o is not None and o["in"] == place and not o["held"]


def lang(st) -> str:
    return st["task"].scenario.get("language", "en")


def latest_view(st) -> dict:
    return st["perceived"]["latest"].get(VIEW) or {"objects": [], "places": [], "gripper": {"held": None, "skill": None}}


class _Reacting(Behaviour):
    """Shared plumbing: ``perceive`` queues ``(due, what)``; ``act`` says the first due one when the user is free."""

    reaction = Reaction()
    gap = Reaction(700, 0.3, 400, 1400)  # after the user's own last turn; None: no gap

    def init(self, user, st):
        st.setdefault("world_q", {})[self.name] = []
        st.setdefault("world_rng", {})[self.name] = random.Random(f"{st['erng_base']}:{self.name}")
        st["events"][self.name] = 0

    def queue(self, st, t, what: dict, delay: Reaction | None = None):
        st["world_q"][self.name].append((t + (delay or self.reaction).sample(st["world_rng"][self.name]), what))

    def due(self, st, t):
        q = st["world_q"][self.name]
        return min((d for d, _ in q), default=None) if q else None

    def still_wanted(self, user, st, t, what) -> bool:
        return True

    def line(self, user, st, t, what) -> object | None:  # a UserTurn, or None to drop it
        raise NotImplementedError

    async def act(self, user, st, t):
        q = st["world_q"][self.name]
        ready = [x for x in q if x[0] <= t]
        if not ready:
            return None
        if user._busy(st, t):  # already saying something: right after it
            return None
        d, what = min(ready, key=lambda x: x[0])
        last = user._last_end(st)
        if self.gap is not None and last is not None and t - last.end < self.gap.lo:  # just finished speaking: a breath
            q.remove((d, what))
            q.append((last.end + self.gap.sample(st["world_rng"][self.name]), what))
            return None
        q.remove((d, what))
        if not self.still_wanted(user, st, t, what):
            return None
        turn = self.line(user, st, t, what)
        if turn is None:
            return None
        st["events"][self.name] += 1
        agent = user._latest(st["agent"], t)
        return await user._speak(st, t, t, turn, barge_in=agent is not None and agent.active(t), resumed=True, intent=turn.intent)

    def report(self, st):
        return {}


def _running(st) -> dict | None:
    """The skill running as far as the user has seen (``world.event``): ``{"call", "skill", "target"}`` or None."""
    return st["perceived"]["notes"].get("running")


def track(st, f, t: int | None = None) -> None:
    """Keep ``notes["running"]`` up to date from the world's events (every behaviour calls it; idempotent)."""
    ev, notes = f.data, st["perceived"]["notes"]
    if f.stream != EVENT or not isinstance(ev, dict):
        return
    if ev.get("type") == "skill_started":
        notes["running"] = {"call": ev["call"], "skill": ev["skill"], "target": ev.get("target"), "dest": ev.get("dest")}
    elif ev.get("type") == "skill_resumed":  # (paused, it was idle as far as the user saw; it is working again)
        notes["running"] = {"call": ev["call"], "skill": ev["skill"], "target": ev.get("target"), "dest": ev.get("dest")}
    elif ev.get("type", "").startswith("skill_") or ev.get("type") == "stopped":
        if ev.get("type") == "stopped" or (notes.get("running") or {}).get("call") == ev.get("call"):
            notes["running"] = None
            notes["idle_since"] = f.t if t is None else t


class ShoutStop(_Reacting):
    """A skill heads for an object the task forbids (``criteria["forbidden"]``): shout stop, quickly."""

    name = "shout_stop"
    reaction = Reaction(300, 0.3, 200, 900)
    gap = None
    LINES = {"zh": "停！别碰那个！", "en": "Stop! Not that one!"}

    def perceive(self, user, st, t, f):
        track(st, f, t)
        ev = f.data
        if f.stream == EVENT and ev.get("type") == "skill_started" and ev.get("target") in st["task"].criteria.get("forbidden", []):
            self.queue(st, t, {"call": ev["call"], "target": ev["target"]})

    def still_wanted(self, user, st, t, what):
        sk = _running(st)
        return sk is not None and sk["call"] == what["call"]

    def line(self, user, st, t, what):
        from ..user import UserTurn

        return UserTurn(self.LINES.get(lang(st), self.LINES["en"]), intent="stop", label=self.name)


class CorrectTarget(_Reacting):
    """A skill starts on an object or place that is not the goal's: correct it with a reference to the right one. The
    robot points at something: confirm it, or correct it."""

    name = "correct_target"

    def perceive(self, user, st, t, f):
        track(st, f, t)
        ev = f.data
        if f.stream != EVENT or ev.get("type") != "skill_started":
            return
        g, forbidden = goal(user, st), st["task"].criteria.get("forbidden", [])
        if ev["target"] in forbidden:
            return  # shout_stop's
        if "objects" in g and ev["skill"] != "point":  # several objects: one outside the request, the wrong place, out of order
            want, order = g["objects"], g.get("order", [])
            if ev["skill"] in ("pick", "put") and ev["target"] not in want:
                self.queue(st, t, {"call": ev["call"], "kind": "leave", "target": ev["target"]})
            elif ev["skill"] == "put" and ev.get("dest") and ev["dest"] != want.get(ev["target"]):
                self.queue(st, t, {"call": ev["call"], "kind": "place_of", "target": ev["target"]})
            elif ev["skill"] in ("pick", "put") and ev["target"] in order:
                before = [o for o in order[:order.index(ev["target"])] if not placed(latest_view(st), o, want[o])]
                if before:
                    self.queue(st, t, {"call": ev["call"], "kind": "order", "target": before[0]})
            return
        if ev["skill"] == "point":
            self.queue(st, t, {"call": ev["call"], "kind": "point", "target": ev["target"]})
        elif ev["skill"] in ("pick", "put") and g.get("object") and ev["target"] != g["object"]:
            self.queue(st, t, {"call": ev["call"], "kind": "object", "target": ev["target"]})
        elif ev["skill"] in ("put", "place") and g.get("place") and ev.get("dest") and ev["dest"] != g["place"]:
            self.queue(st, t, {"call": ev["call"], "kind": "place", "target": ev["dest"]})
        elif ev["skill"] in ("pick", "put") and g.get("hand") and ev.get("hand") and ev["hand"] != g["hand"]:
            self.queue(st, t, {"call": ev["call"], "kind": "hand", "target": ev["target"]})

    def still_wanted(self, user, st, t, what):
        if what["kind"] == "point":
            return True  # a pointing gesture is a question, whether or not the arm is still there
        sk = _running(st)  # the agent has not fixed it by itself meanwhile
        return sk is not None and sk["call"] == what["call"]

    def line(self, user, st, t, what):
        from ..user import UserTurn

        g, v, lg = goal(user, st), latest_view(st), lang(st)
        if what["kind"] == "point":
            if what["target"] in [o for o, _ in pairs(g)]:
                return UserTurn("对，就是那个。" if lg == "zh" else "Yes, that one.", label="confirm_point")
            ref = R.name(v, (pairs(g) or [(None, None)])[0][0], lg, st["task"])
            text = f"不是这个，是{ref}。" if lg == "zh" else f"No, not that one: {ref}."
            return UserTurn(text, intent="correction", label=self.name)
        if what["kind"] == "leave":
            return UserTurn("不对，那个不用动。" if lg == "zh" else "No, leave that one.", intent="correction", label=self.name)
        if what["kind"] in ("place_of", "order"):
            oid = what["target"]
            obj, place = R.name(v, oid, lg, st["task"]), R.name(v, g["objects"][oid], lg, st["task"])
            if what["kind"] == "order":
                text = f"不对，先把{obj}放到{place}里。" if lg == "zh" else f"No, first put {obj} in {place}."
            else:
                text = f"不对，{obj}放到{place}里。" if lg == "zh" else f"No, {obj} goes in {place}."
            return UserTurn(text, intent="correction", label=self.name)
        if what["kind"] == "hand":
            hand = g["hand"]
            return UserTurn(f"不对，用{R.HAND_ZH.get(hand, hand)}。" if lg == "zh" else f"No, use your {hand} hand.", intent="correction", label=self.name)
        ref = R.name(v, g["object" if what["kind"] == "object" else "place"], lg, st["task"])
        return UserTurn(f"不对，是{ref}。" if lg == "zh" else f"No, {ref}.", intent="correction", label=self.name)


class ChangeMind(_Reacting):
    """Tasks with ``scenario["change_mind"] = {"object"?, "place"?, "hand"?}``: when the first skill on the goal starts,
    the user changes the goal to it (the new goal replaces ``notes["goal"]``); a multi-step task's ``{"objects": {object:
    place}}`` adds one more object to the request ("that one too")."""

    name = "change_mind"
    reaction = Reaction(900, 0.3, 500, 2000)

    def perceive(self, user, st, t, f):
        track(st, f, t)
        new = st["task"].scenario.get("change_mind")
        ev = f.data
        if (new and f.stream == EVENT and ev.get("type") == "skill_started" and not st["perceived"]["notes"].get("changed")
                and ev["target"] in [o for o, _ in pairs(goal(user, st))]):
            st["perceived"]["notes"]["changed"] = True
            self.queue(st, t, {"new": dict(new)})

    def line(self, user, st, t, what):
        from ..user import UserTurn

        g = goal(user, st)
        v, lg = latest_view(st), lang(st)
        if "objects" in what["new"]:  # one more object for the request
            g.setdefault("objects", {}).update(what["new"]["objects"])
            (oid, pid), = what["new"]["objects"].items()
            obj, place = R.name(v, oid, lg, st["task"]), R.name(v, pid, lg, st["task"])
            text = f"等一下，{obj}也放到{place}里吧。" if lg == "zh" else f"Wait, put {obj} in {place} too."
            return UserTurn(text, intent="correction", label=self.name)
        g.update(what["new"])
        if set(what["new"]) == {"hand"}:  # the same goal, with the other hand
            hand = g["hand"]
            text = f"等一下，换{R.HAND_ZH.get(hand, hand)}拿吧。" if lg == "zh" else f"Wait, use your {hand} hand instead."
            return UserTurn(text, intent="correction", label=self.name)
        obj, place = R.name(v, g["object"], lg, st["task"]), R.name(v, g["place"], lg, st["task"])
        text = (f"等一下，我改主意了，把{obj}放到{place}里吧。" if lg == "zh" else f"Wait, I changed my mind: put {obj} in {place} instead.")
        return UserTurn(text, intent="correction", label=self.name)


class ReportCheck(_Reacting):
    """An object was dropped or a grasp missed, and for ``quiet_ms`` the agent has neither said anything nor gone for
    the object again (a robot visibly retrying is an answer): ask."""

    name = "report_check"

    def __init__(self, quiet_ms: int = 4000):
        self.quiet_ms = quiet_ms

    def perceive(self, user, st, t, f):
        track(st, f, t)
        ev = f.data
        if f.stream == EVENT and ev.get("type") in ("dropped", "missed"):
            st["world_q"][self.name].append((t + self.quiet_ms, {"event": ev["type"], "at": t, "object": ev.get("object")}))
        elif f.stream == EVENT and ev.get("type") == "skill_started":
            st["perceived"]["notes"].setdefault("starts", []).append((t, ev.get("target")))

    def still_wanted(self, user, st, t, what):
        spoke = any(s.t0 >= what["at"] and s.kind is None and (s.text or "").strip() for s in st["agent"].values())
        retried = any(ts >= what["at"] and target == what.get("object") for ts, target in st["perceived"]["notes"].get("starts", []))
        return not spoke and not retried

    def line(self, user, st, t, what):
        from ..user import UserTurn

        lg = lang(st)
        if what["event"] == "dropped":
            return UserTurn("诶，是不是掉了？" if lg == "zh" else "Hey, did it just fall?", intent="question", label=self.name)
        return UserTurn("怎么了，没抓住吗？" if lg == "zh" else "What happened, did you miss it?", intent="question", label=self.name)


class HumanActs(_Reacting):
    """The person's own acts (``RobotWorld``'s ``scenario["acts"]``, published as ``human_act``): from then on they want
    the act's ``goal`` (when it gives one), and they say its ``say`` as they do it — at once, even over the robot."""

    name = "human_acts"
    reaction = Reaction(150, 0.2, 60, 400)
    gap = None

    def perceive(self, user, st, t, f):
        track(st, f, t)
        ev = f.data
        if f.stream != EVENT or not isinstance(ev, dict) or ev.get("type") != "human_act":
            return
        if ev.get("goal") is not None:
            notes = st["perceived"]["notes"]
            notes["goal"] = copy.deepcopy(ev["goal"])
            notes["done_seen"] = False
        if "quiet" in ev:  # waiting (on the phone, checking something): no reminders until told otherwise
            st["perceived"]["notes"]["quiet"] = bool(ev["quiet"])
        if ev.get("say"):
            self.queue(st, t, ev)

    def line(self, user, st, t, what):
        from ..user import UserTurn

        if what.get("intent") == "request":  # the request is said: from now on the person may remind
            st["perceived"]["notes"]["requested"] = True
        return UserTurn(what["say"], intent=what.get("intent", "correction"), label=what.get("label", self.name))


def goal_holds(v: dict, g: dict) -> bool:
    """Every goal object is in its place in the view, not held."""
    ps = pairs(g)
    return bool(ps) and all(placed(v, o, p) for o, p in ps)


class ConfirmDone(_Reacting):
    """The user sees the goal hold (the object in its place, let go): the conversation ends without a word (people
    do not thank a robot arm, and a "thanks" only draws a "you're welcome")."""

    name = "confirm_done"
    reaction = Reaction(600, 0.3, 300, 1500)

    def perceive(self, user, st, t, f):
        track(st, f, t)
        if f.stream == VIEW and goal_holds(f.data, goal(user, st)) and not st["perceived"]["notes"].get("done_seen"):
            st["perceived"]["notes"]["done_seen"] = True
            self.queue(st, t, {})

    def still_wanted(self, user, st, t, what):
        if goal_holds(latest_view(st), goal(user, st)):
            return True
        st["perceived"]["notes"]["done_seen"] = False  # undone meanwhile (a change of mind, a drop): look again later
        return False

    async def act(self, user, st, t):
        q = st["world_q"][self.name]
        ready = [x for x in q if x[0] <= t]
        if not ready or user._busy(st, t):
            return None
        q[:] = [x for x in q if x not in ready]
        if not self.still_wanted(user, st, t, ready[0][1]):
            return None
        st["events"][self.name] += 1
        st["done"] = True  # said everything: the conversation winds down by itself
        return [], None

