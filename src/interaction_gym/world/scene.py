"""The physical scene: explicit state, advanced in fixed ticks. Everything the user sees, the camera shows and the
scorers judge is read from it (docs/WORLDSIM.md §3: the kernel leads, the physics state is the truth).

``TabletopScene`` is the pure-Python kinematic backend: a table, objects on it, places (a sink, a tray), and one
gripper (or two: ``hands``, a bimanual robot) moving at a fixed speed. Grasps attach the object to the gripper; seeded
failures (a missed grasp, a slip after lift) come from the task. It is deterministic, cheap and forks by copying its state — enough for the
interaction (who refers to what, when the user reacts, how fast the agent stops). A MuJoCo backend implements the
same methods (``Scene``) when contact physics matters (§7).

Coordinates: metres; x to the robot's right, y away from the robot, z up. The table top is z = 0.
"""

from __future__ import annotations

import copy
import dataclasses
import math
from dataclasses import dataclass, field

HOME = (0.0, -0.02, 0.42)  # the gripper's rest pose: above the near edge, out of the way of the view
CARRY_Z = 0.20  # height objects are carried at
TILT_S = 0.6  # seconds a hand takes to turn from pointing down to pointing sideways (a handover's receiving grasp)


@dataclass(frozen=True)
class Obj:
    """An object on the table. ``color`` is a name in ``COLORS``; ``cls`` its category ("mug", "apple", ...)."""

    id: str
    cls: str
    color: str
    pos: tuple[float, float, float]
    size: float = 0.04  # half-width
    height: float = 0.10
    fragile: bool = False
    movable: bool = True


@dataclass(frozen=True)
class Place:
    """A region objects are put in: ``pos`` its centre on the table, ``radius`` its half-width; ``slots``: how many
    objects the task puts in it (more than one: they are set side by side, ``node.RobotWorld._slot``)."""

    id: str
    cls: str
    color: str
    pos: tuple[float, float, float]
    radius: float = 0.10
    slots: int = 1


COLORS = {  # name -> RGB as rendered natively; the zh name is what the user says
    "red": (200, 40, 40), "blue": (40, 80, 200), "green": (40, 160, 70), "yellow": (230, 200, 40),
    "white": (235, 235, 235), "black": (40, 40, 40), "orange": (240, 130, 30), "purple": (130, 60, 170),
    "grey": (140, 140, 140), "brown": (130, 85, 50),
}


@dataclass(frozen=True)
class Hand:
    """One arm of the robot: its gripper's rest point and the band of x it may work in (``reach``: two arms side by
    side each keep to their own side and the middle, so they never cross). ``side``: -1 for the left hand (x < 0),
    +1 for the right, 0 for a lone arm; a sideways grasp points the hand toward the middle."""

    name: str
    home: tuple[float, float, float] = HOME
    reach: tuple[float, float] = (-math.inf, math.inf)
    side: int = 0

    def reaches(self, x: float) -> bool:
        return self.reach[0] <= x <= self.reach[1]


ARM = "arm"  # the lone hand of a one-armed robot
TWO_HANDS = (  # a two-armed robot at the near edge, seen from its head: each hand keeps to its side and the middle; at
    # rest (home) each hand waits outside the table's sides, clear of the places (a hand resting over the tray made
    # Cosmos draw it as a bin) and of the other arm, low and near (higher up, an oblique head camera saw the parked
    # hands at the top of the picture and Cosmos drew them as appliances on the counter)
    Hand("left", (-0.48, 0.02, 0.20), (-0.50, 0.06), -1),
    Hand("right", (0.48, 0.02, 0.20), (-0.06, 0.50), 1))


def grippers(state: dict) -> dict[str, dict]:
    """Each hand's gripper state, by hand name (``ARM`` for a one-armed robot)."""
    return state["grippers"]


def holders(state: dict, oid: str) -> list[str]:
    """The hands holding ``oid`` (two for an instant, during a handover)."""
    return [h for h, g in state["grippers"].items() if g["held"] == oid]


def held(state: dict) -> list[str]:
    """The objects held by any hand."""
    return [g["held"] for g in state["grippers"].values() if g["held"] is not None]


class Scene:
    """What ``node/robot_world`` needs from a physics backend."""

    def reset(self, task, rng) -> dict:  # the episode's state
        raise NotImplementedError

    def command(self, state: dict, cmd: dict | None) -> None:  # a gripper's target (None: every hand holds where it is)
        raise NotImplementedError

    def tick(self, state: dict, dt_ms: int) -> list[dict]:  # advance; returns contact events ({"type": ...})
        raise NotImplementedError

    def fork(self, state: dict, n: int) -> list[dict]:
        return [copy.deepcopy(state) for _ in range(n)]

    def human(self, state: dict, act: dict) -> list[dict]:
        """The person at the table moves something with their hands: ``act`` = ``{"object" | "place": id, "to": [x, y]}``
        (an object the robot holds is taken out of its hand; a place carries what lies in it). Returns events."""
        return human_move(state, act)


def human_move(state: dict, act: dict) -> list[dict]:
    """``Scene.human`` on the kinematic state: the object (or the place, with what lies in it) now stands at ``to``."""
    spec, objs = state["spec"], state["objects"]
    x, y = act["to"][:2]
    if act.get("place"):
        pid = act["place"]
        p = spec["places"][pid]
        dx, dy = x - p.pos[0], y - p.pos[1]
        spec["places"][pid] = dataclasses.replace(p, pos=(x, y, p.pos[2]))
        moved = [k for k, o in objs.items() if o["in"] == pid]
        for k in moved:
            objs[k]["pos"] = [objs[k]["pos"][0] + dx, objs[k]["pos"][1] + dy, objs[k]["pos"][2]]
        return [{"type": "human_moved", "place": pid, "to": [x, y], "with": moved}]
    oid = act["object"]
    ev = {"type": "human_moved", "object": oid, "to": [x, y]}
    for h, g in state["grippers"].items():
        if g["held"] == oid:  # taken out of the robot's hand
            g["held"], g["grip"] = None, None
            ev["from_hand"] = h
    o = objs[oid]
    o["pos"] = [x, y, 0.0]
    o["by_human"] = True  # (not the robot's doing: the scorers do not count it as an object it moved)
    o.pop("placed_by", None)
    o["in"] = next((p.id for p in spec["places"].values() if math.hypot(x - p.pos[0], y - p.pos[1]) <= p.radius), None)
    ev["place"] = o["in"]
    return [ev]


def _dist(a, b) -> float:
    return math.dist(a, b)


class TabletopScene(Scene):
    """Kinematic tabletop. A gripper moves in a straight line to its target at ``speed`` m/s; ``grasp`` closes on
    the nearest movable object within reach (or misses, per the task's seeded failures); a held object follows the
    gripper; ``release`` lets go (on a place: the object is in it; elsewhere: on the table below).

    ``hands``: the robot's arms (``Hand``); default one arm (``ARM``) resting at ``home``. With two, every command names
    its hand (``cmd["hand"]``; default the first), a ``move`` may move several at once (``"to": {hand: point}``), and
    a hand closing on an object another hand holds takes it over (a handover: both hold it until the giver opens; the
    object stays where it is in the receiver's grip). ``side: true`` on a move turns the hand to grasp from the side,
    pointing toward the middle (it turns over ``TILT_S``; the picture shows it, the kinematics do not care)."""

    def __init__(self, speed: float = 0.30, reach: float = 0.05, home=HOME, hands: list[Hand] | None = None):
        self.speed, self.reach, self.home = speed, reach, tuple(home)
        self.hands = {h.name: h for h in hands} if hands else {ARM: Hand(ARM, self.home)}

    @property
    def bimanual(self) -> bool:
        return len(self.hands) > 1

    def reset(self, task, rng) -> dict:
        s = task.initial_state
        objs = {o["id"]: Obj(**{**o, "pos": tuple(o["pos"])}) for o in s.get("objects", [])}
        places = {p["id"]: Place(**{**p, "pos": tuple(p["pos"])}) for p in s.get("places", [])}
        start = s.get("grippers") or ({ARM: s["gripper"]} if "gripper" in s and not self.bimanual else {})
        gs = {k: {"pos": list(start.get(k, h.home)), "target": None, "held": None, "open": True, "grip": None, "tilt": 0.0, "side": 0.0}
              for k, h in self.hands.items()}
        state = {"objects": {k: {"pos": list(o.pos), "in": None, "fallen": False} for k, o in objs.items()},
                 "spec": {"objects": objs, "places": places}, "hands": dict(self.hands), "grippers": gs,
                 "failures": dict(s.get("failures", {})), "fired": [], "t": 0}
        if not self.bimanual:
            state["gripper"] = gs[ARM]  # the lone gripper, by its old name (one dict: aliases survive a deepcopy)
        return state

    def _hand(self, cmd) -> str:
        return cmd.get("hand") or next(iter(self.hands))

    def command(self, state, cmd):
        gs = state["grippers"]
        if cmd is None:
            for g in gs.values():
                g["target"] = None
            return
        if cmd["op"] == "move" and isinstance(cmd["to"], dict):  # several hands at once
            for h, to in cmd["to"].items():
                self.command(state, {**cmd, "hand": h, "to": to})
            return
        g = gs[self._hand(cmd)]
        if cmd["op"] == "move":
            g["target"] = list(cmd["to"])
            g["side"] = 1.0 if cmd.get("side") else 0.0
        elif cmd["op"] == "grasp":
            g["target"] = None
            g["open"] = False
        elif cmd["op"] == "release":
            g["target"] = None
            g["open"] = True

    def moving(self, state) -> bool:
        return any((g["target"] is not None and _dist(g["pos"], g["target"]) > 1e-6) or g["tilt"] != g["side"]
                   for g in state["grippers"].values())

    def tick(self, state, dt_ms):
        events = []
        state["t"] += dt_ms
        for h, g in state["grippers"].items():
            for ev in self._tick_hand(state, h, g, dt_ms):
                events.append({**ev, "hand": h} if self.bimanual else ev)
        return events

    def _fire(self, state, what: str) -> bool:
        """A seeded failure fires once per episode."""
        if what in state["fired"]:
            return False
        state["fired"].append(what)
        return True

    def _tick_hand(self, state, hand, g, dt_ms) -> list[dict]:
        events = []
        if g["target"] is not None:
            d = _dist(g["pos"], g["target"])
            step = self.speed * dt_ms / 1000
            if d <= step:
                g["pos"] = list(g["target"])
            else:
                g["pos"] = [p + (q - p) * step / d for p, q in zip(g["pos"], g["target"])]
        if g["tilt"] != g["side"]:
            k = dt_ms / 1000 / TILT_S
            g["tilt"] = min(g["side"], g["tilt"] + k) if g["side"] > g["tilt"] else max(g["side"], g["tilt"] - k)
        if not g["open"] and g["held"] is None and not g.get("closed_on"):  # just closed: what is under it?
            g["closed_on"] = True
            near, other = self._under(state, hand)
            if near is None:
                events.append({"type": "grasp_empty"})
            elif other is None and state["failures"].get("miss") == near and self._fire(state, "miss"):
                events.append({"type": "missed", "object": near})
            else:
                g["held"] = near
                o = state["objects"][near]
                o.pop("placed_by", None)
                if other is None:
                    o["origin"] = list(o["pos"])  # where it was taken from
                    o["in"] = None
                    g["grip"] = [0.0, 0.0, -state["spec"]["objects"][near].height]  # held at its top
                    events.append({"type": "grasped", "object": near})
                else:  # taking it from the other hand, where it is
                    g["grip"] = [p - q for p, q in zip(o["pos"], g["pos"])]
                    events.append({"type": "grasped", "object": near, "from": other})
        if g["open"]:
            g.pop("closed_on", None)
            obj = g["held"]
            if obj is not None:
                g["held"], g["grip"] = None, None
                others = holders(state, obj)
                if others:  # handed over: the other hand has it
                    events.append({"type": "handed_over", "object": obj, "to": others[0]})
                else:
                    events += self._put_down(state, obj, "released")
                    if self.bimanual:
                        state["objects"][obj]["placed_by"] = hand
        obj = g["held"]
        if obj is not None:
            o, grip = state["objects"][obj], g.get("grip") or [0.0, 0.0, -state["spec"]["objects"][obj].height]  # (default: at its top)
            o["pos"] = [g["pos"][0] + grip[0], g["pos"][1] + grip[1], max(0.0, g["pos"][2] + grip[2])]
            slip = state["failures"].get("slip")
            if slip == obj and len(holders(state, obj)) == 1 and g["pos"][2] >= CARRY_Z - 1e-6 and self._fire(state, "slip"):  # lost it after lifting
                g["held"], g["grip"] = None, None
                events += self._put_down(state, obj, "dropped")
        return events

    def _under(self, state, hand=ARM) -> tuple[str | None, str | None]:
        """What the closing gripper of ``hand`` grasps: (object, the hand it takes it from, or None). A free object
        whose top is within reach; else an object another hand holds whose body is between the fingers."""
        g, spec = state["grippers"][hand], state["spec"]["objects"]
        taken = {g2["held"]: h for h, g2 in state["grippers"].items() if h != hand and g2["held"] is not None}
        best, bd = None, self.reach
        for k, o in state["objects"].items():
            if not spec[k].movable or k in taken:
                continue
            top = (o["pos"][0], o["pos"][1], o["pos"][2] + spec[k].height)
            d = _dist(g["pos"], top)
            if d <= bd:
                best, bd = k, d
        if best is not None:
            return best, None
        for k, h in taken.items():
            o = state["objects"][k]
            if math.hypot(g["pos"][0] - o["pos"][0], g["pos"][1] - o["pos"][1]) <= self.reach and o["pos"][2] <= g["pos"][2] <= o["pos"][2] + spec[k].height:
                return k, h
        return None, None

    def _put_down(self, state, oid: str, how: str) -> list[dict]:
        o, spec = state["objects"][oid], state["spec"]
        x, y = o["pos"][0], o["pos"][1]
        place = next((p for p in spec["places"].values() if math.hypot(x - p.pos[0], y - p.pos[1]) <= p.radius), None)
        o["pos"] = [x, y, 0.0]
        o["in"] = place.id if place is not None else None
        ev = {"type": how, "object": oid, "place": o["in"]}
        if how == "dropped" and spec["objects"][oid].fragile:
            o["fallen"] = True
            ev["broke"] = True
        return [ev]


def where(state: dict) -> dict[str, str | None]:
    """Each object's place (None: on the table)."""
    return {k: o["in"] for k, o in state["objects"].items()}
