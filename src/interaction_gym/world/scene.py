"""The physical scene: explicit state, advanced in fixed ticks. Everything the user sees, the camera shows and the
scorers judge is read from it (docs/WORLDSIM.md §3: the kernel leads, the physics state is the truth).

``TabletopScene`` is the pure-Python kinematic backend: a table, objects on it, places (a sink, a tray), and one
gripper moving at a fixed speed. Grasps attach the object to the gripper; seeded failures (a missed grasp, a slip
after lift) come from the task. It is deterministic, cheap and forks by copying its state — enough for the
interaction (who refers to what, when the user reacts, how fast the agent stops). A MuJoCo backend implements the
same methods (``Scene``) when contact physics matters (§7).

Coordinates: metres; x to the robot's right, y away from the robot, z up. The table top is z = 0.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

HOME = (0.0, -0.02, 0.42)  # the gripper's rest pose: above the near edge, out of the way of the view
CARRY_Z = 0.20  # height objects are carried at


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
    """A region objects are put in: ``pos`` its centre on the table, ``radius`` its half-width."""

    id: str
    cls: str
    color: str
    pos: tuple[float, float, float]
    radius: float = 0.10


COLORS = {  # name -> RGB as rendered natively; the zh name is what the user says
    "red": (200, 40, 40), "blue": (40, 80, 200), "green": (40, 160, 70), "yellow": (230, 200, 40),
    "white": (235, 235, 235), "black": (40, 40, 40), "orange": (240, 130, 30), "purple": (130, 60, 170),
    "grey": (140, 140, 140), "brown": (130, 85, 50),
}


class Scene:
    """What ``node/robot_world`` needs from a physics backend."""

    def reset(self, task, rng) -> dict:  # the episode's state
        raise NotImplementedError

    def command(self, state: dict, cmd: dict | None) -> None:  # the gripper's target (None: hold where it is)
        raise NotImplementedError

    def tick(self, state: dict, dt_ms: int) -> list[dict]:  # advance; returns contact events ({"type": ...})
        raise NotImplementedError

    def fork(self, state: dict, n: int) -> list[dict]:
        return [copy.deepcopy(state) for _ in range(n)]


def _dist(a, b) -> float:
    return math.dist(a, b)


class TabletopScene(Scene):
    """Kinematic tabletop. The gripper moves in a straight line to its target at ``speed`` m/s; ``grasp`` closes on
    the nearest movable object within reach (or misses, per the task's seeded failures); a held object follows the
    gripper; ``release`` lets go (on a place: the object is in it; elsewhere: on the table below)."""

    def __init__(self, speed: float = 0.30, reach: float = 0.05, home=HOME):
        self.speed, self.reach, self.home = speed, reach, tuple(home)

    def reset(self, task, rng) -> dict:
        s = task.initial_state
        objs = {o["id"]: Obj(**{**o, "pos": tuple(o["pos"])}) for o in s.get("objects", [])}
        places = {p["id"]: Place(**{**p, "pos": tuple(p["pos"])}) for p in s.get("places", [])}
        return {"objects": {k: {"pos": list(o.pos), "in": None, "fallen": False} for k, o in objs.items()},
                "spec": {"objects": objs, "places": places},
                "gripper": {"pos": list(s.get("gripper", self.home)), "target": None, "held": None, "open": True},
                "failures": dict(s.get("failures", {})), "t": 0}

    def command(self, state, cmd):
        g = state["gripper"]
        if cmd is None:
            g["target"] = None
        elif cmd["op"] == "move":
            g["target"] = list(cmd["to"])
        elif cmd["op"] == "grasp":
            g["target"] = None
            g["open"] = False
        elif cmd["op"] == "release":
            g["target"] = None
            g["open"] = True

    def moving(self, state) -> bool:
        g = state["gripper"]
        return g["target"] is not None and _dist(g["pos"], g["target"]) > 1e-6

    def tick(self, state, dt_ms):
        g, events = state["gripper"], []
        state["t"] += dt_ms
        if g["target"] is not None:
            d = _dist(g["pos"], g["target"])
            step = self.speed * dt_ms / 1000
            if d <= step:
                g["pos"] = list(g["target"])
            else:
                g["pos"] = [p + (q - p) * step / d for p, q in zip(g["pos"], g["target"])]
        if not g["open"] and g["held"] is None and not g.get("closed_on"):  # just closed: what is under it?
            g["closed_on"] = True
            near = self._under(state)
            if near is None:
                events.append({"type": "grasp_empty"})
            elif state["failures"].get("miss") == near and not g.get("missed_once"):
                g["missed_once"] = True
                events.append({"type": "missed", "object": near})
            else:
                g["held"] = near
                state["objects"][near]["origin"] = list(state["objects"][near]["pos"])  # where it was taken from
                state["objects"][near]["in"] = None
                events.append({"type": "grasped", "object": near})
        if g["open"]:
            g.pop("closed_on", None)
            held = g["held"]
            if held is not None:
                g["held"] = None
                events += self._put_down(state, held, "released")
        held = g["held"]
        if held is not None:
            o = state["objects"][held]
            o["pos"] = [g["pos"][0], g["pos"][1], max(0.0, g["pos"][2] - state["spec"]["objects"][held].height)]
            slip = state["failures"].get("slip")
            if slip == held and g["pos"][2] >= CARRY_Z - 1e-6 and not g.get("slipped_once"):  # lost it after lifting
                g["slipped_once"] = True
                g["held"] = None
                events += self._put_down(state, held, "dropped")
        return events

    def _under(self, state) -> str | None:
        g, spec = state["gripper"], state["spec"]["objects"]
        best, bd = None, self.reach
        for k, o in state["objects"].items():
            if not spec[k].movable:
                continue
            top = (o["pos"][0], o["pos"][1], o["pos"][2] + spec[k].height)
            d = _dist(g["pos"], top)
            if d <= bd:
                best, bd = k, d
        return best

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
