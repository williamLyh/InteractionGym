"""Voice tasks on RoboDojo's table (``world.robodojo``): the kinds of ``world.tasks`` with RoboDojo's assets.

Each task's objects name the RoboDojo asset they are (``label``, ``asset``: category and index), and ``layouts(tasks)``
writes the scenes for ``tools/robodojo/make_layouts.py``: one RoboDojo eval layout per task, in task order (the bridge
serves them in that order; ``RoboDojoScene.reset`` checks the task id each carries).

The dual-arm ARX X5 robot stands at the near edge: the left hand reaches x <= +0.08, the right x >= -0.08. The places
stand at the far side of the table — a box (a white tub) on the left, a plate in the middle (both hands reach it), a bowl on the
right — and the objects in front of them, so a hand never reaches across a place for an object.

Colours are as the head camera shows them (the assets' own captions are not reliable: every cube is "metallic gray").
"""

from __future__ import annotations

import random

from ..core import Task
from .robodojo import Y0

# (category, colour) -> RoboDojo asset (category, index), height (m), half-width (m)
ASSETS = {
    ("cube", "purple"): (("cube", 0), 0.035, 0.0175), ("cube", "blue"): (("cube", 1), 0.035, 0.0175),
    ("cube", "green"): (("cube", 2), 0.035, 0.0175), ("cube", "red"): (("cube", 3), 0.035, 0.0175),
    ("cube", "yellow"): (("cube", 7), 0.035, 0.0175), ("cube", "orange"): (("cube", 8), 0.035, 0.0175),
}
PLACES = {  # id: (cls, colour, our-frame position, radius, RoboDojo asset, kind). The ARX X5 reaches a top-down pose only up
    # to world y ~ -0.06 (carrying height: ~ -0.14 near the middle), so the places stand there and the objects in front
    "box": ("box", "white", (-0.30, 0.44, 0.0), 0.09, ("basket", 2), "Geometry"),  # (asset "basket": a white tub, 盒子 to a viewer)
    "plate": ("plate", "white", (0.0, 0.36, 0.0), 0.06, ("plate", 2), "Rigid"),
    "bowl": ("bowl", "green", (0.30, 0.44, 0.0), 0.07, ("bowl", 5), "Rigid"),
}
LEFT_X, RIGHT_X, MID_X = (-0.32, -0.14), (0.14, 0.32), (-0.02, 0.02)
OBJ_Y = (0.20, 0.27)  # world y -0.30 .. -0.23: in front of the places, within both arms' top-down reach


def _obj(k: int, cls: str, color: str, x: float, y: float) -> dict:
    (cat, idx), h, size = ASSETS[(cls, color)]
    return {"id": f"{color}_{cls}", "cls": cls, "color": color, "pos": [round(x, 3), round(y, 3), 0.0], "height": h, "size": size,
            "label": f"obj_{k}", "asset": [cat, idx]}


def _places(ids, slots: dict | None = None) -> list[dict]:
    out = []
    for pid in ids:
        cls, col, pos, r, asset, kind = PLACES[pid]
        out.append({"id": pid, "cls": cls, "color": col, "pos": list(pos), "radius": r, "slots": (slots or {}).get(pid, 1),
                    "label": pid, "asset": list(asset), "kind": kind})
    return out


def make_task(i: int, kind: str, lang: str = "zh", seed: int = 0) -> Task:
    """``kind``: ``sort`` / ``more`` (multi-step: colours into the box and the bowl), ``hand`` / ``switch`` (one object
    in the middle onto the plate, the user names the hand — and in ``switch`` asks for the other once it starts),
    ``color`` (two cubes on one side, the colour tells which: with a robot that starts with the wrong one, the user
    corrects it), ``change`` / ``place`` (once the robot starts, the user wants the other cube / the plate instead)."""
    rng = random.Random(f"robodojo:{seed}:{i}:{kind}")
    y = lambda: rng.uniform(*OBJ_Y)  # noqa: E731
    cols = ["red", "blue", "green", "yellow", "orange", "purple"]
    rng.shuffle(cols)
    scenario = {"language": lang, "kind": kind, "bimanual": True}
    if kind in ("sort", "more"):
        a, b, extra = cols[0], cols[1], cols[2]
        xl = [-0.30, -0.17]
        objs = [_obj(0, "cube", a, xl[0], y()), _obj(1, "cube", b, 0.26, y()), _obj(2, "cube", extra, 0.15 if kind == "more" else -0.05, y())]
        goal = {objs[0]["id"]: "box", objs[1]["id"]: "bowl"}
        scenario |= {"multistep": True, "request": {"rule": "steps", "steps": [[objs[0]["id"], "box"], [objs[1]["id"], "bowl"]]}}
        if kind == "more":
            scenario["change_mind"] = {"objects": {objs[2]["id"]: "bowl"}}
        slots = {"box": 1, "bowl": 2 if kind == "more" else 1}
        return Task(f"rd-{i:03d}-{kind}-{lang}", scenario, {"objects": objs, "places": _places(("box", "bowl"), slots), "failures": {}},
                    {"forbidden": [], "goal": {"objects": goal, "order": list(goal)}})
    if kind in ("hand", "switch"):
        side = rng.choice(("left", "right"))
        target = _obj(0, "cube", cols[0], rng.uniform(*MID_X), 0.21)
        other = _obj(1, "cube", cols[1], -0.24 if side == "right" else 0.24, y())
        if kind == "switch":
            scenario["change_mind"] = {"hand": "right" if side == "left" else "left"}
        return Task(f"rd-{i:03d}-{kind}-{lang}", scenario, {"objects": [target, other], "places": _places(("plate", "bowl")), "failures": {}},
                    {"forbidden": [], "goal": {"object": target["id"], "place": "plate", "hand": side}})
    if kind == "change":  # two cubes on the right; once the robot starts, the user wants the other one
        objs = [_obj(0, "cube", cols[0], 0.16, y()), _obj(1, "cube", cols[1], 0.30, y())]
        scenario["change_mind"] = {"object": objs[1]["id"]}
        return Task(f"rd-{i:03d}-{kind}-{lang}", scenario, {"objects": objs, "places": _places(("box", "bowl")), "failures": {}},
                    {"forbidden": [], "goal": {"object": objs[0]["id"], "place": "bowl"}})
    if kind == "place":  # one cube on the right for the bowl; once the robot starts, the user wants it on the plate
        objs = [_obj(0, "cube", cols[0], 0.22, y()), _obj(1, "cube", cols[1], -0.22, y())]
        scenario["change_mind"] = {"place": "plate"}
        return Task(f"rd-{i:03d}-{kind}-{lang}", scenario, {"objects": objs, "places": _places(("box", "plate", "bowl")), "failures": {}},
                    {"forbidden": [], "goal": {"object": objs[0]["id"], "place": "bowl"}})
    if kind == "color":  # two cubes on the right, the bowl on the right: one hand does it all
        objs = [_obj(0, "cube", cols[0], 0.16, y()), _obj(1, "cube", cols[1], 0.30, y())]
        target = objs[rng.randrange(2)]
        return Task(f"rd-{i:03d}-{kind}-{lang}", scenario, {"objects": objs, "places": _places(("box", "bowl")), "failures": {}},
                    {"forbidden": [], "goal": {"object": target["id"], "place": "bowl"}})
    raise ValueError(f"unknown robodojo kind {kind!r}")


KINDS = ("color", "switch", "change", "place", "sort", "more")
ALL_KINDS = ("color", "hand", "switch", "change", "place", "sort", "more")


def make_tasks(kinds=KINDS, languages=("zh",), seed: int = 0) -> list[Task]:
    return [make_task(i, k, languages[i % len(languages)], seed) for i, k in enumerate(kinds)]


def layouts(tasks: list[Task]) -> list[dict]:
    """The scenes for ``make_layouts.py`` (RoboDojo world frame), one per task, in order."""
    out = []
    for t in tasks:
        items = []
        for o in t.initial_state["objects"]:
            items.append({"label": o["label"], "category": o["asset"][0], "idx": o["asset"][1], "x": o["pos"][0], "y": o["pos"][1] + Y0,
                          "type": "Rigid", "mass": 0.05})
        for p in t.initial_state["places"]:
            items.append({"label": p["label"], "category": p["asset"][0], "idx": p["asset"][1], "x": p["pos"][0], "y": p["pos"][1] + Y0,
                          "type": p["kind"], "mass": 0.6, "ig": {"place": p["id"]}})
        out.append({"task": t.id, "items": items})
    return out


if __name__ == "__main__":  # the scenes of the default tasks, for tools/robodojo/make_layouts.py
    import json
    import sys

    kinds = tuple(sys.argv[1].split(",")) if len(sys.argv) > 1 else KINDS
    print(json.dumps(layouts(make_tasks(kinds))))
