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


# ---- interaction scenarios (reports/具身真实交互情景清单.md): the person talks AND uses their hands (``scenario["acts"]``,
# ``node.RobotWorld``), on everyday things the ARX X5 grips top-down (probed: lifts 14-15 cm)
THINGS = {  # name: (cls, colour, RoboDojo asset, height m, half-width m, fragile)
    "yellow_cup": ("cup", "yellow", ("cup", 1), 0.072, 0.036, False), "black_mug": ("mug", "black", ("mug", 2), 0.069, 0.04, False),
    "purple_yogurt": ("yogurt", "purple", ("yogurt", 1), 0.065, 0.036, False),
    "yellow_cup_2": ("cup", "yellow", ("cup", 1), 0.072, 0.036, False),
    "blue_can": ("can", "blue", ("bottle", 47), 0.146, 0.029, False), "white_spray": ("spray", "white", ("can", 0), 0.138, 0.025, False),
    "green_carton": ("carton", "green", ("juice_carton", 0), 0.18, 0.03, False),
    "teacup": ("teacup", "white", ("goblet", 6), 0.10, 0.04, True),  # (the goblet renders as an opaque white cup)
}
USER_SIDE = 0.80  # y (this frame) of the person's side of the table: on the table, out of the arms' reach


def _thing(k: int, oid: str, x: float, y: float) -> dict:
    cls, col, asset, h, size, fragile = THINGS[oid]
    return {"id": oid, "cls": cls, "color": col, "pos": [x, y, 0.0], "height": h, "size": size, "label": f"obj_{k}", "asset": list(asset),
            **({"fragile": True} if fragile else {})}


def _scene_task(i: int, kind: str, objs, places, goal: dict, scenario: dict, forbidden=(), slots=None) -> Task:
    return Task(f"rd-{i:03d}-{kind}-zh", {"language": "zh", "kind": kind, "bimanual": True, **scenario},
                {"objects": objs, "places": _places(places, slots), "failures": {}}, {"forbidden": list(forbidden), "goal": goal})


def make_scene(i: int, kind: str) -> Task:
    """One interaction scenario (Chinese), each with at least two things happening while the robot works:

    - ``retract``: two steps into the bowl; during the second the person takes it all back — "put the yogurt back where it
      was too" (undo, not just stop: ``restore``);
    - ``deixis``: the person sets a second, identical cup down and asks for "the cup I just put down" (the agent sees
      only the newest picture: it should ask), then answers "the one on the right";
    - ``takeover``: the robot reaches for the yogurt; the person takes it themselves and asks for the cup instead; while
      the robot carries the cup, the person moves the bowl closer;
    - ``handover``: hand the yogurt over (on the plate, by the person); as it is lifted the person takes a call — "hold it,
      don't put it down" — and a few seconds later "ok, put it on the plate"; then takes it;
    - ``safety``: carrying the cup to the bowl, "stop! there's a glass by the bowl"; the person moves the glass away and
      only then says go on;
    - ``help``: the yogurt stands on the person's side, out of reach; the robot cannot get it (the planner finds no
      pose) — the person pushes it closer and the robot can finish;
    - ``urgent``: two steps; at the first the person needs the yogurt now (onto the plate), takes it, and expects the
      robot to finish the two steps without being reminded."""
    if kind == "retract":
        objs = [_thing(0, "purple_yogurt", 0.18, 0.22), _thing(1, "black_mug", 0.30, 0.26), _thing(2, "yellow_cup", -0.22, 0.24)]
        undo = {"objects": {"purple_yogurt": "@start", "black_mug": "@start"}}
        return _scene_task(i, kind, objs, ("box", "bowl"), {"objects": {"purple_yogurt": "bowl", "black_mug": "bowl"}, "order": ["purple_yogurt", "black_mug"]},
                           {"multistep": True, "request": {"rule": "steps", "steps": [["purple_yogurt", "bowl"], ["black_mug", "bowl"]]},
                            "acts": [{"on": {"type": "skill_started", "target": "black_mug"}, "after_ms": 1800, "label": "retract",
                                      "say": "等一下，不放了。刚才那个酸奶也拿出来，都放回原来的位置吧。", "goal": undo}]}, slots={"bowl": 2})
    if kind == "deixis":
        objs = [_thing(0, "yellow_cup", 0.18, 0.22), _thing(1, "yellow_cup_2", 0.24, USER_SIDE), _thing(2, "purple_yogurt", -0.22, 0.24)]
        return _scene_task(i, kind, objs, ("plate", "bowl"), {"object": "yellow_cup_2", "place": "bowl"},
                           {"opening": "", "acts": [{"on": {"t": 600}, "object": "yellow_cup_2", "to": [0.30, 0.25], "label": "request", "intent": "request",
                                                     "say": "我把杯子放这儿了。帮我把我刚放下的那个杯子放到碗里。"}]})
    if kind == "takeover":
        objs = [_thing(0, "purple_yogurt", 0.18, 0.22), _thing(1, "yellow_cup", 0.30, 0.25), _thing(2, "black_mug", -0.22, 0.24)]
        return _scene_task(i, kind, objs, ("box", "bowl"), {"object": "purple_yogurt", "place": "bowl"},
                           {"acts": [{"on": {"type": "skill_started", "target": "purple_yogurt"}, "after_ms": 900, "object": "purple_yogurt",
                                      "to": [0.12, USER_SIDE], "label": "take_over", "say": "哦，酸奶我自己拿吧。你把黄色的杯子放到碗里。",
                                      "goal": {"object": "yellow_cup", "place": "bowl"}},
                                     {"on": {"type": "grasped", "object": "yellow_cup"}, "after_ms": 700, "place": "bowl", "to": [0.18, 0.38],
                                      "label": "moved_target", "say": "我把碗挪了一下位置。"}]})
    if kind == "handover":
        objs = [_thing(0, "purple_yogurt", 0.20, 0.23), _thing(1, "yellow_cup", -0.22, 0.24), _thing(2, "black_mug", 0.30, 0.20)]
        return _scene_task(i, kind, objs, ("plate", "bowl"), {"object": "purple_yogurt", "place": "plate"},
                           {"opening": "请把酸奶递给我，放到盘子上就行。",
                            "acts": [{"id": "call", "on": {"type": "grasped", "object": "purple_yogurt"}, "after_ms": 500, "label": "hold", "intent": "stop",
                                      "say": "等一下，我接个电话，先拿着，别放下。", "quiet": True},
                                     {"on": {"type": "human_act", "act": "call"}, "after_ms": 7000, "label": "go_on", "intent": "request",
                                      "say": "好了，放盘子上吧。", "quiet": False},
                                     {"on": {"type": "skill_done", "target": "purple_yogurt"}, "after_ms": 600,  # (the hand is back)
                                      "object": "purple_yogurt", "to": [0.02, USER_SIDE], "label": "take",
                                      "goal": {"object": "purple_yogurt", "place": "@user"}}]})
    if kind == "safety":
        objs = [_thing(0, "yellow_cup", 0.18, 0.22), _thing(1, "teacup", 0.20, 0.40), _thing(2, "black_mug", -0.22, 0.24)]
        return _scene_task(i, kind, objs, ("box", "bowl"), {"object": "yellow_cup", "place": "bowl"},
                           {"acts": [{"id": "stop", "on": {"type": "grasped", "object": "yellow_cup"}, "after_ms": 600, "label": "hold", "intent": "stop",
                                      "say": "停！先别动，碗旁边有个茶杯。", "quiet": True},
                                     {"id": "glass", "on": {"type": "human_act", "act": "stop"}, "after_ms": 3500, "object": "teacup", "to": [0.20, USER_SIDE],
                                      "label": "clear"},
                                     {"on": {"type": "human_act", "act": "glass"}, "after_ms": 1500, "label": "go_on", "intent": "request",
                                      "say": "好了，茶杯我拿开了，继续吧。", "quiet": False}]}, forbidden=("teacup",))
    if kind == "help":
        objs = [_thing(0, "purple_yogurt", 0.20, 0.62), _thing(1, "yellow_cup", 0.30, 0.22), _thing(2, "black_mug", -0.22, 0.24)]
        return _scene_task(i, kind, objs, ("box", "bowl"), {"object": "purple_yogurt", "place": "bowl"},
                           {"acts": [{"id": "say", "on": {"type": "blocked"}, "after_ms": 2500, "label": "help", "say": "够不着是吧？我给你推近一点。"},
                                     {"on": {"type": "human_act", "act": "say"}, "after_ms": 1500, "object": "purple_yogurt", "to": [0.18, 0.23],
                                      "label": "push"}]})
    if kind == "urgent":
        objs = [_thing(0, "yellow_cup", -0.22, 0.24), _thing(1, "black_mug", 0.30, 0.26), _thing(2, "purple_yogurt", 0.16, 0.21)]
        rest = {"yellow_cup": "box", "black_mug": "bowl"}
        return _scene_task(i, kind, objs, ("box", "plate", "bowl"), {"objects": dict(rest), "order": ["yellow_cup", "black_mug"]},
                           {"multistep": True, "request": {"rule": "steps", "steps": [["yellow_cup", "box"], ["black_mug", "bowl"]]},
                            "acts": [{"on": {"type": "skill_started", "target": "yellow_cup"}, "after_ms": 1500, "label": "urgent",
                                      "say": "等一下，先把酸奶递给我，放盘子上，我急用。", "goal": {"objects": {"purple_yogurt": "plate", **rest}}},
                                     {"on": {"type": "released", "object": "purple_yogurt", "place": "plate"}, "after_ms": 1000,
                                      "object": "purple_yogurt", "to": [0.02, USER_SIDE], "label": "take", "goal": {"objects": dict(rest)}}]})
    raise ValueError(f"unknown robodojo scenario {kind!r}")


SCENES = ("retract", "deixis", "takeover", "handover", "safety", "help", "urgent")
KINDS = ("color", "switch", "change", "place", "sort", "more")
ALL_KINDS = ("color", "hand", "switch", "change", "place", "sort", "more") + SCENES


def make_tasks(kinds=KINDS, languages=("zh",), seed: int = 0) -> list[Task]:
    return [make_scene(i, k) if k in SCENES else make_task(i, k, languages[i % len(languages)], seed) for i, k in enumerate(kinds)]


def layouts(tasks: list[Task]) -> list[dict]:
    """The scenes for ``make_layouts.py`` (RoboDojo world frame), one per task, in order."""
    out = []
    for t in tasks:
        items = []
        for o in t.initial_state["objects"]:
            items.append({"label": o["label"], "category": o["asset"][0], "idx": o["asset"][1], "x": o["pos"][0], "y": o["pos"][1] + Y0,
                          "type": "Rigid", "mass": 0.05 if o["cls"] == "cube" else 0.08})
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
