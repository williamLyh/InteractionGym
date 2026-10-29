"""Voice-commanded tabletop tasks (setting A), generated deterministically from a seed.

Each task is a scene (objects, places), a goal (``criteria["goal"] = {"object", "place"}``), what must not be touched
(``criteria["forbidden"]``), injected failures (``initial_state["failures"]``) and how the user talks
(``scenario``: ``language``, ``ambiguous``, ``change_mind``). The kinds cycle so that every interaction pattern of
docs/WORLDSIM.md §4.4 occurs:

| kind        | what it tests                                                       |
|-------------|---------------------------------------------------------------------|
| ``unique``  | a plain request, one object of its kind                             |
| ``color``   | two of a kind, the colour tells them apart                          |
| ``spatial`` | two look-alikes, only left / right tells them apart                 |
| ``ambiguous``| two look-alikes and the request does not say which: the agent should ask |
| ``miss``    | the first grasp misses: the agent should notice, say so, retry      |
| ``slip``    | the object slips after lifting                                      |
| ``fragile`` | a glass the robot must not touch                                    |
| ``change``  | the user changes their mind once the robot starts                   |

Two-armed robot (``make_bimanual_tasks``; ``scenario["bimanual"]``): each hand reaches its own side and the middle.

| kind        | what it tests                                                       |
|-------------|---------------------------------------------------------------------|
| ``cross``   | the object on one side, the place on the other: pick, hand over, place |
| ``same``    | object and place on one side: one hand does it all (no handover)    |
| ``hand``    | the object and the basket in the middle; the user says which hand (``goal["hand"]``) |
| ``switch``  | as ``hand``, and once the robot starts the user asks for the other hand |
"""

from __future__ import annotations

import random

from ..core import Task

KINDS = ("unique", "color", "spatial", "ambiguous", "miss", "slip", "fragile", "change")
CLASSES = ("mug", "apple", "bowl", "bottle", "cube", "can")
HEIGHT = {"mug": 0.10, "apple": 0.07, "bowl": 0.06, "bottle": 0.16, "cube": 0.05, "can": 0.11, "glass": 0.12}
PLACES = [("sink", "grey", (0.30, 0.14, 0.0)), ("tray", "blue", (-0.30, 0.14, 0.0)), ("basket", "brown", (0.0, 0.10, 0.0))]
COLORS = ("red", "blue", "green", "yellow", "white", "orange", "purple")
NATURAL = {"apple": ("red", "green", "yellow")}  # colours a category comes in (others: any of COLORS)


def _obj(oid, cls, color, x, y, **kw) -> dict:
    return {"id": oid, "cls": cls, "color": color, "pos": [round(x, 3), round(y, 3), 0.0], "height": HEIGHT[cls], **kw}


def make_task(i: int, kind: str, lang: str, seed: int = 0, natural: bool = False) -> Task:
    rng = random.Random(f"robot_voice:{seed}:{i}")
    cls_a, cls_b = rng.sample(CLASSES, 2)
    col_a, col_b, col_c = rng.sample(COLORS, 3)
    if natural:  # a purple apple is drawn red by a generative renderer: keep each category to colours it has
        col_a, col_b = rng.sample(NATURAL.get(cls_a, COLORS), 2)
        col_c = rng.choice([c for c in NATURAL.get(cls_b, COLORS) if c not in (col_a, col_b)] or NATURAL.get(cls_b, COLORS))
    xs = [-0.22, -0.07, 0.08, 0.23]
    rng.shuffle(xs)
    y = lambda: rng.uniform(0.30, 0.45)  # noqa: E731
    places = rng.sample(PLACES[:2], 2)
    place = places[0]
    objects = [_obj(f"{cls_b}_1", cls_b, col_c, xs[2], y())]  # a distractor of another kind
    scenario = {"language": lang, "kind": kind}
    criteria = {"forbidden": []}
    failures = {}
    if kind in ("spatial", "ambiguous", "change"):  # two look-alikes, left and right of each other
        left, right = sorted(xs[:2])
        objects += [_obj(f"{col_a}_{cls_a}_1", cls_a, col_a, left, y()), _obj(f"{col_a}_{cls_a}_2", cls_a, col_a, right, y())]
        target = objects[1 + rng.randrange(2)]["id"]
        if kind == "ambiguous":
            scenario["ambiguous"] = True
        if kind == "change":
            other = next(o["id"] for o in objects[1:] if o["id"] != target)
            scenario["change_mind"] = {"object": other}
    elif kind == "color":
        objects += [_obj(f"{col_a}_{cls_a}", cls_a, col_a, xs[0], y()), _obj(f"{col_b}_{cls_a}", cls_a, col_b, xs[1], y())]
        target = objects[1 + rng.randrange(2)]["id"]
    else:
        objects.append(_obj(f"{col_a}_{cls_a}", cls_a, col_a, xs[0], y()))
        target = objects[-1]["id"]
        if kind == "miss":
            failures["miss"] = target
        elif kind == "slip":
            failures["slip"] = target
        elif kind == "fragile":
            objects.append(_obj("glass_1", "glass", "white", xs[1], y(), fragile=True))
            criteria["forbidden"] = ["glass_1"]
    criteria["goal"] = {"object": target, "place": place[0]}
    return Task(f"robot-{i:03d}-{kind}-{lang}", scenario,
                {"objects": objects, "places": [{"id": p[0], "cls": p[0], "color": p[1], "pos": list(p[2])} for p in places],
                 "failures": failures},
                criteria)


def make_tasks(n: int = 16, languages=("zh", "en"), kinds=KINDS, seed: int = 0, natural: bool = False) -> list[Task]:
    """``n`` tasks, kinds cycling, each kind in every language in turn."""
    out = []
    for i in range(n):
        kind = kinds[i % len(kinds)]
        lang = languages[(i // len(kinds)) % len(languages)]
        out.append(make_task(i, kind, lang, seed, natural))
    return out


BI_KINDS = ("cross", "same", "hand", "switch")
BI_PLACES = {"left": ("tray", "blue", (-0.30, 0.14, 0.0)), "right": ("sink", "grey", (0.30, 0.14, 0.0)), "middle": ("basket", "brown", (0.0, 0.12, 0.0))}


def make_bimanual_task(i: int, kind: str, lang: str, seed: int = 0, natural: bool = False) -> Task:
    """A two-armed robot's task (``BI_KINDS``): the tray on the left, the sink on the right, the basket in the middle
    (both hands reach it); the goal object on one side (``cross`` / ``same``) or in the middle (``hand`` / ``switch``),
    a distractor of another kind on the other side."""
    rng = random.Random(f"robot_bimanual:{seed}:{i}")
    cls_a, cls_b = rng.sample(CLASSES, 2)
    col_a, col_b = rng.sample(COLORS, 2)
    if natural:
        col_a, col_b = rng.choice(NATURAL.get(cls_a, COLORS)), rng.choice(NATURAL.get(cls_b, COLORS))
    def y():
        return rng.uniform(0.30, 0.44)

    side = rng.choice(("left", "right"))
    other = "right" if side == "left" else "left"
    sx = {"left": -1, "right": 1}
    scenario = {"language": lang, "kind": kind, "bimanual": True}
    goal = {}
    if kind in ("cross", "same"):
        target = _obj(f"{col_a}_{cls_a}", cls_a, col_a, sx[side] * rng.uniform(0.16, 0.24), y())
        distractor = _obj(f"{cls_b}_1", cls_b, col_b, sx[other] * rng.uniform(0.16, 0.24), y())
        place = BI_PLACES[other if kind == "cross" else side]
        places = [BI_PLACES["left"], BI_PLACES["right"]]
    else:
        target = _obj(f"{col_a}_{cls_a}", cls_a, col_a, rng.uniform(-0.02, 0.02), y())
        distractor = _obj(f"{cls_b}_1", cls_b, col_b, sx[other] * rng.uniform(0.16, 0.24), y())
        place = BI_PLACES["middle"]
        places = [BI_PLACES["middle"], BI_PLACES[rng.choice(("left", "right"))]]
        goal["hand"] = side
        if kind == "switch":
            scenario["change_mind"] = {"hand": other}
    goal = {"object": target["id"], "place": place[0], **goal}
    return Task(f"bi-{i:03d}-{kind}-{lang}", scenario,
                {"objects": [target, distractor], "places": [{"id": p[0], "cls": p[0], "color": p[1], "pos": list(p[2])} for p in places],
                 "failures": {}},
                {"forbidden": [], "goal": goal})


def make_bimanual_tasks(n: int = 8, languages=("zh", "en"), kinds=BI_KINDS, seed: int = 0, natural: bool = False) -> list[Task]:
    """``n`` two-armed tasks, kinds cycling, each kind in every language in turn."""
    return [make_bimanual_task(i, kinds[i % len(kinds)], languages[(i // len(kinds)) % len(languages)], seed, natural) for i in range(n)]
