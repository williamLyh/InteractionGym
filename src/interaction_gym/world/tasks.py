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

Multi-step tasks (``make_multistep_tasks``; ``scenario["multistep"]``; one arm, or two with ``bimanual``): several
objects, one request. The goal is ``{"objects": {object: place, ...}}`` (``"order"``: the objects in the order asked
for); ``scenario["request"]`` says how the user puts it (``source.request_text``).

| kind        | what it tests                                                       |
|-------------|---------------------------------------------------------------------|
| ``sort``    | 3–4 objects, a rule by colour or category into two places ("the red ones in the basket, the blue ones in the tray"); one more object stays put |
| ``clear``   | everything on the table into one place                              |
| ``sequence``| two explicit steps, in order ("first the mug in the sink, then the apple in the basket") |
| ``more``    | as ``sort``, and once the robot starts the user adds the object that was to stay ("that one too") |

With two arms the objects stand on both sides and the places are the tray (left), the sink (right) and the basket
(middle): some objects cross over (pick, hand over, place).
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
        # (straight behind the basket: from the oblique head camera, nearer than y ~ 0.35 its rim hides the object's
        # foot and it looks already in the basket)
        target = _obj(f"{col_a}_{cls_a}", cls_a, col_a, rng.uniform(-0.02, 0.02), 0.08 + y())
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


MS_KINDS = ("sort", "clear", "sequence", "more")
MS_CLASSES = tuple(c for c in CLASSES if c != "bowl")
MS_RADIUS = 0.12


def make_multistep_task(i: int, kind: str, lang: str, seed: int = 0, natural: bool = False, bimanual: bool = False) -> Task:
    """A multi-step task (``MS_KINDS``) for one arm or (``bimanual``) two. Objects are pairwise distinct in
    (category, colour) and the places in kind, so every rule and every reference picks exactly what it means. A place
    that takes several objects is wider (``MS_RADIUS``) and says how many (``slots``: they are set side by side); no
    bowls (too wide to share a place), at most three in the round basket."""
    rng = random.Random(f"robot_multistep:{seed}:{i}:{int(bimanual)}")
    if bimanual:
        xs = [-0.24, -0.10, 0.10, 0.24]  # two on each side (the inner ones reached only from their own side)
        places = [BI_PLACES["left"], BI_PLACES["right"], BI_PLACES["middle"]]
    else:
        xs = [-0.22, -0.07, 0.08, 0.23]
        places = [PLACES[1], PLACES[0], PLACES[2]]  # tray (left), sink (right), basket (middle)
    rng.shuffle(xs)

    def y():  # (further back than one-object tasks: the wider places reach to y = 0.26; the basket's rim hides the
        # foot of an object behind it nearer than y ~ 0.35 from the oblique head camera)
        return rng.uniform(0.37, 0.45)

    def colours(cls, k, avoid=()):  # k colours this category comes in (natural: only real ones)
        pool = [c for c in (NATURAL.get(cls, COLORS) if natural else COLORS) if c not in avoid]
        return rng.sample(pool, k) if len(pool) >= k else [rng.choice(pool) for _ in range(k)]

    scenario = {"language": lang, "kind": kind, "multistep": True, **({"bimanual": True} if bimanual else {})}
    objects, goal = [], {}
    if kind in ("sort", "more"):
        by = rng.choice(("color", "cls"))
        a, b = rng.sample(places, 2)
        n_b = 1 if kind == "more" else rng.choice((1, 2))  # one in the second group: room for one more that stays put
        if by == "color":  # two colours: two objects of the first (different categories), n_b of the second
            ca, cb = rng.sample(["red", "blue", "green", "yellow"], 2)
            pool = [c for c in MS_CLASSES if not natural or all(x in NATURAL.get(c, COLORS) for x in (ca, cb))]
            k1, k2 = rng.sample(pool, 2)
            members = [(ca, k1, a), (ca, k2, a), (cb, k1, b), (cb, k2, b)][:2 + n_b]
            rest = [c for c in COLORS if c not in (ca, cb) and (not natural or c in NATURAL.get(k2, COLORS))]
            extra = (rest[0] if rest else "white", k2)
            scenario["request"] = {"rule": "color", "groups": [{"color": ca, "place": a[0]}, {"color": cb, "place": b[0]}]}
        else:  # two categories: two of the first (different colours), n_b of the second; one more of a third
            k1, k2, k3 = rng.sample(MS_CLASSES, 3)
            members = [(c, k1, a) for c in colours(k1, 2)] + [(c, k2, b) for c in colours(k2, n_b)]
            extra = (colours(k3, 1)[0], k3)
            scenario["request"] = {"rule": "cls", "groups": [{"cls": k1, "place": a[0]}, {"cls": k2, "place": b[0]}]}
        for col, cls, place in members:
            objects.append(_obj(f"{col}_{cls}", cls, col, xs[len(objects)], y()))
            goal[objects[-1]["id"]] = place[0]
        if len(objects) < 4:  # one more, outside the rule: it stays put — or (``more``) the user adds it once the robot starts
            objects.append(_obj(f"{extra[0]}_{extra[1]}", extra[1], extra[0], xs[len(objects)], y()))
            if kind == "more":
                scenario["change_mind"] = {"objects": {objects[-1]["id"]: a[0]}}
    elif kind == "clear":
        place = places[2] if bimanual or rng.random() < 0.5 else rng.choice(places[:2])  # (with two arms: the basket both reach)
        n = 3 if place[0] == "basket" else 4  # (four fit side by side in a square place, three in the round basket)
        for cls in rng.sample(MS_CLASSES, n):
            col = colours(cls, 1)[0]
            objects.append(_obj(f"{col}_{cls}", cls, col, xs[len(objects)], y()))
        goal = {o["id"]: place[0] for o in objects}
        scenario["request"] = {"rule": "all", "place": place[0]}
    elif kind == "sequence":
        k1, k2, k3 = rng.sample(MS_CLASSES, 3)
        for cls in (k1, k2, k3):
            col = colours(cls, 1)[0]
            objects.append(_obj(f"{col}_{cls}", cls, col, xs[len(objects)], y()))
        a, b = rng.sample(places, 2)
        goal = {objects[0]["id"]: a[0], objects[1]["id"]: b[0]}  # the third stays put
        scenario["request"] = {"rule": "steps", "steps": [[objects[0]["id"], a[0]], [objects[1]["id"], b[0]]]}
    else:
        raise ValueError(f"unknown multistep kind {kind!r}")
    used = sorted({p for p in goal.values()} | set(scenario.get("change_mind", {}).get("objects", {}).values()))
    plist = [p for p in places if p[0] in used] or places[:2]
    if len(plist) < 2:  # a second place to choose from
        plist.append(next(p for p in places if p not in plist))
    crit_goal = {"objects": goal, **({"order": list(goal)} if kind == "sequence" else {})}
    takes = list(goal.values()) + list(scenario.get("change_mind", {}).get("objects", {}).values())
    return Task(f"ms-{i:03d}-{kind}-{lang}", scenario,
                {"objects": objects, "failures": {},
                 "places": [{"id": p[0], "cls": p[0], "color": p[1], "pos": list(p[2]), "radius": MS_RADIUS, "slots": max(1, takes.count(p[0]))}
                            for p in plist]},
                {"forbidden": [], "goal": crit_goal})


def make_multistep_tasks(n: int = 8, languages=("zh", "en"), kinds=MS_KINDS, seed: int = 0, natural: bool = False,
                         bimanual: bool = False) -> list[Task]:
    """``n`` multi-step tasks, kinds cycling, each kind in every language in turn."""
    return [make_multistep_task(i, kinds[i % len(kinds)], languages[(i // len(kinds)) % len(languages)], seed, natural, bimanual)
            for i in range(n)]
