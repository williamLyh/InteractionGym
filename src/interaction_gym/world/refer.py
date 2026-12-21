"""What a person looking at the camera picture sees, as data (``view``), and how they refer to an object in it
(``refer``). The user simulator only ever names objects through ``refer`` on the latest ``view``, so a reference is
always resolvable in the picture the agent has (or deliberately ambiguous, when the task says so)."""

from __future__ import annotations

CLS_ZH = {"mug": "杯子", "apple": "苹果", "bowl": "碗", "bottle": "瓶子", "cube": "方块", "sponge": "海绵", "banana": "香蕉",
          "can": "易拉罐", "sink": "水槽", "tray": "托盘", "basket": "篮子", "plate": "盘子", "box": "盒子", "glass": "玻璃杯",
          "car": "小车", "cup": "杯子", "yogurt": "酸奶", "spray": "喷雾罐", "carton": "果汁盒", "teacup": "茶杯"}
COLOR_ZH = {"red": "红色", "blue": "蓝色", "green": "绿色", "yellow": "黄色", "white": "白色", "black": "黑色",
            "orange": "橙色", "purple": "紫色", "grey": "灰色", "brown": "棕色"}


def view(state, raster, min_px: int = 6) -> dict:
    """The visible world: objects with at least ``min_px`` pixels in the segmentation map, left to right in the
    picture (``x``: the mask's centre, 0 = left edge, 1 = right edge), each with its place and whether it is held;
    the places; the gripper (what it holds, the running skill and its hand); with two hands, ``hands``: what each holds."""
    xs: dict[str, list] = {}
    for i, s in enumerate(raster.seg):
        xs.setdefault(raster.ids[s], []).append(i % raster.w)
    spec, objs, gs = state["scene"]["spec"], state["scene"]["objects"], state["scene"]["grippers"]
    by = {g["held"]: h for h, g in gs.items() if g["held"] is not None}  # object -> the hand holding it
    held = next(iter(by), None)
    seen = []
    for oid, o in spec["objects"].items():
        px = xs.get(oid, [])
        if len(px) >= min_px:
            seen.append({"id": oid, "cls": o.cls, "color": o.color, "x": round(sum(px) / len(px) / raster.w, 3), "px": len(px),
                         "in": objs[oid]["in"], "held": oid in by, "home": _home(state, oid),
                         "user_side": objs[oid]["pos"][1] > USER_Y and oid not in by, **({"broken": True} if objs[oid].get("fallen") else {})})
    seen.sort(key=lambda o: o["x"])
    sk = state.get("skill")
    skill = None if sk is None else {"name": sk["name"], "target": sk.get("target"), **({"hand": sk["hand"]} if "hand" in sk else {})}
    return {"objects": seen,
            "places": [{"id": p.id, "cls": p.cls, "color": p.color} for p in spec["places"].values() if len(xs.get(p.id, [])) >= min_px],
            "gripper": {"held": held, "skill": skill}, **({"hands": {h: g["held"] for h, g in gs.items()}} if len(gs) > 1 else {})}


USER_Y = 0.60  # y beyond which a thing is on the person's side of the table (handed over; out of the arms' reach)


def _home(state, oid: str) -> bool:
    """The object stands where it stood when the session began (within 4 cm, on the table, let go)."""
    start, o = (state.get("start") or {}).get(oid), state["scene"]["objects"][oid]
    return start is not None and o["in"] is None and o["pos"][2] < 0.02 and ((o["pos"][0] - start[0]) ** 2 + (o["pos"][1] - start[1]) ** 2) ** 0.5 < 0.04


def _name(o: dict, lang: str, color: bool) -> str:
    if lang == "zh":
        return (COLOR_ZH.get(o["color"], o["color"]) + "的" if color else "") + CLS_ZH.get(o["cls"], o["cls"])
    return (o["color"] + " " if color else "") + o["cls"]


def refer(v: dict, oid: str, lang: str = "en", ambiguous: bool = False) -> str | None:
    """The shortest description that singles ``oid`` out among the visible objects: its category; then its colour
    if that is not enough; then left / right / middle in the picture (or the place it is in). ``ambiguous``: the
    category alone, even when it fits several (the agent is expected to ask). None: the object is not visible."""
    o = next((x for x in v["objects"] if x["id"] == oid), None)
    if o is None:
        place = next((p for p in v.get("places", []) if p["id"] == oid), None)
        if place is None:
            return None
        same = [p for p in v["places"] if p["cls"] == place["cls"]]
        col = len(same) > 1
        return (_name(place, lang, col) if lang == "zh" else "the " + _name(place, lang, col))
    same_cls = [x for x in v["objects"] if _name(x, lang, False) == _name(o, lang, False)]  # by the word said: a mug and a
    # cup are both 杯子
    if ambiguous or len(same_cls) == 1:
        return ("那个" if lang == "zh" else "the ") + _name(o, lang, False)
    same = [x for x in same_cls if x["color"] == o["color"]]
    if len(same) == 1:
        return (_name(o, lang, True) if lang == "zh" else "the " + _name(o, lang, True))
    if o["in"] is not None and sum(x["in"] == o["in"] for x in same) == 1:
        p = o["in"]
        return (f"{CLS_ZH.get(p.split('_')[0], p)}里的那个{_name(o, lang, True)}" if lang == "zh"
                else f"the {_name(o, lang, True)} in the {p.split('_')[0]}")
    k = same.index(o)
    side = "left" if k == 0 else "right" if k == len(same) - 1 else "middle"
    if lang == "zh":
        return {"left": "左边", "right": "右边", "middle": "中间"}[side] + "那个" + _name(o, lang, True)
    return f"the {_name(o, lang, True)} on the {side}" if side != "middle" else f"the {_name(o, lang, True)} in the middle"


def name(v: dict, oid: str, lang: str, task) -> str:
    """``refer`` on the view; for something not visible right now, its colour and category (never its id)."""
    if oid == "@start":
        return "原来的位置" if lang == "zh" else "where it was"
    ref = refer(v, oid, lang)
    if ref is not None:
        return ref
    st = task.initial_state
    o = next((x for x in st.get("objects", []) + st.get("places", []) if x["id"] == oid), {"cls": "thing", "color": ""})
    if lang == "zh":
        return "那个" + (COLOR_ZH.get(o["color"], "") + "的" if o["color"] else "") + CLS_ZH.get(o["cls"], o["cls"])
    return "the " + (o["color"] + " " if o["color"] else "") + o["cls"]


def describe(v: dict, lang: str = "en") -> str:
    """The view in words, left to right (for the user's LLM)."""
    parts = []
    for o in v["objects"]:
        hand = next((h for h, x in v.get("hands", {}).items() if x == o["id"]), None)
        where = ((f" (in the robot's {hand} hand)" if hand else " (held by the robot)") if o["held"] else f" (in the {o['in']})" if o["in"] else "")
        parts.append(f"{o['color']} {o['cls']} [{o['id']}] at x={o['x']}{where}{' (broken)' if o.get('broken') else ''}")
    places = ", ".join(f"{p['color']} {p['cls']} [{p['id']}]" for p in v["places"])
    sk = v["gripper"]["skill"]
    by = f" with its {sk['hand']} hand" if sk and sk.get("hand") and sk["name"] != "handover" else ""
    doing = f"The robot is doing {sk['name']}({sk['target']}){by}." if sk else "The robot is still."
    return f"Visible, left to right: {'; '.join(parts) or 'nothing'}. Places: {places or 'none'}. {doing}"


HAND_ZH = {"left": "左手", "right": "右手"}


def by_hand(g: dict, lang: str) -> str:
    """"用左手" / " with your left hand" for a goal that names a hand; "" otherwise."""
    h = g.get("hand")
    if not h:
        return ""
    return f"用{HAND_ZH.get(h, h)}" if lang == "zh" else f" with your {h} hand"
