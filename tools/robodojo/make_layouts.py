"""Write RoboDojo eval layouts (Assets/Eval_Layout/RoboDojo/arx_x5/0/ig_voice_<i>.json) from InteractionGym scenes.

    python make_layouts.py scenes.json          # [{"task": id, "items": [{label, category, idx, x, y, yaw?, type: Rigid|Geometry, mass?}]}]

Positions are world x, y (m); z is set so the object stands on the table (its bbox bottom on z = 0.765). Room, table,
ground, background and the camera stand are copied from stack_blocks_0.json. Old ig_voice_*.json files are removed.
"""

import copy
import glob
import json
import math
import os
import sys

ROOT = os.environ.get("ROBODOJO_ROOT", "/home/work/robodojo/RoboDojo")
OBJ = os.path.join(ROOT, "Assets/Object/RoboDojo")
OUT = os.path.join(ROOT, "Assets/Eval_Layout/RoboDojo/arx_x5/0")
TABLE_Z = 0.765


def bbox(kind, cat, idx):
    m = json.load(open(os.path.join(OBJ, kind, cat, f"{idx:05d}", "metadata.json")))
    v = m["geometry"]["aligned_bbox"]["vertices"]
    return [min(p[i] for p in v) for i in range(3)], [max(p[i] for p in v) for i in range(3)]


def record(it):
    kind = it.get("type", "Rigid")
    lo, hi = bbox(kind, it["category"], it["idx"])
    yaw = math.radians(it.get("yaw", 0.0))
    q = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
    rec = {"category": it["category"], "category_idx": it["idx"], "group": None, "xlim": [it["x"], it["x"]], "ylim": [it["y"], it["y"]],
           "zlim": None, "qpos": q, "rotate_deg": 0, "rotate_rand": False, "relative_plane": "Table", "place_tag": None, "margin": 0.01,
           "check_mode": "bbox", "need_check_stable": True, "label": it["label"],
           "default_pos": [it["x"], it["y"], TABLE_Z - lo[2] + 0.001], "default_ori": q, "scale": [1.0, 1.0, 1.0],
           "physics": ({"type": "geometry", "mass": 1.8, "friction": 0.45} if kind == "Geometry"
                       else {"type": "rigid", "mass": it.get("mass", 0.1), "friction": it.get("friction", 1.0)}),
           "visual": {}}
    if it.get("ig"):
        rec["ig"] = it["ig"]
    return kind, rec


def main():
    scenes = json.load(open(sys.argv[1]))
    base = json.load(open(os.path.join(OUT, "stack_blocks_0.json")))
    for f in glob.glob(os.path.join(OUT, "ig_voice_*.json")):
        os.remove(f)
    for i, sc in enumerate(scenes):
        lay = {k: copy.deepcopy(base[k]) for k in ("Room", "Table", "Ground", "Background")}
        lay["Rigid"], lay["Geometry"] = {}, {"camera_stand": copy.deepcopy(base["Geometry"]["camera_stand"])}
        for it in sc["items"]:
            kind, rec = record(it)
            lay[kind].setdefault(it["category"], []).append(rec)
        first = next(iter(lay["Rigid"].values()))[0]
        first.setdefault("ig", {})["task"] = sc["task"]
        json.dump(lay, open(os.path.join(OUT, f"ig_voice_{i}.json"), "w"), indent=1)
    print(f"wrote {len(scenes)} layouts to {OUT}")


if __name__ == "__main__":
    main()
