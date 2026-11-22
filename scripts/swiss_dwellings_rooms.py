"""Real rooms for ``interaction_gym.acoustics`` from Swiss Dwellings (Standfest et al., CC BY 4.0, zenodo.org/records/7788422).

Reads ``geometries.csv`` (or a leading part of it) and turns rooms of real apartments into ``acoustics.Room`` data:

- the room's polygon (simplified to 5 cm, anticlockwise, moved so the dwelling starts at 0, 0) and its height;
- each wall split where the dataset has a window (``glass_window``) or a door (a closed ``wooden_door``) on it; the
  rest is plastered wall (``plasterboard``, whose low-frequency absorption stands in for the furniture too);
- furnishing by room type, since the dataset has none: rugs and soft furniture in living rooms (``carpet_cotton``
  floor), a carpet and curtains on the windows in bedrooms, tiles everywhere in bathrooms, cabinets on the
  kitchen wall that has the kitchen block (``wooden_lining``);
- spots from the dataset's features: ``kitchen`` (in front of the kitchen block), ``sink``, ``door`` (inside each
  door), ``window`` (inside each window), ``center``; a device spot on a wall without a window (``shelf``) or the
  kitchen counter; all kept 0.3 m inside the walls;
- the other rooms of the apartment as ``outline`` (for the drawing).

    uv run --extra acoustics --with shapely python scripts/swiss_dwellings_rooms.py geometries.csv --out rooms.json \\
        --types LIVING_DINING,KITCHEN,BATHROOM,ROOM --per-type 2

The output is a JSON list of rooms (``Room.from_dict``); use one in an episode with
``--set 'env.acoustics={"room": <one of them>, ...}'`` or ``task.scenario["acoustics"]``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

from shapely import wkt
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient

AREAS = {"LIVING_DINING", "LIVING_ROOM", "ROOM", "BEDROOM", "KITCHEN", "KITCHEN_DINING", "BATHROOM", "OFFICE", "DINING", "CORRIDOR"}
# room type -> (floor, ceiling, wall, window-wall cover, scattering, person height, device height)
FURNISHING = {  # assumptions, tuned so that rooms land on typical furnished RT60s (living ~0.5 s, bedroom ~0.4 s)
    "living": ("carpet_cotton", "plasterboard", "plasterboard", None, 0.4, 1.2, 0.8),
    "bedroom": ("carpet_cotton", "plasterboard", "plasterboard", "curtains_velvet", 0.5, 0.8, 0.6),
    "kitchen": ("linoleum_on_concrete", "plasterboard", "plasterboard", "blinds_half_open", 0.5, 1.6, 0.95),
    "bathroom": ("ceramic_tiles", "plasterboard", "ceramic_tiles", None, 0.3, 1.6, 1.2),
    "corridor": ("linoleum_on_concrete", "plasterboard", "plasterboard", None, 0.3, 1.6, 1.0),
}
KIND = {"LIVING_DINING": "living", "LIVING_ROOM": "living", "DINING": "living", "OFFICE": "living", "ROOM": "bedroom",
        "BEDROOM": "bedroom", "KITCHEN": "kitchen", "KITCHEN_DINING": "kitchen", "BATHROOM": "bathroom", "CORRIDOR": "corridor"}
INSET = 0.3  # spots stay this far inside the walls
NEAR = 0.35  # an opening this close to a wall is on that wall


def read(path: Path, max_apartments: int) -> dict[str, list[dict]]:
    csv.field_size_limit(10 ** 9)
    apts: dict[str, list[dict]] = defaultdict(list)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            a = row["apartment_id"]
            if a not in apts and len(apts) >= max_apartments:
                break
            apts[a].append(row)
    return apts


def poly(geom: str) -> Polygon | None:
    try:
        g = wkt.loads(geom)
    except Exception:
        return None
    if g.geom_type == "MultiPolygon":
        g = max(g.geoms, key=lambda p: p.area)
    return g if g.geom_type == "Polygon" and g.is_valid and g.area > 0 else None


def inside(room: Polygon, p: Point, d: float = INSET) -> Point:
    """``p`` pulled into ``room`` at least ``d`` from its walls (the nearest such point)."""
    core = room.buffer(-d)
    if core.is_empty:
        core = room.buffer(-d / 3)
    if core.contains(p):
        return p
    from shapely.ops import nearest_points

    return nearest_points(core, p)[0]


def split_walls(room: Polygon, openings: list[tuple[str, Polygon]], wall: str, window_cover: str | None):
    """Corners and one material per wall segment, the walls split where an opening is on them."""
    ring = list(room.exterior.coords)[:-1]
    corners, mats = [], []
    for a, b in zip(ring, ring[1:] + ring[:1]):
        edge = LineString([a, b])
        L = edge.length
        cuts = []  # (from, to, material) along the edge
        for kind, op in openings:
            if op.distance(edge) > NEAR:
                continue
            ps = [edge.project(Point(c)) for c in op.exterior.coords]
            lo, hi = max(0.0, min(ps)), min(L, max(ps))
            if hi - lo > 0.3:
                mat = ("glass_window" if window_cover is None else window_cover) if kind == "WINDOW" else "wooden_door"
                cuts.append((lo, hi, mat))
        cuts.sort()
        pos = 0.0
        for lo, hi, mat in cuts:
            if lo < pos:  # overlapping openings: keep the first
                continue
            if lo - pos > 0.05:
                corners.append(edge.interpolate(pos).coords[0]); mats.append(wall)
            corners.append(edge.interpolate(lo).coords[0]); mats.append(mat)
            pos = hi
        if L - pos > 0.05 or not cuts:
            corners.append(edge.interpolate(pos).coords[0]); mats.append(wall)
    return corners, mats


def convert(apt_id: str, rows: list[dict], area_row: dict) -> dict | None:
    room = poly(area_row["geometry"])
    if room is None or room.area < 4:
        return None
    room = orient(room.simplify(0.05, preserve_topology=True), 1.0)  # anticlockwise
    if room.interiors or not room.is_valid:
        room = Polygon(room.exterior)
    kind = KIND[area_row["entity_subtype"]]
    floor, ceiling, wall, cover, scattering, z_person, z_device = FURNISHING[kind]
    height = float(area_row["height"] or 2.6)
    floor_id = area_row["floor_id"]
    same_floor = [r for r in rows if r["floor_id"] == floor_id]
    openings = [(r["entity_subtype"], p) for r in same_floor if r["entity_type"] == "opening"
                and r["entity_subtype"] in ("WINDOW", "DOOR", "ENTRANCE_DOOR") and (p := poly(r["geometry"])) is not None
                and p.distance(room) < NEAR]
    openings = [("WINDOW" if k == "WINDOW" else "DOOR", p) for k, p in openings]
    features = [(r["entity_subtype"], p) for r in same_floor if r["entity_type"] == "feature"
                and (p := poly(r["geometry"])) is not None and room.buffer(0.1).intersects(p)]
    others = [p for r in same_floor if r["entity_type"] == "area" and r["area_id"] != area_row["area_id"]
              and (p := poly(r["geometry"])) is not None]
    # move the dwelling so that it starts at 0, 0
    allp = [room] + others
    x0 = min(p.bounds[0] for p in allp) - 0.2
    y0 = min(p.bounds[1] for p in allp) - 0.2
    sh = lambda c: (round(c[0] - x0, 3), round(c[1] - y0, 3))
    from shapely.affinity import translate

    T = lambda g: translate(g, -x0, -y0)
    room, openings, features, others = T(room), [(k, T(p)) for k, p in openings], [(k, T(p)) for k, p in features], [T(p) for p in others]
    corners, mats = split_walls(room, openings, wall, cover if kind == "bedroom" or kind == "kitchen" else None)
    # cabinets: the wall segments along the kitchen block
    for k, p in features:
        if k == "KITCHEN":
            for i, (a, b) in enumerate(zip(corners, corners[1:] + corners[:1])):
                seg = LineString([a, b])
                along = seg.intersection(p.buffer(0.15)).length  # how much of this wall the block runs along
                if mats[i] == wall and along >= 0.8:
                    mats[i] = "wooden_lining"
    spots = {}

    def put(name, p: Point, z: float):
        q = inside(room, p)
        spots[name] = (round(q.x, 3), round(q.y, 3), z)

    c = room.representative_point() if not room.convex_hull.equals(room) else room.centroid
    put("center", c, z_person)
    for k, p in features:
        if k == "KITCHEN":
            put("kitchen", p.centroid, 1.6)
            put("counter", p.centroid, 0.95)
        elif k in ("SINK", "TOILET", "BATHTUB", "SHOWER") and k.lower() not in spots:
            put(k.lower(), p.centroid, 1.6 if k == "SINK" else 1.1)
    n = defaultdict(int)
    for k, p in sorted(openings, key=lambda kp: kp[1].centroid.x):
        base = "door" if k == "DOOR" else "window"
        put(base + (f"_{n[base] + 1}" if n[base] else ""), p.centroid, 1.6 if k == "DOOR" else 1.4)
        n[base] += 1
    # the device: the kitchen counter, else in front of the longest plain wall
    if "counter" in spots:
        device = "counter"
    else:
        segs = [(LineString([a, b]), m) for (a, b), m in zip(zip(corners, corners[1:] + corners[:1]), mats)]
        plain = [s for s, m in segs if m == wall] or [s for s, _ in segs]
        put("shelf", max(plain, key=lambda s: s.length).interpolate(0.5, normalized=True), z_device)
        device = "shelf"
    user = "center"
    if math.dist(spots[user][:2], spots[device][:2]) < 1.0:  # too close to the device: the farthest spot instead
        user = max((k for k in spots if k != device), key=lambda k: math.dist(spots[k][:2], spots[device][:2]))
    noise = next((k for k in spots if k.startswith("door")), None) or next((k for k in spots if k.startswith("window")), user)
    a = area_row
    return {
        "name": f"sd-{a['entity_subtype'].lower()}-{apt_id[:6]}-{int(float(a['area_id']))}",
        "corners": [sh_ for sh_ in [(round(x, 3), round(y, 3)) for x, y in corners]],
        "height": height, "walls": mats, "floor": floor, "ceiling": ceiling, "scattering": scattering,
        "spots": spots, "device": device, "user": user, "noise": noise,
        "about": f"Swiss Dwellings apartment {apt_id[:8]} (site {a['site_id']}), {a['entity_subtype'].replace('_', ' ').lower()}, "
                 f"{room.area:.0f} m^2; furnished by assumption ({kind})",
        "outline": [[(round(x, 3), round(y, 3)) for x, y in list(p.exterior.coords)[:-1]] for p in others
                    if p.distance(room) < 15],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("csv", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--types", default="LIVING_DINING,KITCHEN,BATHROOM,ROOM")
    ap.add_argument("--per-type", type=int, default=2)
    ap.add_argument("--max-apartments", type=int, default=400)
    ap.add_argument("--min-area", type=float, default=6.0)
    ap.add_argument("--max-area", type=float, default=60.0)
    args = ap.parse_args(argv)
    apts = read(args.csv, args.max_apartments)
    want = args.types.split(",")
    got: dict[str, list[dict]] = defaultdict(list)
    seen_apts = set()
    for apt_id, rows in apts.items():
        for r in rows:
            t = r["entity_subtype"]
            if r["entity_type"] != "area" or t not in want or len(got[t]) >= args.per_type or apt_id in seen_apts and t == "LIVING_DINING":
                continue
            if r.get("unit_usage") != "RESIDENTIAL":
                continue
            p = poly(r["geometry"])
            if p is None or not args.min_area <= p.area <= args.max_area:
                continue
            room = convert(apt_id, rows, r)
            if room is not None and len(room["corners"]) <= 40:
                got[t].append(room)
                seen_apts.add(apt_id)
        if all(len(got[t]) >= args.per_type for t in want):
            break
    rooms = [r for t in want for r in got[t]]
    args.out.write_text(json.dumps(rooms, indent=1))
    for r in rooms:
        print(f"{r['name']:34s} {len(r['corners']):3d} corners  h={r['height']}  spots={list(r['spots'])}")
    print(f"{len(rooms)} rooms -> {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
