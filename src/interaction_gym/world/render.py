"""Rendering the scene: the robot's head camera.

``rasterize`` ray-casts the explicit state into what a renderer conditions on: an RGB image, a depth map and a
segmentation map whose labels are the scene's object / place ids. A ``RenderBackend`` turns those into the frames the
agent sees:

- ``NativeRender``: the rasterized RGB itself (training; deterministic; free).
- ``CosmosTransfer``: a Cosmos-Transfer render server conditioned on depth + segmentation + a prompt fixed per
  episode (docs/WORLDSIM.md §4); each generated chunk is checked against the state (``check_colors``: every visible
  object's colour, inside its mask, is still the colour the state says — what the user calls it) and re-sampled when
  it is not, up to ``retries``.

The segmentation map is also how the world decides what is *visible*: an object with no pixels in it cannot be
referred to by the user (``view``). So words, the state and the picture agree by construction (§4.2).
"""

from __future__ import annotations

import asyncio
import base64
import json
import math
from dataclasses import dataclass, field

from . import png
from .scene import COLORS

TABLE = (0.5, -0.1, 0.65)  # half-width in x, near and far edge in y
TABLE_RGB, FLOOR_RGB, GRIPPER_RGB = (176, 134, 92), (70, 74, 82), (90, 95, 105)
LIGHT = (0.3, -0.5, 1.0)


@dataclass(frozen=True)
class Camera:
    """A pinhole camera: ``pos`` looking at ``look``, ``fov`` degrees across the image width."""

    width: int = 128
    height: int = 96
    pos: tuple[float, float, float] = (0.0, -0.45, 0.60)
    look: tuple[float, float, float] = (0.0, 0.28, 0.0)
    fov: float = 70.0

    def basis(self):
        f = _norm(_sub(self.look, self.pos))
        r = _norm(_cross(f, (0.0, 0.0, 1.0)))
        u = _cross(r, f)
        return f, r, u, (self.width / 2) / math.tan(math.radians(self.fov) / 2)

    def project(self, p) -> tuple[float, float, float]:
        """(u, v, depth) of a world point."""
        f, r, u, foc = self.basis()
        d = _sub(p, self.pos)
        z = max(_dot(d, f), 1e-6)
        return self.width / 2 + foc * _dot(d, r) / z, self.height / 2 - foc * _dot(d, u) / z, z


@dataclass
class Raster:
    """One rasterized view: flat row-major ``rgb`` (3 per pixel), ``depth`` (mm, 0: nothing) and ``seg`` (index into
    ``ids``; 0 is the table / background)."""

    w: int
    h: int
    rgb: list
    depth: list
    seg: list
    ids: list = field(default_factory=lambda: [""])

    def pixels(self) -> dict[str, int]:
        """How many pixels each id covers."""
        n = [0] * len(self.ids)
        for s in self.seg:
            n[s] += 1
        return {self.ids[k]: c for k, c in enumerate(n) if k and c}

    def png(self) -> bytes:
        return png.encode(self.w, self.h, self.rgb)

    def depth_png(self) -> bytes:
        return png.encode(self.w, self.h, self.depth, channels=1, depth=16)

    def seg_png(self) -> bytes:
        return png.encode(self.w, self.h, [min(s, 255) for s in self.seg], channels=1)


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _norm(a):
    n = math.sqrt(_dot(a, a))
    return (a[0] / n, a[1] / n, a[2] / n)


_L = _norm(LIGHT)


def _boxes(state) -> list[tuple[str, tuple, tuple, tuple]]:
    """(id, lo, hi, rgb) of everything that stands on the table: objects, then each gripper and its wrist."""
    out, spec = [], state["spec"]["objects"]
    for k, o in state["objects"].items():
        s, h, (x, y, z) = spec[k].size, spec[k].height, o["pos"]
        if o.get("fallen"):  # a broken / toppled object lies flat
            out.append((k, (x - h / 2, y - s, z), (x + h / 2, y + s, z + s), COLORS[spec[k].color]))
        else:
            out.append((k, (x - s, y - s, z), (x + s, y + s, z + h), COLORS[spec[k].color]))
    for g in state["grippers"].values():
        gx, gy, gz = g["pos"]
        w = 0.035 if g["open"] else 0.022
        out.append(("gripper", (gx - w, gy - 0.012, gz - 0.05), (gx + w, gy + 0.012, gz), GRIPPER_RGB))
        out.append(("gripper", (gx - 0.012, gy - 0.012, gz), (gx + 0.012, gy + 0.012, gz + 0.30), GRIPPER_RGB))
    return out


def _hit_box(o, d, lo, hi):
    """(t, normal) of a ray o + t d entering the box, or None."""
    t0, t1, axis, sign = -1e9, 1e9, 0, 1.0
    for a in range(3):
        if abs(d[a]) < 1e-12:
            if o[a] < lo[a] or o[a] > hi[a]:
                return None
            continue
        ta, tb = (lo[a] - o[a]) / d[a], (hi[a] - o[a]) / d[a]
        s = -1.0
        if ta > tb:
            ta, tb, s = tb, ta, 1.0
        if ta > t0:
            t0, axis, sign = ta, a, s
        t1 = min(t1, tb)
        if t0 > t1:
            return None
    if t1 < 0:
        return None
    n = [0.0, 0.0, 0.0]
    n[axis] = sign
    return t0, n


def _shade(rgb, n):
    k = 0.55 + 0.45 * max(0.0, _dot(n, _L))
    return tuple(min(255, int(c * k)) for c in rgb)


def rasterize(state, cam: Camera = Camera(), cache: dict | None = None) -> Raster:
    """Ray-cast the scene. The table and the places (which never move) are cast once per camera and kept in
    ``cache``; each frame only re-casts the pixels inside the moving boxes' projected rectangles."""
    W, H = cam.width, cam.height
    f, r, u, foc = cam.basis()
    places = state["spec"]["places"]
    key = ("bg", cam, tuple(sorted(places)))
    if cache is not None and key in cache:
        base = cache[key]
    else:
        ids = [""] + list(places)
        rgb, depth, seg, dirs = [], [], [], []
        for v in range(H):
            for x in range(W):
                d = _norm(tuple(f[i] + (x + 0.5 - W / 2) / foc * r[i] - (v + 0.5 - H / 2) / foc * u[i] for i in range(3)))
                dirs.append(d)
                col, dep, sid = FLOOR_RGB, 0, 0
                if d[2] < -1e-9:
                    t = -cam.pos[2] / d[2]
                    px, py = cam.pos[0] + t * d[0], cam.pos[1] + t * d[1]
                    if abs(px) <= TABLE[0] and TABLE[1] <= py <= TABLE[2]:
                        col, dep = _shade(TABLE_RGB, (0, 0, 1)), int(t * 1000)
                        for j, p in enumerate(places.values(), 1):
                            if max(abs(px - p.pos[0]), abs(py - p.pos[1])) <= p.radius:
                                col, sid = _shade(COLORS[p.color], (0, 0, 1)), j
                rgb += col
                depth.append(dep)
                seg.append(sid)
        base = (ids, rgb, depth, seg, dirs)
        if cache is not None:
            cache[key] = base
    ids, rgb, depth, seg, dirs = base[0][:], base[1][:], base[2][:], base[3][:], base[4]
    for bid, lo, hi, col in _boxes(state):
        if bid not in ids:
            ids.append(bid)
        sid = ids.index(bid)
        corners = [cam.project((a, b, c)) for a in (lo[0], hi[0]) for b in (lo[1], hi[1]) for c in (lo[2], hi[2])]
        x0, x1 = max(0, int(min(c[0] for c in corners))), min(W - 1, int(max(c[0] for c in corners)) + 1)
        y0, y1 = max(0, int(min(c[1] for c in corners))), min(H - 1, int(max(c[1] for c in corners)) + 1)
        for v in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                i = v * W + x
                hit = _hit_box(cam.pos, dirs[i], lo, hi)
                if hit is None:
                    continue
                dep = int(hit[0] * 1000)
                if depth[i] and dep >= depth[i]:  # behind what is already there (the table is always further)
                    continue
                depth[i], seg[i] = dep, sid
                rgb[3 * i : 3 * i + 3] = _shade(col, hit[1])
    return Raster(W, H, rgb, depth, seg, ids)


def _hsv(rgb) -> tuple[float, float, float]:
    import colorsys

    return colorsys.rgb_to_hsv(*(c / 255 for c in rgb))


def color_name(rgb) -> str:
    """What a person would call a (mean) colour. Lighting scales brightness, not hue: grey-ish colours are named by
    brightness, the others by the nearest hue of ``COLORS`` (brown is a dark orange and is told apart only when the
    expected colour is brown, see ``same_color``)."""
    h, s, v = _hsv(rgb)
    if s < 0.25:
        return "black" if v < 0.3 else "white" if v > 0.75 else "grey"
    named = {k: _hsv(c)[0] for k, c in COLORS.items() if _hsv(c)[1] >= 0.25 and k != "brown"}
    return min(named, key=lambda k: min(abs(h - named[k]), 1 - abs(h - named[k])))


def same_color(expected: str, rgb) -> bool:
    """Would a person call ``rgb`` by the ``expected`` name: the nearest hue (``color_name``, within 30 degrees of
    it), with brown taken as a dark orange; white / grey / black by saturation and brightness."""
    h, s, v = _hsv(rgb)
    eh, es, ev = _hsv(COLORS[expected])
    if es < 0.25:  # white / grey / black: white in shade is grey, so only black is told apart (by brightness)
        return s < 0.3 and (expected == "black") == (v < 0.3)
    if s < 0.2:
        return False
    if color_name(rgb) == expected:  # (named so, even if the hue is off the reference by more than 30 degrees)
        return True
    if min(abs(h - eh), 1 - abs(h - eh)) * 360 > 30:
        return False
    return color_name(rgb) == ("orange" if expected == "brown" else expected)


def check_colors(frame_png: bytes, raster: Raster, state, min_px: int = 8) -> dict:
    """Does a generated frame still show every visible object — and every place — in its own colour? Each one's mean
    colour over the interior of its mask (pixels whose four neighbours are the same: edges blend into the background)
    must have the hue of the colour the state says (``same_color``), or within 20 degrees of the hue the state's own render
    shows there (``_near_hue``; one in shadow, darker than ``DARK``, is not judged;
    a place may also read as ``PLACE_ALSO``); a place that turns into another kind changes
    colour too (a blue tray drawn as a steel sink or a wicker basket). The frame must be at the raster's size (the
    render server returns frames at the size it was asked for)."""
    w, h, px = png.decode(frame_png)
    if (w, h) != (raster.w, raster.h):
        return {"ok": False, "reason": f"frame is {w}x{h}, expected {raster.w}x{raster.h}"}
    spec, sums, seg = {**state["spec"]["places"], **state["spec"]["objects"]}, {}, raster.seg
    for i, sid in enumerate(seg):
        oid = raster.ids[sid]
        x, y = i % w, i // w
        if oid not in spec or x in (0, w - 1) or y in (0, h - 1) or not seg[i - 1] == seg[i + 1] == seg[i - w] == seg[i + w] == sid:
            continue
        acc = sums.setdefault(oid, [0, 0, 0, 0, 0, 0, 0])
        for c in range(3):
            acc[c] += px[i][c]
            acc[4 + c] += raster.rgb[3 * i + c]  # (the state's own render there: what the object looks like now)
        acc[3] += 1
    out, places = {}, {}
    min_px = max(min_px, w * h // 4000)  # (a sliver left beside an arm is mostly edge and shadow: not judged)
    for oid, (r_, g, b, n, *own) in sums.items():
        if n >= min_px:
            mean = (r_ / n, g / n, b / n)
            ref = tuple(x / n for x in own)
            place = oid in state["spec"]["places"]
            if _hsv(mean)[2] < DARK:  # in an arm's shadow: too dark to tell a colour (``ok`` None, not a failure)
                ok = None
            else:
                ok = (same_color(spec[oid].color, mean) or (place and color_name(mean) in PLACE_ALSO.get(spec[oid].color, ()))
                      or _near_hue(mean, ref))
            (places if place else out)[oid] = {"expected": spec[oid].color, "seen": color_name(mean), "ok": ok}
    return {"ok": all(v["ok"] is not False for v in (out | places).values()), "objects": out, **({"places": places} if places else {})}


def interior(raster: Raster, ids) -> dict[str, list[int]]:
    """Each of ``ids``' interior pixels in ``raster`` (its four neighbours are the same: edges blend)."""
    w, seg, out = raster.w, raster.seg, {}
    for i, sid in enumerate(seg):
        oid = raster.ids[sid]
        if oid in ids and 0 < i % w < w - 1 and w <= i < len(seg) - w and seg[i - 1] == seg[i + 1] == seg[i - w] == seg[i + w] == sid:
            out.setdefault(oid, []).append(i)
    return out


GHOST_SKIP = ("brown", "orange", "yellow", "red", "white")  # colours a wooden table may itself read as


def check_ghosts(frame_png: bytes, raster: Raster, state, origin: dict[str, list[int]], min_px: int = 8) -> dict:
    """Is an object that has moved away still drawn where it started (a generator holding on to its first frames)?
    ``origin``: each object's interior pixels in the episode's first frame. Over those that now show the table in the
    state, the generated frame's mean colour must not be the object's own (objects whose colour the wood could take
    are not judged)."""
    w, h, px = png.decode(frame_png)
    if (w, h) != (raster.w, raster.h):
        return {}
    spec, out = state["spec"]["objects"], {}
    for oid, pix in origin.items():
        if spec[oid].color in GHOST_SKIP:
            continue
        free = [i for i in pix if raster.ids[raster.seg[i]] == ""]
        if len(free) < max(min_px, len(pix) // 2):  # still (mostly) there, or covered by something else
            continue
        mean = tuple(sum(px[i][c] for i in free) / len(free) for c in range(3))
        if _hsv(mean)[2] >= DARK and same_color(spec[oid].color, mean):
            out[oid] = {"seen": color_name(mean), "px": len(free)}
    return out


def _near_hue(a, b, deg: float = 20.0) -> bool:
    """Both coloured, and within ``deg`` of each other's hue: the generated object keeps the hue the state's own
    render gives it there (an amber can a few degrees yellower is the same can; a name boundary between them is not)."""
    ha, sa, va = _hsv(a)
    hb, sb, vb = _hsv(b)
    return sa >= 0.25 and sb >= 0.25 and min(abs(ha - hb), 1 - abs(ha - hb)) * 360 <= deg


DARK = 0.18  # a mean brightness below this is a shadow, not a colour
PLACE_ALSO = {"grey": ("black",), "brown": ("red",)}  # a steel sink in shade reads black, a wicker basket in warm light red


LOOK = {  # how each category looks (the colour comes from the task)
    "mug": "ceramic coffee mug with a handle", "apple": "apple", "bowl": "ceramic bowl", "bottle": "plastic bottle with a cap",
    "cube": "wooden toy block", "can": "aluminium drink can", "sink": "square metal sink basin set into the table",
    "tray": "flat plastic tray"}


def _a(word: str) -> str:
    return ("An " if word[0] in "aeiou" else "A ") + word


def _where(pos) -> str:
    x, y = pos[0], pos[1]
    side = "left" if x < -0.08 else "right" if x > 0.08 else "centre"
    depth = "far" if y > 0.38 else "near" if y < 0.22 else "middle"
    return f"{depth} {side} of the table"


FRANKA = {
    "description": "A Franka Emika Panda robot arm: seven glossy white cast-aluminium links joined by black rotary joints with "
                   "small dark joint caps, a dark grey base, and at its end a white parallel-jaw hand with two black rubber-padded "
                   "fingers.",
    "appearance_details": "Smooth rounded white covers with a soft sheen, thin black seams between the links, a small blue "
                          "status light ring at the wrist; slight scuffs on the fingers.",
    "location": "Standing at the far edge of the table, its arm reaching forward over the table top toward the camera",
    "relative_size": "Large within frame", "orientation": "Facing the camera, hand pointing down at the table",
    "number_of_subjects": 1, "number_of_arms": 1, "number_of_legs": 0}
FRANKAS = {  # the two-armed robot (mjview.TWO_ARMS), seen from its head between the arms
    "description": "Two Franka Emika Panda robot arms mounted side by side at the near corners of the table, each with seven glossy "
                   "white cast-aluminium links joined by black rotary joints and a white parallel-jaw hand with two black "
                   "rubber-padded fingers.",
    "appearance_details": "Smooth rounded white covers with a soft sheen, thin black seams between the links, a small blue "
                          "status light ring at each wrist.",
    "location": "Rising from the bottom left and bottom right corners of the frame, reaching forward over the table top",
    "relative_size": "Large within frame", "orientation": "Seen from behind and above, hands pointing down at the table",
    "number_of_subjects": 2, "number_of_arms": 2, "number_of_legs": 0}
LOOK_MJ = {  # the lathed shapes of world.mjview
    "mug": "glossy ceramic coffee mug with a rounded handle", "apple": "fresh apple with a short brown stem",
    "bowl": "glazed ceramic bowl", "bottle": "plastic bottle with a narrow neck and a white screw cap",
    "cube": "solid-coloured plastic toy block", "can": "aluminium drink can", "glass": "clear drinking glass"}
PLACE_LOOK = {"sink": "square brushed stainless-steel sink basin set into the table top",
              "tray": "flat plastic serving tray with a low rim", "basket": "round, deep woven wicker basket with tall sides and a light woven wicker bottom"}


def _franka_prompt(state, setting: str) -> str:
    """For ``geometry: mujoco``: the arm as it is drawn (a Franka Panda; two from the robot's head, for a two-armed
    robot), each object by its look and colour — never by
    its place, which changes as the robot works (a caption saying "on the left" re-binds colours when it moves) —
    look-alikes counted; each place by its look and where it is (places never move; without it a segmentation control,
    flat regions in arbitrary colours, left Cosmos to guess which region is the tray and which the basket, and it
    swapped them); and a rich room around the table (the control is black there; the caption fills it)."""
    spec = state["spec"]
    groups: dict = {}
    for o in spec["objects"].values():
        what = "clear drinking glass" if o.cls == "glass" else f"{o.color} {LOOK_MJ.get(o.cls, o.cls)}"
        groups[what] = groups.get(what, 0) + 1
    two = len(state.get("grippers", {})) > 1
    subjects = [FRANKAS if two else FRANKA]
    for what, n in groups.items():
        subjects.append({"description": (_a(what) if n == 1 else f"{n} identical {what}s") + ", standing upright on the table.",
                         "appearance_details": "Its colour stays the same in every frame, also while the robot holds it.",
                         "relative_size": "Small within frame", "number_of_subjects": n})
    for p in spec["places"].values():  # (places never move: where each one is binds its look to its region)
        look = PLACE_LOOK.get(p.cls, p.cls)
        subjects.append({"description": _a(f"{p.color} {look}." if p.cls != "sink" else f"{look}."),
                         "location": f"On the {_where(p.pos)}; it stays there in every frame",
                         "relative_size": "Medium within frame", "number_of_subjects": 1})
    colours = sorted({o.color for o in spec["objects"].values()} | {"white", "warm oak"})
    caption = {
        "subjects": subjects,
        "background_setting": (f"A bright, tidy {setting} with a warm oak work table in the foreground. {'Beyond the table' if two else 'Behind the robot'}: pale "
                               "sage-green shaker cabinets with brass knobs, a white subway-tile backsplash, open oak shelves "
                               "holding neat rows of glass jars and white ceramic plates, a potted basil plant on the counter and a "
                               "large window on the left letting in daylight."),
        "lighting": {"conditions": "Soft natural daylight mixed with warm ceiling light", "direction": "From the upper left",
                     "shadows": "Soft, short shadows beneath the objects and the robot's hand",
                     "illumination_effect": "Even and calm; the white robot covers catch gentle highlights"},
        "aesthetics": {"composition": "The robot arm and the objects on the table are the focus; the kitchen recedes behind them",
                       "color_scheme": ", ".join(colours), "mood_atmosphere": "Calm, domestic, everyday"},
        "cinematography": {"framing": "Medium shot of the table top and the robot" if not two else "The table top between the robot's two arms",
                           "camera_angle": "Slight high angle across the table, facing the robot" if not two else
                           "The robot's own head view: high angle from behind and above its arms, looking down at the table",
                           "depth_of_field": "Moderate", "focus": f"Sharp focus on the robot {'hands' if two else 'hand'} and the objects on the table",
                           "lens_focal_length": "Standard 35mm equivalent", "camera_motion": "Static"},
        "style_medium": "Live-action video",
        "artistic_style": "Cinematic realistic, natural colours",
    }
    return json.dumps(caption)


def scene_prompt(state, setting: str = "a kitchen") -> str:
    """The episode's fixed text prompt for a generative renderer: a structured caption (the schema of Cosmos
    Sim-Transfer's example prompts) naming every object's category, colour and place on the table, so that what the
    user may say ("the red mug on the left") is what the frames must show. With the MuJoCo geometry (a Franka arm,
    lathed objects), ``_franka_prompt``."""
    if state.get("geometry") == "mujoco":
        return _franka_prompt(state, setting)
    spec = state["spec"]
    subjects = [{"description": "A robot arm seen from its own head camera: a slim light grey metal wrist coming down from the top "
                 "of the frame, ending in a grey two-finger parallel gripper.", "location": "Top centre, reaching down toward the table",
                 "relative_size": "Medium within frame", "number_of_subjects": 1}]
    for o in spec["objects"].values():
        subjects.append({"description": _a(f"{o.color} {LOOK.get(o.cls, o.cls)}."), "location": _where(o.pos),
                         "relative_size": "Small within frame", "number_of_subjects": 1})
    for p in spec["places"].values():
        subjects.append({"description": _a(f"{p.color} {LOOK.get(p.cls, p.cls)}."), "location": _where(p.pos),
                         "relative_size": "Medium within frame", "number_of_subjects": 1})
    caption = {
        "subjects": subjects,
        "background_setting": f"A light wooden table in {setting}; plain grey walls behind it, out of focus.",
        "lighting": {"conditions": "Soft, even indoor daylight", "direction": "From above and slightly in front",
                     "shadows": "Soft short shadows beneath the objects"},
        "aesthetics": {"composition": "Static high-angle view over the table top, objects spread across it",
                       "color_scheme": ", ".join(sorted({o.color for o in spec["objects"].values()} | {"light wood"}))},
        "cinematography": {"framing": "Wide shot of the table top", "camera_angle": "High angle looking down at the table",
                           "depth_of_field": "Deep", "focus": "Sharp focus on the whole table", "lens_focal_length": "Wide 24mm equivalent"},
        "style_medium": "Live-action video",
        "artistic_style": "Realistic",
    }
    return json.dumps(caption)


# ---------------------------------------------------------------- backends


class RenderBackend:
    """Turns rasters into the frames the agent sees. ``open`` per episode (its result lives in the node's state, so it
    must be plain data), ``render`` per chunk (the chunk's rasters → one PNG per raster), ``close`` at the end.
    ``forkable``: whether an episode may be forked mid-way (a generative session holds a cache it cannot copy)."""

    name = "render"
    forkable = True

    async def open(self, state, seed: int) -> dict:
        return {}

    async def render(self, session: dict, rasters: list[Raster], state) -> tuple[list[bytes], dict]:
        """(frames, info): info is recorded with the frame (``VideoFrame.view["render"]``)."""
        raise NotImplementedError

    async def close(self, session: dict) -> None:
        pass

    def describe(self) -> dict:
        return {"name": self.name}


class NativeRender(RenderBackend):
    name = "native"

    async def render(self, session, rasters, state):
        return [r.png() for r in rasters], {}


def _b64(b: bytes) -> str:
    return base64.b64encode(b).decode()


class CosmosTransfer(RenderBackend):
    """Client of a Cosmos-Transfer render server (``tools/cosmos_render_server.py``; JSON over HTTP):

    - ``POST {url}/sessions`` ``{prompt, seed, width, height}`` → ``{session}``
    - ``POST {url}/sessions/{id}/chunk`` ``{depth: [png16 b64], seg: [png8 b64], rgb: [png b64], seed}`` →
      ``{frames: [png b64 at width x height], compute_ms}``
    - ``DELETE {url}/sessions/{id}``

    Each chunk's frames are checked (``check_colors``, and ``check_ghosts``: an object still drawn where it started
    after it moved away); a failing chunk is asked for again with a new seed up to
    ``retries`` times, then kept and flagged (``info["check"]["ok"]`` false)."""

    name = "cosmos_transfer"
    forkable = False

    def __init__(self, url: str, retries: int = 2, timeout: float = 120.0, setting: str = "a kitchen", check: bool = True):
        self.url, self.retries, self.timeout, self.setting, self.check = url.rstrip("/"), retries, timeout, setting, check

    def _post(self, path: str, body: dict | None, method: str = "POST") -> dict:
        import urllib.request

        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.url + path, data=data, method=method, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            text = resp.read().decode()
        return json.loads(text) if text else {}

    async def open(self, state, seed):
        cam = state["camera"]
        body = {"prompt": scene_prompt(state, self.setting), "seed": seed, "width": cam["width"], "height": cam["height"]}
        out = await asyncio.to_thread(self._post, "/sessions", body)
        return {"id": out["session"], "seed": seed, "chunks": 0}

    async def render(self, session, rasters, state):
        info = {"tries": 0, "compute_ms": 0}
        body = {"depth": [_b64(r.depth_png()) for r in rasters], "seg": [_b64(r.seg_png()) for r in rasters],
                "rgb": [_b64(r.png()) for r in rasters]}
        if "t" in state:  # each frame's simulated time (the last one is the chunk's), for the server's saved frames
            body["t_ms"] = [state["t"] - (len(rasters) - 1 - k) * state.get("tick_ms", 0) for k in range(len(rasters))]
        frames, check = [], None
        for k in range(self.retries + 1):
            out = await asyncio.to_thread(self._post, f"/sessions/{session['id']}/chunk",
                                          {**body, "seed": session["seed"] * 1000 + session["chunks"] * 10 + k, "retry": k})
            frames = [base64.b64decode(x) for x in out["frames"]]
            info["tries"] += 1
            info["compute_ms"] += int(out.get("compute_ms", 0))
            if not self.check:
                break
            check = check_colors(frames[-1], rasters[-1], state)
            if "origin" not in session:  # where each object stood at the start (for ghosts once it has moved)
                session["origin"] = interior(rasters[0], set(state["spec"]["objects"]))
            ghosts = check_ghosts(frames[-1], rasters[-1], state, session["origin"])
            if ghosts:
                check = {**check, "ok": False, "ghosts": ghosts}
            if check["ok"]:
                break
        session["chunks"] += 1
        if check is not None:
            info["check"] = check
        return frames, info

    async def close(self, session):
        if session.get("id"):
            try:
                await asyncio.to_thread(self._post, f"/sessions/{session['id']}", None, "DELETE")
            except Exception:  # noqa: BLE001 — the server drops idle sessions itself
                pass

    def describe(self):
        return {"name": self.name, "url": self.url, "retries": self.retries, "check": "colors" if self.check else None}
