"""The scene's geometry in MuJoCo, for the camera (docs/WORLDSIM.md §7): the explicit kinematic state stays the truth;
MuJoCo only gives it a body. A Franka Panda arm (MuJoCo Menagerie, Apache-2.0) is posed each frame by inverse
kinematics so that its fingertips are where the state's gripper is, fingers open or closed as the state says; objects
are lathed meshes of their category (an apple, a mug with a handle, a bottle with a neck and a cap, a bowl, a can, a
glass) at the state's size, height and colour; the sink is a basin sunk into the table, the tray a rimmed plate, the basket a deep
round ring of woven slats.

``MjView.raster(scene, camera)`` returns the same ``Raster`` as ``render.rasterize`` (RGB, depth in mm with 0 for
the void, segmentation labels), so the user's view, the colour check and the renderers run unchanged. Labels: ``""``
the table, the places and objects by id, ``gripper`` the hand and fingers, ``arm:<link>`` each arm link (its own
colour in a segmentation control, as the robot's parts are in Sim-Transfer's examples).

``arms``: where the arms stand, by hand name (the state's ``grippers``): one arm across the table facing the camera
(``ONE_ARM``), or two side by side at the near edge facing away, the camera between them (``TWO_ARMS``; both arms
share the labels). A hand the state turns sideways (``tilt``, a handover's receiving grasp) points toward the middle.

Needs ``mujoco`` and the Menagerie ``franka_emika_panda`` directory (``IG_FRANKA_DIR``). Headless: ``MUJOCO_GL=egl``
on a GPU node, ``osmesa`` on a CPU.
"""

from __future__ import annotations

import math
import os
import warnings
from dataclasses import dataclass

from .render import TABLE, Camera, Raster
from .scene import ARM, COLORS

BASE = (0.0, 0.62, 0.0)  # the arm's base: the far edge of the table, facing the camera
ONE_ARM = {ARM: (BASE, -90.0)}  # hand -> (base, yaw in degrees: the arm's forward x turned toward -y)
TWO_ARMS = {"left": ((-0.42, -0.10, 0.0), 90.0), "right": ((0.42, -0.10, 0.0), 90.0)}  # the near corners, facing +y
HOME = (0.0, 0.42, 0.40)  # a rest point for this layout: above the table, near the base (the scene's ``home``)
CAMERA = {"pos": (0.0, -0.52, 0.62), "look": (0.0, 0.36, 0.12), "fov": 60.0}  # facing the arm across the table
TCP = 0.1034  # the fingertips' centre, along the hand's z axis (m)
GRIP_DEPTH = 0.03  # the fingertips close this far below the state's gripper point (the object's top)
ARM_LINKS = ("link0", "link1", "link2", "link3", "link4", "link5", "link6", "link7")
HAND = ("hand", "left_finger", "right_finger")
HOME_Q = (0.0, -0.3, 0.0, -2.2, 0.0, 1.9, 0.785)
STEM, PLACE_RGB = (0.35, 0.25, 0.12), {"sink": (0.62, 0.64, 0.66), "tray": None, "basket": None}
_RENDERERS: list = []  # every Renderer made, kept for the process: one of a dropped MjView, collected in the middle of
# another's render, closes its GL context there and the segmentation pass reads back colours (seen with several in one process)
FLOOR = {"tray": 0.008, "basket": 0.008, "sink": 0.0055}  # the top of each place's bottom: an object put in it stands there
BASKET_H = 0.08  # a basket's walls: tall and round (a tray is square with a 2 cm rim): they differ in shape, not only colour


ROOM_RGB = {"floor": (196, 188, 174), "wall": (238, 235, 226), "splash": (246, 246, 242), "sage": (160, 182, 156),
            "oak": (176, 132, 88), "brass": (196, 160, 80), "window": (222, 236, 248), "frame": (245, 245, 240),
            "plate": (250, 250, 248), "jar": (200, 214, 206), "basil": (70, 130, 60), "pot": (180, 100, 70)}


def _room(far: float) -> str:
    """The kitchen the caption describes, roughly, around the work table (its top at z = 0): a tiled floor, a wall
    beyond the table with a counter on pale sage-green cabinets, a white tiled backsplash, open oak shelves with plates
    and jars, upper cabinets, a basil plant, and a large window on the left. A blurred control carries its colours
    and layout into the generated picture (a void there came out as a grey void); in a segmentation control it is one
    region (``room``)."""
    c = ROOM_RGB
    y = far + 0.55  # the counter's front
    g = [("box", (2.4, 2.4, 0.01), (0, 0.6, -0.77), c["floor"]),
         ("box", (2.4, 0.02, 1.3), (0, y + 0.62, 0.5), c["wall"]),  # the back wall
         ("box", (0.02, 2.4, 1.3), (-1.6, 0.6, 0.5), c["wall"]),  # the left wall ...
         ("box", (0.01, 0.55, 0.42), (-1.58, 0.75, 0.62), c["frame"]), ("box", (0.012, 0.5, 0.38), (-1.575, 0.75, 0.62), c["window"]),
         ("box", (0.02, 2.4, 1.3), (1.6, 0.6, 0.5), c["wall"]),
         ("box", (1.5, 0.3, 0.42), (0, y + 0.3, -0.35), c["sage"]),  # base cabinets, the counter on them
         ("box", (1.52, 0.31, 0.02), (0, y + 0.3, 0.09), c["oak"]),
         ("box", (1.5, 0.01, 0.3), (0, y + 0.6, 0.41), c["splash"]),
         ("box", (0.6, 0.17, 0.32), (-0.85, y + 0.43, 1.05), c["sage"]), ("box", (0.6, 0.17, 0.32), (0.85, y + 0.43, 1.05), c["sage"]),
         ("box", (0.24, 0.13, 0.012), (0, y + 0.47, 0.8), c["oak"]), ("box", (0.24, 0.13, 0.012), (0, y + 0.47, 1.05), c["oak"])]
    for k in range(-5, 6):  # brass knobs on the base cabinets
        g.append(("sphere", (0.012,), (k * 0.27, y - 0.005, -0.08), c["brass"]))
    for k in range(4):  # plates and jars on the shelves
        g.append(("cylinder", (0.05, 0.006), (-0.15 + k * 0.1, y + 0.47, 0.818), c["plate"]))
        g.append(("cylinder", (0.03, 0.05), (-0.15 + k * 0.1, y + 0.47, 1.112), c["jar"]))
    g += [("cylinder", (0.07, 0.07), (0.9, y + 0.35, 0.18), c["pot"]), ("sphere", (0.13,), (0.9, y + 0.35, 0.33), c["basil"])]
    geoms = "".join(f'<geom type="{t}" size="{" ".join(str(v) for v in size)}" pos="{p[0]} {p[1]:.3f} {p[2]}" rgba="{_rgb(col)}" '
                    f'material="room" contype="0" conaffinity="0"/>' for t, size, p, col in g)
    return f'<body name="room">{geoms}</body>'


def _lathe(profile: list[tuple[float, float]], n: int = 28, closed_bottom: bool = True) -> tuple[list[float], list[int]]:
    """A surface of revolution about z: ``profile`` is (radius, z) from the bottom centre up and around (inner walls
    come back down for hollow shapes)."""
    verts, faces = [], []
    for r, z in profile:
        for k in range(n):
            a = 2 * math.pi * k / n
            verts += [r * math.cos(a), r * math.sin(a), z]
    rings = len(profile)
    for i in range(rings - 1):
        for k in range(n):
            a, b = i * n + k, i * n + (k + 1) % n
            c, d = a + n, b + n
            faces += [a, b, d, a, d, c]
    if closed_bottom:
        verts += [0.0, 0.0, profile[0][1]]
        centre = len(verts) // 3 - 1
        for k in range(n):
            faces += [centre, (k + 1) % n, k]
    return verts, faces


def _shape(cls: str, size: float, h: float) -> list[tuple]:
    """Profiles (lathed meshes) and extra geoms of a category, scaled to the state's half-width and height.
    Returns [("mesh", profile, rgb_key) | ("capsule"/"box"/"sphere", fromto/size..., rgb_key)]."""
    r = size
    if cls == "apple":
        rr = h / 2
        prof = [(0.0, 0.004)] + [(rr * math.sin(math.pi * k / 10) * (1.0 - 0.12 * math.cos(math.pi * k / 10) ** 8), rr - rr * math.cos(math.pi * k / 10))
                                 for k in range(1, 10)] + [(0.004, h - 0.006)]
        return [("mesh", prof, "body"), ("capsule", (0, 0, h - 0.008, 0.004, 0, h + 0.012), 0.003, "stem")]
    if cls == "mug":
        rr, t = r * 0.85, 0.005
        prof = [(rr, 0.0), (rr, h), (rr - t, h), (rr - t, 0.008), (0.0, 0.008)]
        handle = [("capsule", (rr - 0.002, 0, h * 0.78, rr + 0.03, 0, h * 0.70), 0.007, "body"),
                  ("capsule", (rr + 0.03, 0, h * 0.70, rr + 0.03, 0, h * 0.32), 0.007, "body"),
                  ("capsule", (rr + 0.03, 0, h * 0.32, rr - 0.002, 0, h * 0.24), 0.007, "body")]
        return [("mesh", prof, "body")] + handle
    if cls == "bowl":
        rr, t = r * 1.6, 0.005
        out = [(rr * 0.45, 0.0)] + [(rr * (0.45 + 0.55 * math.sin(math.pi / 2 * k / 6)), h * (1 - math.cos(math.pi / 2 * k / 6))) for k in range(1, 7)]
        inner = [(x - t, z) for x, z in reversed(out[1:])] + [(0.0, t)]
        return [("mesh", out + inner, "body")]
    if cls == "bottle":
        rr = r * 0.75
        prof = [(rr, 0.0), (rr, h * 0.62), (rr * 0.8, h * 0.72), (rr * 0.38, h * 0.82), (rr * 0.38, h * 0.9), (0.0, h * 0.9)]
        cap = [(rr * 0.42, h * 0.9), (rr * 0.42, h), (0.0, h)]
        return [("mesh", prof, "body"), ("mesh", cap, "cap")]
    if cls == "can":
        rr = r * 0.8
        prof = [(rr * 0.9, 0.0), (rr, 0.006), (rr, h - 0.008), (rr * 0.88, h), (0.0, h)]
        return [("mesh", prof, "body")]
    if cls == "glass":
        rr, t = r * 0.7, 0.003
        prof = [(rr * 0.85, 0.0), (rr, h), (rr - t, h), (rr * 0.85 - t, 0.006), (0.0, 0.006)]
        return [("mesh", prof, "body")]
    return [("box", (r, r, h / 2), "body")]  # a cube / block


def _rgb(c, a: float = 1.0) -> str:
    return " ".join(f"{x / 255 if max(c) > 1 else x:.3f}" for x in c) + f" {a}"


@dataclass(frozen=True)
class _Arm:
    qadr: list  # qpos addresses of joint1..7
    finger_qadr: list
    hand_body: int
    jnt_range: object
    dofs: list  # dof addresses of joint1..7 (the Jacobian's columns)


@dataclass(frozen=True)
class _Model:
    model: object
    labels: list  # Raster ids
    geom_label: object  # numpy int array: geom id -> label index (0: table / unlabelled)
    obj_body: dict  # object id -> mocap index
    arms: dict  # hand -> _Arm
    geom_arm: object = None  # numpy int array: geom id -> the arm it belongs to (index in ``arms``; -1: none)
    geom_link: object = None  # numpy bool array: the geom is an arm link's (not the hand's or a finger's)
    geom_obj: dict = None  # geom id -> object id


class MjView:
    """See the module docstring. ``franka_dir``: the Menagerie ``franka_emika_panda`` directory."""

    name = "mujoco"

    def __init__(self, franka_dir: str | None = None, base=BASE, arms: dict | None = None, room: bool = True):
        import mujoco  # noqa: F401  (fail early)

        self.franka_dir = franka_dir or os.environ.get("IG_FRANKA_DIR", "")
        if not os.path.exists(os.path.join(self.franka_dir, "panda.xml")):
            raise FileNotFoundError(f"no panda.xml in {self.franka_dir!r}: set IG_FRANKA_DIR to Menagerie's franka_emika_panda")
        self.arms = dict(arms) if arms else {ARM: (tuple(base), ONE_ARM[ARM][1])}
        self.room = room  # the kitchen around the table (``_room``)
        self._models: dict = {}
        self._renderers: dict = {}

    # ---- the model

    def _xml(self, spec, cam: Camera) -> str:
        f, r, u, foc = cam.basis()
        fovy = math.degrees(2 * math.atan((cam.height / 2) / foc))
        assets, bodies = [], []
        for k, o in spec["objects"].items():
            rgb = COLORS[o.color]
            parts = []
            for j, g in enumerate(_shape(o.cls, o.size, o.height)):
                col = {"body": rgb, "cap": (235, 235, 235) if o.color != "white" else (60, 60, 60), "stem": STEM}[g[-1]]
                if g[0] == "mesh":
                    v, fa = _lathe(g[1])
                    assets.append(f'<mesh name="m_{k}_{j}" inertia="shell" vertex="{" ".join(f"{x:.5f}" for x in v)}" face="{" ".join(map(str, fa))}"/>')
                    parts.append(f'<geom type="mesh" mesh="m_{k}_{j}" rgba="{_rgb(col)}" material="plastic" contype="0" conaffinity="1"/>')
                elif g[0] == "capsule":
                    parts.append(f'<geom type="capsule" fromto="{" ".join(f"{x:.4f}" for x in g[1])}" size="{g[2]}" rgba="{_rgb(col)}" contype="0" conaffinity="1"/>')
                else:
                    sx, sy, sz = g[1]
                    parts.append(f'<geom type="box" size="{sx} {sy} {sz}" pos="0 0 {sz}" rgba="{_rgb(col)}" material="wood" contype="0" conaffinity="1"/>')
            bodies.append(f'<body name="obj:{k}" mocap="true" pos="{o.pos[0]} {o.pos[1]} {o.pos[2]}">{"".join(parts)}</body>')
        for k, p in spec["places"].items():
            rgb, R = COLORS[p.color], p.radius
            if p.cls == "sink":  # a basin sunk into the table: a dark bottom, four walls, a rim
                d, t = 0.06, 0.008
                geoms = [f'<geom type="box" size="{R} {R} 0.002" pos="0 0 {-d}" rgba="0.35 0.36 0.38 1" material="metal"/>']
                for sx, sy, px, py in ((R, t, 0, R - t), (R, t, 0, -R + t), (t, R, R - t, 0), (t, R, -R + t, 0)):
                    geoms.append(f'<geom type="box" size="{sx} {sy} {d / 2}" pos="{px} {py} {-d / 2}" rgba="{_rgb(rgb)}" material="metal"/>')
                geoms.append(f'<geom type="box" size="{R + 0.012} {R + 0.012} 0.0015" pos="0 0 0.0015" rgba="{_rgb(rgb)}" material="metal"/>')
                geoms.append(f'<geom type="box" size="{R - 2 * t} {R - 2 * t} 0.002" pos="0 0 0.0035" rgba="0.30 0.31 0.33 1" material="metal"/>')
            elif p.cls == "basket":  # a round, deep woven basket: a ring of slats in two shades, checkered like a weave
                n, rows, hb, t = 24, 4, BASKET_H / 4, 0.007
                dark = tuple(c * 0.62 for c in rgb)
                light = tuple(min(255.0, c * 1.25) for c in rgb)  # (the bottom: light wicker, not a dark fill Cosmos takes for soil)
                rr = R * 0.95
                half = rr * math.sin(math.pi / n) + 0.002
                geoms = [f'<geom type="cylinder" size="{rr} 0.004" pos="0 0 0.004" rgba="{_rgb(light)}" material="wood"/>']
                for m in range(n):
                    a = 2 * math.pi * m / n
                    q = f"{math.cos(a / 2)} 0 0 {math.sin(a / 2)}"
                    for b in range(rows):
                        col = rgb if (m + b) % 2 == 0 else dark
                        geoms.append(f'<geom type="box" size="{t} {half} {hb / 2}" pos="{rr * math.cos(a):.4f} {rr * math.sin(a):.4f} {hb * (b + 0.5):.4f}" '
                                     f'quat="{q}" rgba="{_rgb(col)}" material="wood"/>')
            else:  # a tray: a flat plate with a low rim
                t, rim = 0.008, 0.02
                geoms = [f'<geom type="box" size="{R} {R} 0.004" pos="0 0 0.004" rgba="{_rgb(rgb)}" material="plastic"/>']
                for sx, sy, px, py in ((R, t, 0, R - t), (R, t, 0, -R + t), (t, R, R - t, 0), (t, R, -R + t, 0)):
                    geoms.append(f'<geom type="box" size="{sx} {sy} {rim / 2}" pos="{px} {py} {rim / 2}" rgba="{_rgb(rgb)}" material="plastic"/>')
            bodies.append(f'<body name="place:{k}" pos="{p.pos[0]} {p.pos[1]} 0">{"".join(geoms)}</body>')
        tx, ty0, ty1 = TABLE
        mounts = "".join(f'<frame name="mount:{h}" pos="{b[0]} {b[1]} {b[2]}" quat="{math.cos(math.radians(yaw) / 2)} 0 0 {math.sin(math.radians(yaw) / 2)}"/>'
                         for h, (b, yaw) in self.arms.items())  # the arms are attached here, first in the world (as an include put them)
        pedestals = "".join(f'<body name="pedestal:{h}" pos="{b[0]} {b[1]} {b[2] - 0.001}"><geom type="cylinder" size="0.09 0.001" rgba="0.2 0.2 0.22 1"/></body>'
                            for h, (b, _) in self.arms.items())
        xml = f"""<mujoco model="ig_tabletop">
  <statistic center="0 0.3 0.3" extent="1.0"/>
  <visual><headlight diffuse="0.3 0.3 0.3" ambient="0.32 0.32 0.32" specular="0 0 0"/><global offwidth="2048" offheight="2048"/>
    <quality shadowsize="4096"/><map znear="0.01" zfar="5"/></visual>
  <asset>
    <material name="wood" rgba="0.69 0.53 0.36 1" specular="0.1" shininess="0.2"/>
    <material name="plastic" specular="0.4" shininess="0.5"/>
    <material name="metal" specular="0.8" shininess="0.8" reflectance="0.1"/>
    <material name="room" specular="0.1" emission="0.45"/>
    {"".join(assets)}
  </asset>
  <worldbody>
    {mounts}
    <light name="top" pos="0 0 2" mode="trackcom" castshadow="false" diffuse="0.3 0.3 0.3"/>
    <light pos="-0.1 0.1 1.6" dir="0.05 0.05 -1" directional="true" castshadow="true" diffuse="0.35 0.35 0.33"/>
    <camera name="head" pos="{cam.pos[0]} {cam.pos[1]} {cam.pos[2]}" xyaxes="{r[0]} {r[1]} {r[2]} {u[0]} {u[1]} {u[2]}" fovy="{fovy:.3f}"/>
    <body name="table" pos="0 {(ty0 + ty1) / 2} -0.02"><geom type="box" size="{tx} {(ty1 - ty0) / 2} 0.02" material="wood"/></body>
    {pedestals}
    {_room(ty1) if self.room else ""}
    {"".join(bodies)}
  </worldbody>
</mujoco>"""
        return xml

    def _model(self, spec, cam: Camera) -> _Model:
        import mujoco
        import numpy as np

        key = (tuple((k, o.cls, o.color, o.size, o.height) for k, o in spec["objects"].items()),
               tuple((k, p.cls, p.color, p.pos, p.radius) for k, p in spec["places"].items()), cam)
        if key in self._models:
            return self._models[key]
        top = mujoco.MjSpec.from_string(self._xml(spec, cam))
        prefix = {h: "" if len(self.arms) == 1 else f"{h}/" for h in self.arms}
        for h in self.arms:  # each arm a copy of Menagerie's panda, standing at its base
            arm = mujoco.MjSpec.from_file(os.path.join(self.franka_dir, "panda.xml"))
            top.frame(f"mount:{h}").attach_body(arm.worldbody.first_body(), prefix[h], "")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # (the panda's compiler options, kept from the top model)
            m = top.compile()
        labels = [""] + list(spec["places"]) + list(spec["objects"]) + ["gripper"] + [f"arm:{a}" for a in ARM_LINKS] + ["room"]
        unprefixed = {prefix[h] + n: n for h in self.arms for n in ARM_LINKS + HAND}
        geom_label = np.zeros(m.ngeom, dtype=np.int32)
        geom_arm = np.full(m.ngeom, -1, dtype=np.int32)
        geom_link, geom_obj = np.zeros(m.ngeom, dtype=bool), {}
        for g in range(m.ngeom):
            b = m.geom_bodyid[g]
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            if name in unprefixed:
                geom_arm[g] = next(i for i, h in enumerate(self.arms) if name.startswith(prefix[h]))
                geom_link[g] = unprefixed[name] in ARM_LINKS
            if name.startswith("obj:"):
                geom_obj[g] = name[4:]
            if name == "room":
                geom_label[g] = labels.index("room")
            elif name.startswith("place:"):
                geom_label[g] = labels.index(name[6:])
            elif name.startswith("obj:"):
                geom_label[g] = labels.index(name[4:])
            elif unprefixed.get(name) in HAND:
                geom_label[g] = labels.index("gripper")
            elif unprefixed.get(name) in ARM_LINKS:
                geom_label[g] = labels.index(f"arm:{unprefixed[name]}")
        obj_body = {k: m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"obj:{k}")] for k in spec["objects"]}
        arms = {}
        for h in self.arms:
            jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix[h]}joint{i}") for i in range(1, 8)]
            fid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix[h]}finger_joint{i}") for i in (1, 2)]
            arms[h] = _Arm([int(m.jnt_qposadr[j]) for j in jid], [int(m.jnt_qposadr[j]) for j in fid],
                           mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{prefix[h]}hand"), m.jnt_range[jid].copy(),
                           [int(m.jnt_dofadr[j]) for j in jid])
        out = _Model(m, labels, geom_label, obj_body, arms, geom_arm, geom_link, geom_obj)
        self._models[key] = out
        return out

    # ---- posing

    @staticmethod
    def _want(tilt: float, side: int):
        """The hand's orientation (columns: its axes in the world): pointing down, the fingers closing along x
        (left-right in the picture); ``tilt`` 1: pointing sideways toward the middle (from the ``side`` of the
        table: -1 left, +1 right), the fingers closing along y. In between: the rotation interpolated."""
        import mujoco
        import numpy as np

        down = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], dtype=float).T  # hand x -> world y, y -> world x, z -> down
        if tilt <= 0 or not side:
            return down
        s = 1.0 if side > 0 else -1.0
        across = np.array([[0, 0, s], [0, 1, 0], [-s, 0, 0]], dtype=float).T  # z -> the middle, y -> world y
        qa, qb = np.zeros(4), np.zeros(4)
        mujoco.mju_mat2Quat(qa, down.reshape(-1))
        mujoco.mju_mat2Quat(qb, across.reshape(-1))
        if qa @ qb < 0:
            qb = -qb
        w = min(1.0, tilt)
        th = math.acos(min(1.0, float(qa @ qb)))
        q = qb if th < 1e-6 else (math.sin((1 - w) * th) * qa + math.sin(w * th) * qb) / math.sin(th)
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, q / np.linalg.norm(q))
        return R.reshape(3, 3)

    def _ik(self, mm: _Model, arm: _Arm, d, target, q0, want=None) -> list[float]:
        """Damped least squares on one arm's 7 joints: the fingertips' centre at ``target``, the hand as ``want``
        (default pointing down, the fingers closing along x)."""
        import mujoco
        import numpy as np

        m = mm.model
        q = np.array(q0, dtype=float)
        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        want = self._want(0.0, 0) if want is None else want
        for _ in range(150):  # (a warm start from the last frame converges in a few; a long move takes more)
            d.qpos[arm.qadr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            R = d.xmat[arm.hand_body].reshape(3, 3)
            tcp = d.xpos[arm.hand_body] + R[:, 2] * TCP
            ep = np.asarray(target) - tcp
            er = 0.5 * sum(np.cross(R[:, i], want[:, i]) for i in range(3))
            if np.linalg.norm(ep) < 5e-4 and np.linalg.norm(er) < 5e-3:
                break
            mujoco.mj_jac(m, d, jacp, jacr, tcp, arm.hand_body)
            J = np.vstack([jacp[:, arm.dofs], 0.5 * jacr[:, arm.dofs]])
            e = np.concatenate([ep, 0.5 * er])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
            q = np.clip(q + dq, arm.jnt_range[:, 0], arm.jnt_range[:, 1])
        return q.tolist()

    def pose(self, scene, cam: Camera):
        """The MjData for this state (each arm's joints kept in ``scene["arm_q"]`` as the next frame's warm start)."""
        import mujoco
        import numpy as np

        mm = self._model(scene["spec"], cam)
        m = mm.model
        d = mujoco.MjData(m)
        qs = scene.setdefault("arm_q", {})
        if not isinstance(qs, dict):  # (one arm's joints, as states kept them before)
            qs = scene["arm_q"] = {next(iter(mm.arms)): qs}
        hands = scene.get("hands") or {}
        for h, g in scene["grippers"].items():
            arm = mm.arms[h]
            tilt, side = g.get("tilt", 0.0), getattr(hands.get(h), "side", 0)
            want = self._want(tilt, side)
            target = np.asarray(g["pos"], dtype=float) + want[:, 2] * GRIP_DEPTH * (1 - min(1.0, tilt if side else 0.0))
            target[2] = max(0.01, target[2])
            q = self._ik(mm, arm, d, target, qs.get(h) or HOME_Q, want)
            qs[h] = q
            d.qpos[arm.qadr] = q
            held = g["held"]
            if g["open"]:
                w = 0.04
            elif held is not None:
                w = min(0.04, scene["spec"]["objects"][held].size * 0.85)
            else:
                w = 0.0
            d.qpos[arm.finger_qadr] = (w, w)
        places = scene["spec"]["places"]
        for k, o in scene["objects"].items():
            obj = scene["spec"]["objects"][k]
            i = mm.obj_body[k]
            lift = FLOOR.get(places[o["in"]].cls, 0.0) if o.get("in") in places else 0.0  # on the place's bottom, not in it
            d.mocap_pos[i] = (o["pos"][0], o["pos"][1], o["pos"][2] + lift)
            if o.get("fallen"):  # lying on its side
                d.mocap_quat[i] = (math.cos(math.pi / 4), 0, math.sin(math.pi / 4), 0)
                d.mocap_pos[i] = (o["pos"][0] - obj.height / 2, o["pos"][1], obj.size)
            else:
                d.mocap_quat[i] = (1, 0, 0, 0)
        mujoco.mj_forward(m, d)
        if len(mm.arms) > 1 and self._clash(mm, d):
            scene["arm_clash"] = scene.get("arm_clash", 0) + 1
        held = {g["held"] for g in scene["grippers"].values()}
        for k in self._touched(mm, d) - held:  # an arm link on an object it does not hold
            scene.setdefault("arm_touch", {})[k] = scene.get("arm_touch", {}).get(k, 0) + 1
        return mm, d

    @staticmethod
    def _touched(mm: _Model, d) -> set[str]:
        """The objects an arm link (not the hand or a finger: they touch what they grasp) is in contact with."""
        out = set()
        for c in range(d.ncon):
            g1, g2 = int(d.contact.geom1[c]), int(d.contact.geom2[c])
            for a, b in ((g1, g2), (g2, g1)):
                if mm.geom_link[a] and b in mm.geom_obj:
                    out.add(mm.geom_obj[b])
        return out

    @staticmethod
    def _clash(mm: _Model, d) -> bool:
        """Whether the two arms touch (a contact between one arm's collision geoms and the other's): the planner keeps
        them apart; this counts the frames where it did not (``scene["arm_clash"]``)."""
        if not d.ncon:
            return False
        a, b = mm.geom_arm[d.contact.geom1[:d.ncon]], mm.geom_arm[d.contact.geom2[:d.ncon]]
        return bool(((a >= 0) & (b >= 0) & (a != b)).any())

    # ---- the camera

    def raster(self, scene, cam: Camera = Camera(), cache: dict | None = None) -> Raster:
        import mujoco
        import numpy as np

        mm, d = self.pose(scene, cam)
        key = (id(mm.model), cam.width, cam.height)
        if key not in self._renderers:
            self._renderers[key] = mujoco.Renderer(mm.model, cam.height, cam.width)
            _RENDERERS.append(self._renderers[key])  # never collected mid-render (see _RENDERERS)
        rd = self._renderers[key]
        rd.update_scene(d, camera="head")
        rgb = rd.render().copy()
        rd.enable_depth_rendering()
        rd.update_scene(d, camera="head")
        depth = rd.render().copy()
        rd.disable_depth_rendering()
        rd.enable_segmentation_rendering()
        rd.update_scene(d, camera="head")
        seg = rd.render().copy()
        rd.disable_segmentation_rendering()
        gid, gtype = seg[..., 0], seg[..., 1]
        hit = (gid >= 0) & (gtype == int(mujoco.mjtObj.mjOBJ_GEOM))
        lab = np.zeros(gid.shape, dtype=np.int32)
        lab[hit] = mm.geom_label[gid[hit]]
        f, r, u, foc = cam.basis()  # z-depth -> distance along the ray, as rasterize measures it
        ys, xs = np.mgrid[0:cam.height, 0:cam.width]
        ray = np.sqrt(1 + ((xs + 0.5 - cam.width / 2) / foc) ** 2 + ((ys + 0.5 - cam.height / 2) / foc) ** 2)
        mm_depth = np.where(hit, depth * ray * 1000, 0).astype(np.int64)
        rgb[~hit] = (70, 74, 82)
        return Raster(cam.width, cam.height, rgb.reshape(-1).tolist(), mm_depth.reshape(-1).tolist(), lab.reshape(-1).tolist(), list(mm.labels))
