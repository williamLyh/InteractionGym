"""The scene's geometry in MuJoCo, for the camera (docs/WORLDSIM.md §7): the explicit kinematic state stays the truth;
MuJoCo only gives it a body. A Franka Panda arm (MuJoCo Menagerie, Apache-2.0) is posed each frame by inverse
kinematics so that its fingertips are where the state's gripper is, fingers open or closed as the state says; objects
are lathed meshes of their category (an apple, a mug with a handle, a bottle with a neck and a cap, a bowl, a can, a
glass) at the state's size, height and colour; the sink is a basin sunk into the table, the tray a rimmed plate.

``MjView.raster(scene, camera)`` returns the same ``Raster`` as ``render.rasterize`` (RGB, depth in mm with 0 for
the void, segmentation labels), so the user's view, the colour check and the renderers run unchanged. Labels: ``""``
the table, the places and objects by id, ``gripper`` the hand and fingers, ``arm:<link>`` each arm link (its own
colour in a segmentation control, as the robot's parts are in Sim-Transfer's examples).

Needs ``mujoco`` and the Menagerie ``franka_emika_panda`` directory (``IG_FRANKA_DIR``). Headless: ``MUJOCO_GL=egl``
on a GPU node, ``osmesa`` on a CPU.
"""

from __future__ import annotations

import math
import os
import tempfile
from dataclasses import dataclass

from .render import TABLE, Camera, Raster
from .scene import COLORS

BASE = (0.0, 0.62, 0.0)  # the arm's base: the far edge of the table, facing the camera
HOME = (0.0, 0.42, 0.40)  # a rest point for this layout: above the table, near the base (the scene's ``home``)
CAMERA = {"pos": (0.0, -0.52, 0.62), "look": (0.0, 0.36, 0.12), "fov": 60.0}  # facing the arm across the table
TCP = 0.1034  # the fingertips' centre, along the hand's z axis (m)
GRIP_DEPTH = 0.03  # the fingertips close this far below the state's gripper point (the object's top)
ARM = ("link0", "link1", "link2", "link3", "link4", "link5", "link6", "link7")
HAND = ("hand", "left_finger", "right_finger")
HOME_Q = (0.0, -0.3, 0.0, -2.2, 0.0, 1.9, 0.785)
STEM, PLACE_RGB = (0.35, 0.25, 0.12), {"sink": (0.62, 0.64, 0.66), "tray": None, "basket": None}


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
class _Model:
    model: object
    labels: list  # Raster ids
    geom_label: object  # numpy int array: geom id -> label index (0: table / unlabelled)
    obj_body: dict  # object id -> mocap index
    arm_qadr: list  # qpos addresses of joint1..7
    finger_qadr: list
    hand_body: int
    jnt_range: object


class MjView:
    """See the module docstring. ``franka_dir``: the Menagerie ``franka_emika_panda`` directory."""

    name = "mujoco"

    def __init__(self, franka_dir: str | None = None, base=BASE):
        import mujoco  # noqa: F401  (fail early)

        self.franka_dir = franka_dir or os.environ.get("IG_FRANKA_DIR", "")
        if not os.path.exists(os.path.join(self.franka_dir, "panda.xml")):
            raise FileNotFoundError(f"no panda.xml in {self.franka_dir!r}: set IG_FRANKA_DIR to Menagerie's franka_emika_panda")
        self.base = base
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
                    parts.append(f'<geom type="mesh" mesh="m_{k}_{j}" rgba="{_rgb(col)}" material="plastic" contype="0" conaffinity="0"/>')
                elif g[0] == "capsule":
                    parts.append(f'<geom type="capsule" fromto="{" ".join(f"{x:.4f}" for x in g[1])}" size="{g[2]}" rgba="{_rgb(col)}" contype="0" conaffinity="0"/>')
                else:
                    sx, sy, sz = g[1]
                    parts.append(f'<geom type="box" size="{sx} {sy} {sz}" pos="0 0 {sz}" rgba="{_rgb(col)}" material="wood" contype="0" conaffinity="0"/>')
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
            else:  # a tray / basket: a flat plate with a low rim
                t, rim = 0.008, 0.02
                geoms = [f'<geom type="box" size="{R} {R} 0.004" pos="0 0 0.004" rgba="{_rgb(rgb)}" material="plastic"/>']
                for sx, sy, px, py in ((R, t, 0, R - t), (R, t, 0, -R + t), (t, R, R - t, 0), (t, R, -R + t, 0)):
                    geoms.append(f'<geom type="box" size="{sx} {sy} {rim / 2}" pos="{px} {py} {rim / 2}" rgba="{_rgb(rgb)}" material="plastic"/>')
            bodies.append(f'<body name="place:{k}" pos="{p.pos[0]} {p.pos[1]} 0">{"".join(geoms)}</body>')
        tx, ty0, ty1 = TABLE
        bx, by, bz = self.base
        xml = f"""<mujoco model="ig_tabletop">
  <include file="panda.xml"/>
  <statistic center="0 0.3 0.3" extent="1.0"/>
  <visual><headlight diffuse="0.25 0.25 0.25" ambient="0.18 0.18 0.18" specular="0 0 0"/><global offwidth="2048" offheight="2048"/>
    <quality shadowsize="4096"/><map znear="0.01" zfar="5"/></visual>
  <asset>
    <material name="wood" rgba="0.69 0.53 0.36 1" specular="0.1" shininess="0.2"/>
    <material name="plastic" specular="0.4" shininess="0.5"/>
    <material name="metal" specular="0.8" shininess="0.8" reflectance="0.1"/>
    {"".join(assets)}
  </asset>
  <worldbody>
    <light pos="-0.3 -0.2 1.6" dir="0.15 0.1 -1" directional="true" castshadow="true" diffuse="0.55 0.55 0.52"/>
    <camera name="head" pos="{cam.pos[0]} {cam.pos[1]} {cam.pos[2]}" xyaxes="{r[0]} {r[1]} {r[2]} {u[0]} {u[1]} {u[2]}" fovy="{fovy:.3f}"/>
    <body name="table" pos="0 {(ty0 + ty1) / 2} -0.02"><geom type="box" size="{tx} {(ty1 - ty0) / 2} 0.02" material="wood"/></body>
    <body name="pedestal" pos="{bx} {by} {bz - 0.001}"><geom type="cylinder" size="0.09 0.001" rgba="0.2 0.2 0.22 1"/></body>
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
        xml = self._xml(spec, cam)
        with tempfile.NamedTemporaryFile("w", suffix=".xml", dir=self.franka_dir, delete=False) as fh:
            fh.write(xml)
        try:
            m = mujoco.MjModel.from_xml_path(fh.name)
        finally:
            os.unlink(fh.name)
        # the arm stands at BASE, turned to face the camera (-y)
        root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "link0")
        m.body_pos[root] = self.base
        m.body_quat[root] = (math.cos(-math.pi / 4), 0, 0, math.sin(-math.pi / 4))
        labels = [""] + list(spec["places"]) + list(spec["objects"]) + ["gripper"] + [f"arm:{a}" for a in ARM]
        geom_label = np.zeros(m.ngeom, dtype=np.int32)
        for g in range(m.ngeom):
            b = m.geom_bodyid[g]
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            if name.startswith("place:"):
                geom_label[g] = labels.index(name[6:])
            elif name.startswith("obj:"):
                geom_label[g] = labels.index(name[4:])
            elif name in HAND:
                geom_label[g] = labels.index("gripper")
            elif name in ARM:
                geom_label[g] = labels.index(f"arm:{name}")
        obj_body = {k: m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"obj:{k}")] for k in spec["objects"]}
        jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i}") for i in range(1, 8)]
        fid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"finger_joint{i}") for i in (1, 2)]
        out = _Model(m, labels, geom_label, obj_body, [int(m.jnt_qposadr[j]) for j in jid], [int(m.jnt_qposadr[j]) for j in fid],
                     mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "hand"), m.jnt_range[jid].copy())
        self._models[key] = out
        return out

    # ---- posing

    def _ik(self, mm: _Model, d, target, q0) -> list[float]:
        """Damped least squares on the 7 arm joints: the fingertips' centre at ``target``, the hand pointing down,
        the fingers closing along x (left-right in the picture)."""
        import mujoco
        import numpy as np

        m = mm.model
        q = np.array(q0, dtype=float)
        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        cols = mm.arm_qadr  # (hinge joints: qpos address == dof address for the arm)
        want = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], dtype=float).T  # hand x -> world y, y -> world x, z -> down
        for _ in range(60):
            d.qpos[cols] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            R = d.xmat[mm.hand_body].reshape(3, 3)
            tcp = d.xpos[mm.hand_body] + R[:, 2] * TCP
            ep = np.asarray(target) - tcp
            er = 0.5 * sum(np.cross(R[:, i], want[:, i]) for i in range(3))
            if np.linalg.norm(ep) < 5e-4 and np.linalg.norm(er) < 5e-3:
                break
            mujoco.mj_jac(m, d, jacp, jacr, tcp, mm.hand_body)
            J = np.vstack([jacp[:, cols], 0.5 * jacr[:, cols]])
            e = np.concatenate([ep, 0.5 * er])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
            q = np.clip(q + dq, mm.jnt_range[:, 0], mm.jnt_range[:, 1])
        return q.tolist()

    def pose(self, scene, cam: Camera):
        """The MjData for this state (the arm's joints kept in ``scene["arm_q"]`` as the next frame's warm start)."""
        import mujoco

        mm = self._model(scene["spec"], cam)
        m = mm.model
        d = mujoco.MjData(m)
        g = scene["gripper"]
        target = (g["pos"][0], g["pos"][1], max(0.01, g["pos"][2] - GRIP_DEPTH))
        q = self._ik(mm, d, target, scene.get("arm_q") or HOME_Q)
        scene["arm_q"] = q
        d.qpos[mm.arm_qadr] = q
        held = g["held"]
        if g["open"]:
            w = 0.04
        elif held is not None:
            w = min(0.04, scene["spec"]["objects"][held].size * 0.85)
        else:
            w = 0.0
        d.qpos[mm.finger_qadr] = (w, w)
        for k, o in scene["objects"].items():
            obj = scene["spec"]["objects"][k]
            i = mm.obj_body[k]
            d.mocap_pos[i] = o["pos"]
            if o.get("fallen"):  # lying on its side
                d.mocap_quat[i] = (math.cos(math.pi / 4), 0, math.sin(math.pi / 4), 0)
                d.mocap_pos[i] = (o["pos"][0] - obj.height / 2, o["pos"][1], obj.size)
            else:
                d.mocap_quat[i] = (1, 0, 0, 0)
        mujoco.mj_forward(m, d)
        return mm, d

    # ---- the camera

    def raster(self, scene, cam: Camera = Camera(), cache: dict | None = None) -> Raster:
        import mujoco
        import numpy as np

        mm, d = self.pose(scene, cam)
        key = (id(mm.model), cam.width, cam.height)
        if key not in self._renderers:
            self._renderers[key] = mujoco.Renderer(mm.model, cam.height, cam.width)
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
