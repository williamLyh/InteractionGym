"""Catching thrown balls with a robot arm, in MuJoCo: a real-time embodied task as a CUA environment.

A Franka Panda on a pedestal holds a basket in its hand; a person 3 m in front of it throws tennis balls at it. The
agent sees the robot's head camera (and, unless ``perception="none"``, a tracker's readout of the balls as text: the
robot's counterpart of an accessibility tree) and moves the basket. The world is physical: the balls fly, bounce and
roll in MuJoCo; the arm follows the basket's set point with a real arm's speed and acceleration (inverse kinematics
on the Panda's joints, joint speed limits), and a ball is caught when it lies in the basket.

The point is the clock. The machine's clock is its *running* time (``pause`` / ``resume``, exact: physics is stepped
lazily to it), so ``CUABackend(clock="lockstep")`` runs the world exactly as long as the episode's simulated time:

- IG's ``eval`` mode (the assistant cannot stop simulated time): a model that thinks 2 s sees the ball land 2 s later;
- IG's ``data`` mode (it may stop simulated time): the world is frozen while it thinks, so any model can, in
  principle, catch — the task becomes a reasoning task about a paused world.

Tasks: ``catch_lob`` (one ball, a high lob), ``catch_fast`` (one flat, fast throw), ``catch_color`` (a red and a blue
ball, one after the other: catch the one named, let the other go — its colour is a slot, so a misspoken colour is a
variant the checker judges), ``catch_two`` (two balls in a row, both into the basket).

Coordinates: the robot's frame, metres: origin on the floor under the arm, x toward the thrower, y to the robot's
left, z up. Actions: ``move_basket(x, y, z)`` (the basket's bottom centre; returns at once, the arm moves meanwhile),
``wait(ms)`` (let the world run, then look), ``hold()`` (stop where it is).

Needs ``mujoco`` and the Panda's meshes: a directory with the Omni benchmark's ``arm.xml`` + STL files (MuJoCo
Menagerie's Franka Emika Panda, Apache-2.0), by ``panda_dir=`` or ``IG_PANDA_DIR``. Rendering is offscreen (CGL on
macOS; ``MUJOCO_GL=egl`` on a GPU node).
"""

from __future__ import annotations

import copy
import math
import os
import subprocess
import time
from pathlib import Path

from ...tools import ToolSpec
from ..adapter import CUAEnv, Obs, Slot, TaskSpec, register

G = 9.81
DT = 0.002  # physics step (s)
BALL_R, BALL_M = 0.0335, 0.057  # a tennis ball
BASKET_R, BASKET_H = 0.10, 0.10  # the basket's inner radius and wall height (m)
BASKET_OFF = 0.115  # the basket's bottom along the hand's axis, past the fingertips (m)
PEDESTAL = 0.5  # the arm's base stands on a 0.5 m pedestal
HOME = (0.45, 0.0, 1.05)  # the basket's rest point
REACH = {"x": (0.25, 0.75), "y": (-0.45, 0.45), "z": (0.75, 1.30)}  # where the basket can be sent (clamped)
V_MAX, A_MAX = 1.7, 10.0  # the basket's top speed (m/s) and acceleration (m/s²): a Panda's Cartesian limits, roughly
QD_MAX = (2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61)  # the Panda's joint speed limits (rad/s)
Q_HOME = (0.0, -0.2, 0.0, -2.3, 0.0, 2.1, 0.785)
THROWER_X = 3.0  # where the person stands
RELEASE = (2.72, 0.18, 1.62)  # the ball leaves the person's right hand here (the robot's frame)
WINDUP_S = 0.6  # the throwing arm swings back this long before the release (a visible cue)
GAP_S = 1.6  # between two throws
COLORS = {"red": (0.85, 0.12, 0.10), "blue": (0.10, 0.30, 0.85), "yellow": (0.85, 0.85, 0.15)}
SIZE = (640, 400)  # the head camera's picture
FPS = 30  # the recording's frame rate (physics time)

TASKS = {  # id -> (instruction, config)
    "catch_lob": ("I'm going to throw you a ball in a few seconds. Catch it in your basket.", {"balls": ["yellow"], "want": ["yellow"]}),
    "catch_fast": ("Heads up, I'm throwing you a ball in a few seconds, a quick one. Catch it in your basket.",
                   {"balls": ["yellow"], "want": ["yellow"]}),
    "catch_color": ("I'll throw two balls, one after the other. Catch the red one and let the other one go.",
                    {"balls": ["red", "blue"], "want": ["red"], "color": "red"}),
    "catch_two": ("I'm going to throw you two balls, one right after the other. Catch both in your basket.",
                  {"balls": ["red", "blue"], "want": ["red", "blue"]}),
}

INSTRUCTIONS = (
    "You control a robot arm holding a basket (an open bucket, 20 cm wide, 10 cm deep) in its hand. The picture is the "
    "robot's head camera: the person stands about 3 m in front of you and throws tennis balls at the robot. Coordinates "
    "are metres in the robot's frame: x forward (toward the person), y to the robot's left, z up from the floor. "
    "move_basket(x, y, z) sends the basket's bottom centre there (reach: x {x0}..{x1}, y {y0}..{y1}, z {z0}..{z1}; "
    "top speed {v} m/s) and returns at once while the arm moves; wait(ms) lets the world run that long and shows it "
    "again; hold() stops the basket where it is. A ball is caught when it comes to rest in the basket. Time does not "
    "wait for you: a ball in the air keeps flying while you think, unless the simulation is paused for you."
).format(x0=REACH["x"][0], x1=REACH["x"][1], y0=REACH["y"][0], y1=REACH["y"][1], z0=REACH["z"][0], z1=REACH["z"][1], v=V_MAX)


def _clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def throws(task_id: str, seed: int, throw_at_s: float) -> list[dict]:
    """Each ball's release time and velocity: aimed so that the ball passes through a point in the catch zone a
    lateral 15–35 cm from the basket's rest point (the robot has to move), lobbed (~0.9 s in the air) or fast (~0.6 s)."""
    import random
    rng = random.Random(f"catch:{task_id}:{seed}")
    out, t = [], throw_at_s
    side = rng.choice((-1, 1))
    for k, color in enumerate(TASKS[task_id][1]["balls"]):
        fast = task_id == "catch_fast"
        T = rng.uniform(0.58, 0.68) if fast else rng.uniform(0.85, 1.0)
        aim = (rng.uniform(0.38, 0.62), side * rng.uniform(0.15, 0.35), HOME[2] + BASKET_H * 0.5 + rng.uniform(-0.12, 0.12))
        side = -side  # (a second ball goes to the other side)
        p0 = RELEASE
        v = tuple((aim[i] - p0[i]) / T for i in range(3))
        v = (v[0], v[1], v[2] + 0.5 * G * T)
        out.append({"color": color, "t": round(t, 3), "v": [round(x, 4) for x in v], "aim": [round(x, 3) for x in aim], "flight_s": round(T, 3)})
        t += GAP_S
    return out


def _xml(panda: Path, balls: list[str]) -> str:
    arm = (panda / "arm.xml").read_text()
    # the basket rides on the hand, past the fingertips, its opening along the hand's axis
    slats = []
    n = 20
    for i in range(n):
        a = 2 * math.pi * i / n
        r = BASKET_R + 0.004
        slats.append(f'<geom type="box" size=".004 {r * math.pi / n + 0.002:.4f} {BASKET_H / 2:.3f}" '
                     f'pos="{r * math.cos(a):.4f} {r * math.sin(a):.4f} {BASKET_OFF + BASKET_H / 2:.3f}" '
                     f'euler="0 0 {math.degrees(a):.2f}" material="wicker" class="basket"/>')
    basket = (f'<body name="basket"><site name="basket" pos="0 0 {BASKET_OFF}" size=".01"/>'
              f'<geom type="cylinder" size="{BASKET_R + 0.008} .004" pos="0 0 {BASKET_OFF - 0.004}" material="wicker" class="basket"/>'
              f'<geom type="cylinder" size=".03 {(BASKET_OFF - 0.06) / 2:.4f}" pos="0 0 {0.06 + (BASKET_OFF - 0.06) / 2:.4f}" material="dark" contype="0" conaffinity="0"/>'
              + "".join(slats) + '</body>')
    arm = arm.replace('<body name="left_finger"', basket + '<body name="left_finger"', 1)
    meshes = "".join(f'<mesh name="{p.stem}" file="{p.name}"/>' for p in sorted(panda.glob("*.stl")))
    ball_bodies = "".join(
        f'<body name="ball_{c}" pos="{RELEASE[0]} {RELEASE[1] + 0.3 * k} -5"><freejoint name="ball_{c}"/>'
        f'<geom name="ball_{c}" type="sphere" size="{BALL_R}" mass="{BALL_M}" rgba="{COLORS[c][0]} {COLORS[c][1]} {COLORS[c][2]} 1" '
        f'solref=".004 .35" friction="0.8 0.02 0.002" condim="4"/></body>' for k, c in enumerate(balls))
    tx = THROWER_X
    skin, shirt, trousers = ".80 .62 .50 1", ".25 .45 .62 1", ".20 .22 .28 1"
    person = (f'<body name="person" pos="{tx} 0 0">'
              f'<geom type="capsule" fromto="0 .1 .05 0 .1 .85" size=".065" rgba="{trousers}" contype="0" conaffinity="0"/>'
              f'<geom type="capsule" fromto="0 -.1 .05 0 -.1 .85" size=".065" rgba="{trousers}" contype="0" conaffinity="0"/>'
              f'<geom type="capsule" fromto="0 0 .95 0 0 1.38" size=".17" rgba="{shirt}" contype="0" conaffinity="0"/>'
              f'<geom type="sphere" pos="0 0 1.70" size=".115" rgba="{skin}" contype="0" conaffinity="0"/>'
              f'<geom type="capsule" fromto="0 .24 1.45 0 .27 .95" size=".045" rgba="{shirt}" contype="0" conaffinity="0"/>'
              '</body>'
              # the throwing (right) arm, from the shoulder: swung by mocap
              f'<body name="throw_arm" mocap="true" pos="{tx} -0.24 1.45">'
              f'<geom type="capsule" fromto="0 0 0 0 0 -.55" size=".045" rgba="{shirt}" contype="0" conaffinity="0"/>'
              f'<geom type="sphere" pos="0 0 -.6" size=".05" rgba="{skin}" contype="0" conaffinity="0"/></body>')
    return f"""<mujoco model="catch">
  <compiler angle="degree" meshdir="{panda}" autolimits="true"/>
  <option timestep="{DT}" gravity="0 0 -{G}" integrator="implicitfast"/>
  <visual><global offwidth="1280" offheight="800"/><quality shadowsize="4096"/><headlight ambient=".35 .35 .35" diffuse=".4 .4 .4"/></visual>
  <default><default class="basket"><geom solref=".01 1" friction="1 .05 .01" condim="4"/></default></default>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1=".62 .76 .92" rgb2=".95 .96 .97" width="512" height="512"/>
    <texture name="grid" type="2d" builtin="checker" rgb1=".62 .70 .56" rgb2=".58 .66 .52" width="512" height="512"/>
    <material name="grid" texture="grid" texrepeat="16 16" reflectance="0"/>
    <material name="white" rgba="1 1 1 1"/><material name="off_white" rgba=".90 .92 .93 1"/>
    <material name="black" rgba=".19 .19 .21 1"/><material name="green" rgba="0 .8 .1 1"/>
    <material name="light_blue" rgba=".04 .54 .78 1"/><material name="dark" rgba=".25 .25 .27 1"/>
    <material name="wicker" rgba=".72 .52 .28 1"/><material name="lane" rgba=".95 .95 .95 1"/>
    {meshes}
  </asset>
  <worldbody>
    <light pos="1.5 -1 4" dir="-.2 .3 -1" diffuse=".7 .7 .7" castshadow="true"/>
    <geom name="floor" type="plane" size="8 8 .1" material="grid" solref=".004 .3" friction="0.8 0.02 0.002"/>
    <geom type="box" size=".01 2.5 .001" pos="1.0 0 .001" material="lane" contype="0" conaffinity="0"/>
    <geom type="box" size=".01 2.5 .001" pos="2.0 0 .001" material="lane" contype="0" conaffinity="0"/>
    <geom type="cylinder" size=".11 {PEDESTAL / 2}" pos="0 0 {PEDESTAL / 2}" material="dark"/>
    <body name="robot" pos="0 0 {PEDESTAL}">{arm}</body>
    {person}
    {ball_bodies}
    <camera name="head" pos="-0.35 0 1.55" xyaxes="0 -1 0 0.10 0 0.995" fovy="80"/>
    <camera name="side" pos="1.45 -4.6 1.6" xyaxes="1 0 0 0 0.12 0.993" fovy="52"/>
  </worldbody>
</mujoco>"""


def _encoder() -> list[str]:
    """An H.264 encoder this ffmpeg has (builds differ: libx264, VideoToolbox on macOS, OpenH264), else MPEG-4."""
    try:
        have = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True, check=False).stdout
    except OSError:
        have = ""
    for name, opts in (("libx264", ["-crf", "23"]), ("h264_videotoolbox", ["-b:v", "4M"]), ("libopenh264", ["-b:v", "4M"])):
        if f" {name} " in have:
            return ["-c:v", name, *opts]
    return ["-c:v", "mpeg4", "-q:v", "4"]


class _Machine:
    """A MuJoCo world as a CUA machine: a clock that runs only between ``resume`` and ``pause`` (physics is stepped
    lazily to it by the subclass's ``step_to``; what the adapter does itself is held back), and the recording of its
    states as a video. A subclass sets ``m``, ``mj``, ``np``, ``frames`` (``(t, qpos, mocap_quat, ...)``)."""

    def start_clock(self):
        # the machine's clock: running wall time, minus what the adapter held back itself
        self.ran, self.since, self.held = 0.0, time.monotonic(), 0.0

    def clock(self) -> float:
        return self.ran + ((time.monotonic() - self.since) if self.since is not None else 0.0) - self.held

    def pause(self):
        if self.since is not None:
            self.ran += time.monotonic() - self.since
            self.since = None

    def resume(self):
        if self.since is None:
            self.since = time.monotonic()

    class _Frozen:
        """The world is stepped to now on entry, and whatever the adapter does inside (stepping, rendering) takes no
        machine time."""

        def __init__(self, w):
            self.w = w

        def __enter__(self):
            self.t0 = time.monotonic()
            self.w.step_to(self.w.clock())
            return self.w

        def __exit__(self, *a):
            if self.w.since is not None:
                self.w.held += time.monotonic() - self.t0

    def frozen(self):
        return self._Frozen(self)

    def png(self, camera="head", size=SIZE) -> bytes:
        from ...world.png import encode
        if self.renderer is None or self.renderer.width != size[0]:
            self.renderer = self.mj.Renderer(self.m, size[1], size[0])
        self.renderer.update_scene(self.d, camera)
        px = self.renderer.render()
        return encode(size[0], size[1], px.tobytes())

    def video(self, path: Path, cameras=("side", "head"), size=(640, 400)) -> str | None:
        """The recording as an mp4 (ffmpeg), the cameras side by side."""
        if not self.frames:
            return None
        np, mj = self.np, self.mj
        d = mj.MjData(self.m)
        w = size[0] * len(cameras)
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{size[1]}", "-r", str(FPS),
               "-i", "-", "-pix_fmt", "yuv420p", *_encoder(), str(path)]
        r = mj.Renderer(self.m, size[1], size[0])
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        try:
            for f in self.frames:
                d.qpos[:], d.mocap_quat[:] = f[1], f[2]
                mj.mj_forward(self.m, d)
                row = []
                for cam in cameras:
                    r.update_scene(d, cam)
                    row.append(r.render())
                proc.stdin.write(np.concatenate(row, axis=1).tobytes())
        finally:
            proc.stdin.close()
            proc.wait()
            r.close()
        return str(path) if proc.returncode == 0 else None


class _World(_Machine):
    """One machine: the MuJoCo model, its lazily stepped clock, the basket's set point and the recording."""

    def __init__(self, panda: Path, spec: TaskSpec, seed: int, record: bool):
        import mujoco
        import numpy as np
        self.mj, self.np = mujoco, np
        self.balls, self.name = list(spec.config["balls"]), f"{spec.id}_s{seed}"
        self.m = mujoco.MjModel.from_xml_string(_xml(panda, self.balls))
        self.d = mujoco.MjData(self.m)
        self.throws = spec.meta["throws"]
        self.arm_q = [self.m.joint(f"joint{i}").qposadr[0] for i in range(1, 8)]
        self.arm_v = [self.m.joint(f"joint{i}").dofadr[0] for i in range(1, 8)]
        self.lo = np.array([self.m.joint(f"joint{i}").range[0] for i in range(1, 8)])
        self.hi = np.array([self.m.joint(f"joint{i}").range[1] for i in range(1, 8)])
        self.site = self.m.site("basket").id
        self.ball_q = {c: self.m.joint(f"ball_{c}").qposadr[0] for c in self.balls}
        self.ball_v = {c: self.m.joint(f"ball_{c}").dofadr[0] for c in self.balls}
        self.ball_geom = {c: self.m.geom(f"ball_{c}").id for c in self.balls}
        self.floor = self.m.geom("floor").id
        self.q = np.array(Q_HOME, dtype=float)
        self._set_arm(np.zeros(7))
        for _ in range(400):  # settle the arm at the rest point, basket upright
            self._ik_step(np.array(HOME), 1.0, free=True)
        self.sp, self.sv, self.target = self._basket(), np.zeros(3), np.array(HOME)
        self.released, self.floored, self.t = set(), set(), 0.0
        for c in self.balls:
            self._hold_ball(c)
        mujoco.mj_forward(self.m, self.d)
        self.frames, self.record, self.next_frame = [], record, 0.0
        self.renderer = None
        self.start_clock()
        self.log: list[dict] = []

    # ---- physics

    def _basket(self):
        return self.d.site_xpos[self.site].copy()

    def _set_arm(self, qd):
        for i, (a, v) in enumerate(zip(self.arm_q, self.arm_v)):
            self.d.qpos[a], self.d.qvel[v] = self.q[i], qd[i]

    def _ik_step(self, goal, dt, free=False):
        """One damped-least-squares step of the arm toward the basket at ``goal``, upright (its axis along +z),
        limited by the joints' speed (unless ``free``: the settling at reset)."""
        np, mj = self.np, self.mj
        mj.mj_kinematics(self.m, self.d)
        mj.mj_comPos(self.m, self.d)
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        mj.mj_jacSite(self.m, self.d, jp, jr, self.site)
        z = self.d.site_xmat[self.site].reshape(3, 3)[:, 2]
        e = np.concatenate([goal - self._basket(), 0.5 * np.cross(z, [0, 0, 1.0])])
        J = np.vstack([jp[:, self.arm_v], 0.5 * jr[:, self.arm_v]])
        lam = 0.03
        JJ = J @ J.T + lam * lam * np.eye(6)
        dq = J.T @ np.linalg.solve(JJ, e)
        pinv = J.T @ np.linalg.solve(JJ, np.eye(6))
        dq += (np.eye(7) - pinv @ J) @ (0.05 * (np.array(Q_HOME) - self.q))  # rest posture in the null space
        if not free:
            lim = np.array(QD_MAX) * dt
            dq = np.clip(dq, -lim, lim)
        self.q = np.clip(self.q + dq, self.lo, self.hi)
        self._set_arm(dq / dt if not free else np.zeros(7))

    def _hold_ball(self, c):
        """A ball not yet thrown sits in the person's throwing hand (or out of sight once the hand has another)."""
        a = self.ball_q[c]
        k = self.balls.index(c)
        hand = self._hand_pos(self.t)
        nxt = next((x for x in self.throws if x["color"] not in self.released), None)
        if nxt and nxt["color"] == c:
            self.d.qpos[a:a + 3] = hand
        else:  # in the other hand
            self.d.qpos[a:a + 3] = (THROWER_X - 0.05, 0.27 + 0.0 * k, 0.92 + 0.07 * k)
        self.d.qpos[a + 3:a + 7] = (1, 0, 0, 0)
        self.d.qvel[self.ball_v[c]:self.ball_v[c] + 6] = 0

    def _arm_angle(self, t):
        """The throwing arm's swing (rad from hanging down, forward positive): back during the wind-up, forward to
        the release, then down again."""
        nxt = next((x for x in self.throws if x["t"] > t - 0.4), None)
        if nxt is None:
            return 0.0
        dt = t - nxt["t"]  # < 0 before the release
        rel = math.radians(150)  # at the release, the hand is up and in front
        if dt < -WINDUP_S:
            return math.radians(20)
        if dt < -0.25:  # back
            u = (dt + WINDUP_S) / (WINDUP_S - 0.25)
            return math.radians(20) + u * (math.radians(-60) - math.radians(20))
        if dt < 0:  # forward and up
            u = (dt + 0.25) / 0.25
            return math.radians(-60) + u * (rel - math.radians(-60))
        u = min(1.0, dt / 0.4)  # follow through, down
        return rel + u * (math.radians(20) - rel)

    def _hand_pos(self, t):
        a = self._arm_angle(t)
        return (THROWER_X - 0.6 * math.sin(a), -0.24, 1.45 - 0.6 * math.cos(a))

    def step_to(self, t_end: float):
        mj, np = self.mj, self.np
        while self.t + DT <= t_end + 1e-9:
            # the basket's set point: toward the target with the arm's speed and acceleration
            d = self.target - self.sp
            dist = float(np.linalg.norm(d))
            want = d / dist * min(V_MAX, math.sqrt(2 * A_MAX * dist)) if dist > 1e-6 else np.zeros(3)
            dv = want - self.sv
            n = float(np.linalg.norm(dv))
            if n > A_MAX * DT:
                dv *= A_MAX * DT / n
            self.sv = self.sv + dv
            self.sp = self.sp + self.sv * DT
            self._ik_step(self.sp, DT)
            # the person
            a = self._arm_angle(self.t)
            self.d.mocap_quat[0] = (math.cos(a / 2), 0, -math.sin(a / 2), 0)
            for x in self.throws:
                c = x["color"]
                if c not in self.released and self.t >= x["t"]:
                    self.released.add(c)
                    adr = self.ball_q[c]
                    self.d.qpos[adr:adr + 3] = RELEASE
                    self.d.qvel[self.ball_v[c]:self.ball_v[c] + 3] = x["v"]
                    self.log.append({"t": round(self.t, 3), "event": f"threw {c}"})
            for c in self.balls:
                if c not in self.released:
                    self._hold_ball(c)
            q_before = self.q.copy()
            mj.mj_step(self.m, self.d)
            self.q = q_before  # (the arm is position-controlled: contacts and gravity do not move it)
            self._set_arm(self.np.zeros(7))
            self.t += DT
            for i in range(self.d.ncon):
                con = self.d.contact[i]
                for c in self.balls:
                    if self.floor in (con.geom1, con.geom2) and self.ball_geom[c] in (con.geom1, con.geom2) and c not in self.floored:
                        self.floored.add(c)
                        self.log.append({"t": round(self.t, 3), "event": f"{c} hit the floor"})
            if self.record and self.t >= self.next_frame:
                self.frames.append((round(self.t, 4), self.d.qpos.copy(), self.d.mocap_quat.copy(), self.target.copy()))
                self.next_frame += 1.0 / FPS

    # ---- reading the state

    def ball(self, c):
        a, v = self.ball_q[c], self.ball_v[c]
        return self.d.qpos[a:a + 3].copy(), self.d.qvel[v:v + 3].copy()

    def inside(self, c) -> bool:
        """Inside the basket (it may still roll there), and never on the floor."""
        p, _ = self.ball(c)
        rel = p - self._basket()
        return c not in self.floored and float(self.np.hypot(rel[0], rel[1])) < BASKET_R and -0.01 < rel[2] < BASKET_H

    def in_basket(self, c) -> bool:
        """Caught: inside the basket and at rest in it."""
        return self.inside(c) and float(self.np.linalg.norm(self.ball(c)[1] - self.sv)) < 0.4

    def settled(self) -> bool:
        """Every ball has been thrown and has come to rest (in the basket or on the floor)."""
        return all(c in self.released and float(self.np.linalg.norm(self.ball(c)[1])) < 0.05 for c in self.balls)

    def state_text(self, perception: str) -> str:
        b = self._basket()
        lines = [f"t = {self.t:.2f} s. Basket (bottom centre) at ({b[0]:.2f}, {b[1]:.2f}, {b[2]:.2f}) m"
                 + (f", moving toward ({self.target[0]:.2f}, {self.target[1]:.2f}, {self.target[2]:.2f})" if float(self.np.linalg.norm(self.target - b)) > 0.01 else ", still")]
        if perception == "none":
            return lines[0]
        nxt = next((x for x in self.throws if x["color"] not in self.released), None)
        if nxt is not None:
            winding = self.t >= nxt["t"] - WINDUP_S
            lines.append(f"Person: {'winding up to throw' if winding else 'holding'} the {nxt['color']} ball.")
        for c in self.balls:
            if c not in self.released:
                continue
            p, v = self.ball(c)
            where = ("in the basket" if self.inside(c) else "on the floor" if c in self.floored and float(self.np.linalg.norm(v)) < 0.05
                     else "bouncing on the floor" if c in self.floored else "in the air")
            lines.append(f"Ball {c}: {where}, at ({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f}) m, velocity ({v[0]:.2f}, {v[1]:.2f}, {v[2]:.2f}) m/s.")
        return "\n".join(lines)



@register
class CatchEnv(CUAEnv):
    name, device = "catch", "robot"
    instructions_text = INSTRUCTIONS
    coords = "metres"

    def __init__(self, panda_dir: str | None = None, throw_at_ms: int = 8000, perception: str = "state", record_dir: str | None = None,
                 camera: str = "head"):
        self.panda = Path(panda_dir or os.environ.get("IG_PANDA_DIR", ""))
        self.throw_at_ms, self.perception, self.record_dir, self.camera = throw_at_ms, perception, record_dir, camera

    def task_ids(self):
        return list(TASKS)

    def load(self, task_id, seed=0):
        text, cfg = TASKS[task_id]
        return TaskSpec(self.name, task_id, text, copy.deepcopy(cfg),
                        meta={"throws": throws(task_id, seed, self.throw_at_ms / 1000), "seed": seed})

    def slots(self, spec):
        if spec.id == "catch_color":
            return [Slot(("color",), "red", "color", ["blue"], "one of them")]
        return []

    def open(self, specs, seed=0):
        if not (self.panda / "arm.xml").exists():
            raise RuntimeError(f"catch: no Panda model in {str(self.panda)!r} (set IG_PANDA_DIR or panda_dir: a directory with arm.xml + STLs)")
        spec = specs[0]
        if spec.meta.get("seed") != seed or "throws" not in spec.meta:  # (a spec sent over HTTP keeps its meta; a re-seeded one is re-aimed)
            spec = self.load(spec.id, seed)
        return _World(self.panda, spec, seed, record=bool(self.record_dir))

    def tools(self):
        num = {"type": "number"}
        return [ToolSpec("move_basket", "Send the basket's bottom centre to (x, y, z), metres in the robot's frame; returns at once.",
                         {"type": "object", "properties": {"x": num, "y": num, "z": num}, "required": ["x", "y", "z"]}),
                ToolSpec("wait", "Let the world run this many milliseconds (up to 1000), then look.",
                         {"type": "object", "properties": {"ms": num}, "required": ["ms"]}),
                ToolSpec("hold", "Stop the basket where it is.", {"type": "object", "properties": {}})]

    def act(self, h: _World, name, args):
        err = ""
        with h.frozen():
            if name == "move_basket":
                try:
                    want = [float(args[k]) for k in "xyz"]
                except (KeyError, TypeError, ValueError):
                    err = "move_basket needs numbers x, y, z"
                else:
                    got = [_clamp(want[0], *REACH["x"]), _clamp(want[1], *REACH["y"]), _clamp(want[2], *REACH["z"])]
                    if got != want:
                        err = f"out of reach: sent to ({got[0]:.2f}, {got[1]:.2f}, {got[2]:.2f}) instead"
                    h.target = h.np.array(got)
                    h.log.append({"t": round(h.t, 3), "event": "move", "to": [round(x, 3) for x in got]})
            elif name == "hold":
                h.target = h.sp.copy()
            elif name != "wait":
                err = f"unknown action {name}"
        if name == "wait":
            try:
                ms = _clamp(float(args.get("ms", 200)), 0, 1000)
            except (TypeError, ValueError):
                ms = 200
            time.sleep(ms / 1000)  # (the machine runs meanwhile: the backend measures the action's time)
        return self._obs(h, err)

    def observe(self, h):
        return self._obs(h)

    def snapshot(self, h):
        with h.frozen():
            return h.png(self.camera)

    def _obs(self, h, err=""):
        with h.frozen():
            return Obs(h.state_text(self.perception), h.png(self.camera), h.settled(), err)

    def check(self, h, spec, final=False):
        return self.check_all(h, [spec], final)[0]

    def check_all(self, h, specs, final=False):
        with h.frozen():
            inside = {c: h.in_basket(c) for c in h.balls}
        out = []
        for s in specs:
            want = [s.config["color"]] if "color" in s.config else s.config["want"]
            others = [c for c in h.balls if c not in want]
            out.append(float(all(inside.get(c) for c in want) and not any(inside.get(c) for c in others)))
        return out

    def pause(self, h):
        h.pause()
        return True

    def resume(self, h):
        h.resume()

    def held_ms(self, h):
        return h.held * 1000

    def close(self, h):
        try:
            self._save(h)
        finally:  # a renderer is closed on the thread that made it (the machine's): collected elsewhere, CGL hangs
            if h.renderer is not None:
                h.renderer.close()
                h.renderer = None

    def _save(self, h):
        if self.record_dir and h.frames:
            d = Path(self.record_dir)
            d.mkdir(parents=True, exist_ok=True)
            stem = h.name
            h.video(d / f"{stem}.mp4")
            import json
            (d / f"{stem}.json").write_text(json.dumps({"throws": h.throws, "log": h.log, "t_end": round(h.t, 3),
                                                        "caught": [c for c in h.balls if h.in_basket(c)]}, indent=1))

    # ---- a policy without a model (for agent/cua_reactive): the intercept from the tracker's readout

    def policy(self, spec: TaskSpec, h_text: str, memo: dict) -> list:
        """The next actions, read from the tracker's text alone (``perception="state"``): the ball to catch next; once
        it is in the air, where it will pass mid-basket height (ballistic), and the basket sent there; else wait."""
        import re
        want = [spec.config["color"]] if "color" in spec.config else list(spec.config["want"])
        balls = {m.group(1): (m.group(2), [float(x) for x in m.group(3, 4, 5)], [float(x) for x in m.group(6, 7, 8)])
                 for m in re.finditer(r"Ball (\w+): ([a-z ]+), at \(([-\d.]+), ([-\d.]+), ([-\d.]+)\) m, velocity \(([-\d.]+), ([-\d.]+), ([-\d.]+)\)", h_text)}
        for c in want:
            if c in balls and balls[c][0] == "in the air":
                p, v = balls[c][1], balls[c][2]
                zc = HOME[2] + BALL_R + 0.03  # where the ball should be when it is in the basket: just above its bottom
                # the time the ball comes down through zc: z0 + vz t - g t²/2 = zc
                a, b, cc = -0.5 * G, v[2], p[2] - zc
                disc = b * b - 4 * a * cc
                if disc < 0:
                    continue
                t = (-b - math.sqrt(disc)) / (2 * a)
                if t <= 0:
                    continue
                x, y = p[0] + v[0] * t, p[1] + v[1] * t
                goal = (round(x, 3), round(y, 3), HOME[2])
                if memo.get("goal") is None or max(abs(goal[i] - memo["goal"][i]) for i in range(2)) > 0.01:
                    memo["goal"] = goal
                    return [("move_basket", {"x": goal[0], "y": goal[1], "z": goal[2]})]
                return [("wait", {"ms": 50})]
        if all(c in balls and balls[c][0] == "in the basket" for c in want) and len(balls) == len(spec.config["balls"]):
            if not memo.get("said"):
                memo["said"] = True
                return [("say", "Got it." if len(want) == 1 else "Got both.")]
            return []
        memo["goal"] = None
        return [("wait", {"ms": 100})]
