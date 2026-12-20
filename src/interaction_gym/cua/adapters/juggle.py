"""Two robot arms passing several balls back and forth, in MuJoCo: a sustained real-time task as a CUA environment.

Two Franka Pandas stand 2 m apart, facing each other, each holding a basket; two or three juggling balls (beanbags,
which hardly bounce) start in the baskets.
The agent keeps them going: ``toss(arm)`` throws a ball resting in that arm's basket toward the other arm's rest
point (a throwing skill: the basket scoops up and the ball leaves it with the aimed velocity, give or take a few per
cent in speed and a few degrees in direction — up to 15 % (long or short: off along the lane, which keeps the lanes apart) and 3° — a basket left
where it is misses many, so a run of catches needs catching), and ``move_basket(arm, x, y, z)`` puts a
basket under a ball that is coming. With three balls there is always one in the air, a catch to make while the next
toss is due: the high-frequency side of real time. A ball on the floor ends the run.

The clock is ``catch``'s (``_Machine``): exact under ``pause`` / ``resume``, so lockstep runs the world only as long
as the simulated time — frozen while the assistant thinks in IG's data mode, running in eval mode.

Tasks: ``pass_two`` (two balls, ten catches), ``juggle_three`` (three balls, twelve), ``juggle_three_fast`` (three
balls on flatter, quicker tosses, fifteen). Coordinates: metres, x from arm ``a`` toward arm ``b``, y to ``a``'s left,
z up. Needs ``mujoco`` and the Panda's model (``IG_PANDA_DIR``), as ``catch`` does.
"""

from __future__ import annotations

import copy
import math
import os
import random
import re
import time
from pathlib import Path

from ...tools import ToolSpec
from ..adapter import CUAEnv, Obs, TaskSpec, register
from .catch import (
    A_MAX,
    BALL_R,
    BASKET_H,
    BASKET_OFF,
    BASKET_R,
    COLORS,
    DT,
    FPS,
    PEDESTAL,
    QD_MAX,
    SIZE,
    V_MAX,
    G,
    _clamp,
    _Machine,
)

GAP = 2.0  # between the two arms' bases (m)
BASES = {"a": (0.0, 0.0), "b": (GAP, 0.0)}  # x, yaw (deg): a faces +x, b faces -x
LANE = 0.09  # catch on one side, throw from the other, as passing jugglers do: a -> b flies along y = +LANE, b -> a
# along y = -LANE, so balls going opposite ways never meet in the air
HOMES = {"a": (0.5, -LANE, 1.05), "b": (GAP - 0.5, LANE, 1.05)}  # the catch points (rest points): tosses aim here
THROWS = {"a": (0.5, LANE, 1.05), "b": (GAP - 0.5, -LANE, 1.05)}  # the throw points
REACH = {"a": {"x": (0.25, 0.75), "y": (-0.45, 0.45), "z": (0.75, 1.30)},
         "b": {"x": (GAP - 0.75, GAP - 0.25), "y": (-0.45, 0.45), "z": (0.75, 1.30)}}
Q_UP = (1.355, 0.954, -1.349, -2.299, -1.945, 1.025, 1.214)  # the basket upright at the rest point, every joint ≥ 0.77 rad
# from its limits (the best of 60 random-start IK solutions): the start and the rest posture of both arms
BALL_M = 0.12  # juggling balls: beanbags (~120 g, 68 mm), which hardly bounce — a ball landing on another in a basket stays
BALL_SOLREF = ".01 2"  # (overdamped contact: no bounce)
SCOOP_S, SCOOP_UP = 0.12, 0.03  # a toss: the basket bobs up this far (gently: a second ball in it stays), and the
# tossed ball leaves it at the top (the throwing skill launches it)
COLORS = {**COLORS, "green": (0.15, 0.65, 0.25)}

TASKS = {  # id -> (instruction, config)
    "pass_two": ("Keep the two balls going back and forth between the two arms. Ten catches, and don't drop any.",
                 {"balls": ["red", "blue"], "passes": 10, "flight_s": 0.8, "gap_s": 0.6}),
    "juggle_three": ("Now three balls: keep them all going between the arms, twelve catches without a drop.",
                     {"balls": ["red", "blue", "yellow"], "passes": 12, "flight_s": 0.9, "gap_s": 0.45}),
    "juggle_three_fast": ("Three balls again, but quicker and flatter throws this time. Fifteen catches, no drops.",
                          {"balls": ["red", "blue", "yellow"], "passes": 15, "flight_s": 0.65, "gap_s": 0.45}),
}

INSTRUCTIONS = (
    "You control two robot arms, a and b, standing 2 m apart and facing each other; each holds a basket (20 cm wide, "
    "10 cm deep); the balls are juggling beanbags. The picture shows both. Coordinates are metres: x from arm a toward arm b, y to arm a's left, z up from "
    "the floor. toss(arm) throws a ball resting in that arm's basket to the other arm (aimed at its rest point, not "
    "exactly: watch where it goes); move_basket(arm, x, y, z) sends that basket's bottom centre there (arm a: x 0.25..0.75, "
    "arm b: x 1.25..1.75; y -0.45..0.45; z 0.75..1.30; top speed {v} m/s) and returns at once while it moves; hold(arm) "
    "stops it; wait(ms) lets the world run. A toss aims at the other arm's catch point: a ({ac}), b ({bc}). Two balls "
    "flying along the same line collide, so throw from the other side, as jugglers do: a from ({at}), b from ({bt}). A ball "
    "that hits the floor ends the run. Time does not wait for you: balls keep flying while you think, unless the "
    "simulation is paused for you."
).format(v=V_MAX, **{k: ", ".join(f"{x:g}" for x in p[a]) for k, p, a in
                     (("ac", HOMES, "a"), ("bc", HOMES, "b"), ("at", THROWS, "a"), ("bt", THROWS, "b"))})


def _lookat(pos, target):
    """MuJoCo camera ``xyaxes`` for a camera at ``pos`` looking at ``target`` (z up)."""
    f = [t - p for p, t in zip(pos, target)]
    n = math.sqrt(sum(x * x for x in f))
    f = [x / n for x in f]
    x = [f[1], -f[0], 0.0]  # forward × up
    n = math.sqrt(x[0] ** 2 + x[1] ** 2)
    x = [v / n for v in x]
    y = [x[1] * f[2] - x[2] * f[1], x[2] * f[0] - x[0] * f[2], x[0] * f[1] - x[1] * f[0]]
    return " ".join(f"{v:.4f}" for v in x + y)


def _arm_xml(panda: Path, p: str) -> str:
    """One Panda with its basket, every name prefixed (``a_link0``, ``a_basket``, ...): two of them in one model."""
    arm = (panda / "arm.xml").read_text()
    n = 20
    slats = "".join(
        f'<geom type="box" size=".004 {(BASKET_R + 0.004) * math.pi / n + 0.002:.4f} {BASKET_H / 2:.3f}" '
        f'pos="{(BASKET_R + 0.004) * math.cos(2 * math.pi * i / n):.4f} {(BASKET_R + 0.004) * math.sin(2 * math.pi * i / n):.4f} '
        f'{BASKET_OFF + BASKET_H / 2:.3f}" euler="0 0 {360 * i / n:.2f}" material="wicker" class="basket"/>' for i in range(n))
    basket = (f'<body name="basket"><site name="basket" pos="0 0 {BASKET_OFF}" size=".01"/>'
              f'<geom type="cylinder" size="{BASKET_R + 0.008} .004" pos="0 0 {BASKET_OFF - 0.004}" material="wicker" class="basket"/>'
              f'<geom type="cylinder" size=".03 {(BASKET_OFF - 0.06) / 2:.4f}" pos="0 0 {0.06 + (BASKET_OFF - 0.06) / 2:.4f}" '
              f'material="dark" contype="0" conaffinity="0"/>{slats}</body>')
    arm = arm.replace('<body name="left_finger"', basket + '<body name="left_finger"', 1)
    return re.sub(r'(?<![\w-])name="', f'name="{p}_', arm)


def _xml(panda: Path, balls: list[str]) -> str:
    meshes = "".join(f'<mesh name="{q.stem}" file="{q.name}"/>' for q in sorted(panda.glob("*.stl")))
    robots = "".join(
        f'<geom type="cylinder" size=".11 {PEDESTAL / 2}" pos="{x} 0 {PEDESTAL / 2}" material="dark"/>'
        f'<body name="{a}_robot" pos="{x} 0 {PEDESTAL}" euler="0 0 {yaw}">{_arm_xml(panda, a)}</body>'
        for a, (x, yaw) in {"a": (BASES["a"][0], 0), "b": (BASES["b"][0], 180)}.items())
    ball_bodies = "".join(
        f'<body name="ball_{c}" pos="0 {k} -5"><freejoint name="ball_{c}"/>'
        f'<geom name="ball_{c}" type="sphere" size="{BALL_R}" mass="{BALL_M}" rgba="{COLORS[c][0]} {COLORS[c][1]} {COLORS[c][2]} 1" '
        f'solref="{BALL_SOLREF}" friction="1 0.05 0.03" condim="6"/></body>' for k, c in enumerate(balls))  # (a beanbag does not roll)
    skin, shirt, trousers = ".80 .62 .50 1", ".55 .30 .25 1", ".20 .22 .28 1"
    px, py = GAP / 2, 1.9  # the person who asked, watching from the side
    person = "".join(f'<geom type="capsule" fromto="{a}" size="{r}" rgba="{c}" contype="0" conaffinity="0"/>' for a, r, c in (
        (f"{px + .1} {py} .05 {px + .1} {py} .85", ".065", trousers), (f"{px - .1} {py} .05 {px - .1} {py} .85", ".065", trousers),
        (f"{px} {py} .95 {px} {py} 1.38", ".17", shirt), (f"{px + .24} {py} 1.45 {px + .27} {py} .95", ".045", shirt),
        (f"{px - .24} {py} 1.45 {px - .27} {py} .95", ".045", shirt))) + \
        f'<geom type="sphere" pos="{px} {py} 1.70" size=".115" rgba="{skin}" contype="0" conaffinity="0"/>'
    over_pos, side_pos = (-0.45, -1.25, 1.95), (GAP / 2, -2.9, 1.5)
    return f"""<mujoco model="juggle">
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
    <material name="wicker" rgba=".72 .52 .28 1"/>
    {meshes}
  </asset>
  <worldbody>
    <light pos="1 -1 4" dir="0 .3 -1" diffuse=".7 .7 .7" castshadow="true"/>
    <geom name="floor" type="plane" size="8 8 .1" material="grid" solref=".004 .3" friction="0.8 0.02 0.002"/>
    {robots}
    {person}
    {ball_bodies}
    <camera name="overview" pos="{' '.join(map(str, over_pos))}" xyaxes="{_lookat(over_pos, (GAP / 2, 0, 1.0))}" fovy="62"/>
    <camera name="side" pos="{' '.join(map(str, side_pos))}" xyaxes="{_lookat(side_pos, (GAP / 2, 0, 1.15))}" fovy="50"/>
  </worldbody>
</mujoco>"""


class _Arm:
    """One Panda following its basket's set point: toward the target with a real arm's speed and acceleration,
    by damped-least-squares inverse kinematics with the basket upright and the joints' speed limits."""

    def __init__(self, w, p: str):
        np, m = w.np, w.m
        self.w, self.p = w, p
        self.qa = [m.joint(f"{p}_joint{i}").qposadr[0] for i in range(1, 8)]
        self.va = [m.joint(f"{p}_joint{i}").dofadr[0] for i in range(1, 8)]
        self.lo = np.array([m.joint(f"{p}_joint{i}").range[0] for i in range(1, 8)])
        self.hi = np.array([m.joint(f"{p}_joint{i}").range[1] for i in range(1, 8)])
        self.site = m.site(f"{p}_basket").id
        self.q = np.array(Q_UP, dtype=float)
        self.home = np.array(HOMES[p])
        self.set_q(np.zeros(7))
        for _ in range(300):
            self.ik(self.home, 1.0, free=True)
        self.sp, self.sv, self.target = self.basket(), np.zeros(3), self.home.copy()

    def basket(self):
        return self.w.d.site_xpos[self.site].copy()

    def set_q(self, qd):
        d = self.w.d
        for i, (a, v) in enumerate(zip(self.qa, self.va)):
            d.qpos[a], d.qvel[v] = self.q[i], qd[i]

    def ik(self, goal, dt, free=False):
        np, mj, m, d = self.w.np, self.w.mj, self.w.m, self.w.d
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mj.mj_jacSite(m, d, jp, jr, self.site)
        z = d.site_xmat[self.site].reshape(3, 3)[:, 2]
        e = np.concatenate([goal - self.basket(), 0.5 * np.cross(z, [0, 0, 1.0])])
        J = np.vstack([jp[:, self.va], 0.5 * jr[:, self.va]])
        JJ = J @ J.T + 0.03 ** 2 * np.eye(6)
        dq = J.T @ np.linalg.solve(JJ, e)
        dq += (np.eye(7) - J.T @ np.linalg.solve(JJ, J)) @ (0.05 * (np.array(Q_UP) - self.q))
        if free:  # (settling at reset: small steps, so it does not jump into a far posture)
            dq *= 0.1
        else:
            lim = np.array(QD_MAX) * dt
            dq = np.clip(dq, -lim, lim)
        self.q = np.clip(self.q + dq, self.lo, self.hi)
        self.set_q(dq / dt if not free else np.zeros(7))

    def track(self):
        np = self.w.np
        d = self.target - self.sp
        dist = float(np.linalg.norm(d))
        want = d / dist * min(V_MAX, math.sqrt(2 * A_MAX * dist)) if dist > 1e-6 else np.zeros(3)
        dv = want - self.sv
        n = float(np.linalg.norm(dv))
        if n > A_MAX * DT:
            dv *= A_MAX * DT / n
        self.sv = self.sv + dv
        self.sp = self.sp + self.sv * DT
        self.ik(self.sp, DT)


class _World(_Machine):
    def __init__(self, panda: Path, spec: TaskSpec, seed: int, record: bool):
        import mujoco
        import numpy as np
        self.mj, self.np = mujoco, np
        self.cfg, self.seed, self.name = spec.config, seed, f"{spec.id}_s{seed}"
        self.balls = list(spec.config["balls"])
        self.m = mujoco.MjModel.from_xml_string(_xml(panda, self.balls))
        self.d = mujoco.MjData(self.m)
        self.arms = {p: _Arm(self, p) for p in ("a", "b")}
        self.bq = {c: self.m.joint(f"ball_{c}").qposadr[0] for c in self.balls}
        self.bv = {c: self.m.joint(f"ball_{c}").dofadr[0] for c in self.balls}
        self.bg = {c: self.m.geom(f"ball_{c}").id for c in self.balls}
        self.floor = self.m.geom("floor").id
        # where each ball is: held by an arm ("a" / "b"), in the air (tossed by an arm), or on the floor
        self.state = {}
        for k, c in enumerate(self.balls):
            arm = "a" if k % 2 == 0 else "b"
            n = sum(1 for x in self.state.values() if x["at"] == arm)
            pos = self.arms[arm].basket() + np.array([0.045 * (1 if n % 2 == 0 else -1), 0.0, BALL_R + 0.004])
            a = self.bq[c]
            self.d.qpos[a:a + 3], self.d.qpos[a + 3:a + 7] = pos, (1, 0, 0, 0)
            self.state[c] = {"at": arm, "from": None}
        mujoco.mj_forward(self.m, self.d)
        self.t, self.passes, self.tosses, self.scoops = 0.0, 0, 0, {}
        self.dropped: list[str] = []
        self.frames, self.record, self.next_frame, self.renderer = [], record, 0.0, None
        self.log: list[dict] = []
        self.start_clock()

    # ---- reading the state

    def ball(self, c):
        a, v = self.bq[c], self.bv[c]
        return self.d.qpos[a:a + 3].copy(), self.d.qvel[v:v + 3].copy()

    def inside(self, c, arm) -> bool:
        p, _ = self.ball(c)
        rel = p - self.arms[arm].basket()
        return float(self.np.hypot(rel[0], rel[1])) < BASKET_R and -0.01 < rel[2] < BASKET_H

    def resting(self, c, arm) -> bool:
        return self.inside(c, arm) and float(self.np.linalg.norm(self.ball(c)[1] - self.arms[arm].sv)) < 0.4

    def over(self) -> bool:
        """A drop, or every catch made and every ball at rest in a basket."""
        return bool(self.dropped) or (self.passes >= self.cfg["passes"] and all(
            s["at"] in self.arms and self.resting(c, s["at"]) for c, s in self.state.items()))

    # ---- physics

    def toss(self, arm) -> str:
        if arm in self.scoops:
            return f"arm {arm} is already tossing"
        ready = [c for c, s in self.state.items() if s["at"] == arm and self.resting(c, arm)]
        if not ready:
            return f"no ball at rest in arm {arm}'s basket"
        a = self.arms[arm]
        self.scoops[arm] = {"ball": ready[0], "release": self.t + SCOOP_S, "back": a.target.copy()}
        lift = a.basket() + self.np.array([0.0, 0.0, SCOOP_UP])
        lift[2] = min(lift[2], REACH[arm]["z"][1])
        a.target = lift
        return ""

    def _release(self, arm, x):
        """The ball leaves the basket aimed at the other arm's rest point, with the throw's own error: first straight
        up (so it clears the rim), then, once above it, on the aimed arc for the rest of the flight (``_launch``)."""
        np = self.np
        c, other = x["ball"], "b" if arm == "a" else "a"
        rng = random.Random(f"juggle:{self.name}:{self.tosses}")
        self.tosses += 1
        T = self.cfg["flight_s"] * rng.uniform(0.95, 1.05)
        p0, _ = self.ball(c)
        aim = self.arms[other].home + np.array([0.0, 0.0, BALL_R + 0.03])
        vz = (aim[2] - p0[2]) / T + 0.5 * G * T
        b = self.bv[c]
        self.d.qvel[b:b + 3], self.d.qvel[b + 3:b + 6] = (0.0, 0.0, vz), 0
        g = self.bg[c]
        self.m.geom_contype[g] = self.m.geom_conaffinity[g] = 0  # (until it is above the rim: it does not push a ball beside it out)
        self.state[c] = {"at": "air", "from": arm, "launch": {"aim": aim, "land": self.t + T, "turn": math.radians(rng.uniform(-3, 3)),
                                                            "speed": rng.uniform(0.85, 1.15), "rim": self.arms[arm].basket()[2] + BASKET_H + BALL_R}}
        self.arms[arm].target = x["back"]
        self.log.append({"t": round(self.t, 3), "event": f"{arm} tossed {c}"})

    def _launch(self, c):
        """Above the rim: the arc that lands at the aim at the planned time, turned and scaled by the throw's error."""
        s = self.state[c]
        L = s["launch"]
        p, _ = self.ball(c)
        if p[2] < L["rim"]:
            return
        T = max(0.15, L["land"] - self.t)
        v = (L["aim"] - p) / T
        v[2] += 0.5 * G * T
        vx, vy = v[0] * math.cos(L["turn"]) - v[1] * math.sin(L["turn"]), v[0] * math.sin(L["turn"]) + v[1] * math.cos(L["turn"])
        b = self.bv[c]
        self.d.qvel[b:b + 3] = (vx * L["speed"], vy * L["speed"], v[2])
        self.m.geom_contype[self.bg[c]] = self.m.geom_conaffinity[self.bg[c]] = 1
        del s["launch"]

    def step_to(self, t_end: float):
        mj, np = self.mj, self.np
        while self.t + DT <= t_end + 1e-9:
            for p, x in list(self.scoops.items()):
                if self.t >= x["release"]:
                    del self.scoops[p]
                    self._release(p, x)
            for c, st in self.state.items():
                if "launch" in st:
                    self._launch(c)
            for a in self.arms.values():
                a.track()
            qs = {p: a.q.copy() for p, a in self.arms.items()}
            mj.mj_step(self.m, self.d)
            for p, a in self.arms.items():  # (position-controlled: contacts and gravity do not move the arms)
                a.q = qs[p]
                a.set_q(np.zeros(7))
            self.t += DT
            for i in range(self.d.ncon):
                con = self.d.contact[i]
                if self.floor in (con.geom1, con.geom2):
                    for c, g in self.bg.items():
                        if g in (con.geom1, con.geom2) and self.state[c]["at"] != "floor":
                            self.state[c] = {"at": "floor", "from": self.state[c]["from"]}
                            self.dropped.append(c)
                            self.log.append({"t": round(self.t, 3), "event": f"{c} dropped"})
            for c, s in self.state.items():
                if s["at"] == "air":
                    for arm in self.arms:
                        if "launch" not in s and self.resting(c, arm):
                            self.state[c] = {"at": arm, "from": s["from"]}
                            if arm != s["from"]:
                                self.passes += 1
                            self.log.append({"t": round(self.t, 3), "event": f"{arm} caught {c}", "passes": self.passes})
            if self.record and self.t >= self.next_frame:
                self.frames.append((round(self.t, 4), self.d.qpos.copy(), self.d.mocap_quat.copy()))
                self.next_frame += 1.0 / FPS

    def state_text(self, perception: str) -> str:
        np = self.np
        lines = [f"t = {self.t:.2f} s. Catches: {self.passes} of {self.cfg['passes']}."]
        for p, a in self.arms.items():
            b = a.basket()
            moving = float(np.linalg.norm(a.target - b)) > 0.01
            held = [c for c, s in self.state.items() if s["at"] == p]
            lines.append(f"Arm {p}: basket at ({b[0]:.2f}, {b[1]:.2f}, {b[2]:.2f}) m"
                         + (f", moving toward ({a.target[0]:.2f}, {a.target[1]:.2f}, {a.target[2]:.2f})" if moving else ", still")
                         + (", tossing" if p in self.scoops else "")
                         + f". Holding: {', '.join(c + (' (at rest)' if self.resting(c, p) else '') for c in held) or 'nothing'}.")
        if perception == "none":
            return "\n".join(lines)
        for c, s in self.state.items():
            p, v = self.ball(c)
            where = {"air": f"in the air (tossed by {s['from']})", "floor": "on the floor"}.get(s["at"], f"in arm {s['at']}'s basket")
            lines.append(f"Ball {c}: {where}, at ({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f}) m, velocity ({v[0]:.2f}, {v[1]:.2f}, {v[2]:.2f}) m/s.")
        return "\n".join(lines)


@register
class JuggleEnv(CUAEnv):
    name, device = "juggle", "robots"
    instructions_text = INSTRUCTIONS
    coords = "metres"

    def __init__(self, panda_dir: str | None = None, perception: str = "state", record_dir: str | None = None, camera: str = "overview"):
        self.panda = Path(panda_dir or os.environ.get("IG_PANDA_DIR", ""))
        self.perception, self.record_dir, self.camera = perception, record_dir, camera

    def task_ids(self):
        return list(TASKS)

    def load(self, task_id, seed=0):
        text, cfg = TASKS[task_id]
        return TaskSpec(self.name, task_id, text, copy.deepcopy(cfg), meta={"seed": seed})

    def slots(self, spec):
        return []

    def open(self, specs, seed=0):
        if not (self.panda / "arm.xml").exists():
            raise RuntimeError(f"juggle: no Panda model in {str(self.panda)!r} (set IG_PANDA_DIR or panda_dir)")
        return _World(self.panda, specs[0], seed, record=bool(self.record_dir))

    def tools(self):
        num, arm = {"type": "number"}, {"type": "string", "enum": ["a", "b"]}
        return [ToolSpec("toss", "Throw a ball resting in this arm's basket to the other arm.",
                         {"type": "object", "properties": {"arm": arm}, "required": ["arm"]}),
                ToolSpec("move_basket", "Send this arm's basket (its bottom centre) to (x, y, z), metres; returns at once.",
                         {"type": "object", "properties": {"arm": arm, "x": num, "y": num, "z": num}, "required": ["arm", "x", "y", "z"]}),
                ToolSpec("hold", "Stop this arm's basket where it is.", {"type": "object", "properties": {"arm": arm}, "required": ["arm"]}),
                ToolSpec("wait", "Let the world run this many milliseconds (up to 1000), then look.",
                         {"type": "object", "properties": {"ms": num}, "required": ["ms"]})]

    def act(self, h: _World, name, args):
        err = ""
        arm = args.get("arm")
        with h.frozen():
            if name in ("toss", "move_basket", "hold") and arm not in h.arms:
                err = f"{name} needs arm a or b"
            elif name == "toss":
                err = h.toss(arm)
            elif name == "move_basket":
                try:
                    want = [float(args[k]) for k in "xyz"]
                except (KeyError, TypeError, ValueError):
                    err = "move_basket needs numbers x, y, z"
                else:
                    r = REACH[arm]
                    got = [_clamp(want[0], *r["x"]), _clamp(want[1], *r["y"]), _clamp(want[2], *r["z"])]
                    if got != want:
                        err = f"out of reach: arm {arm} sent to ({got[0]:.2f}, {got[1]:.2f}, {got[2]:.2f}) instead"
                    if arm in h.scoops:
                        h.scoops[arm]["back"] = h.np.array(got)
                    else:
                        h.arms[arm].target = h.np.array(got)
            elif name == "hold":
                h.arms[arm].target = h.arms[arm].sp.copy()
            elif name != "wait":
                err = f"unknown action {name}"
        if name == "wait":
            try:
                ms = _clamp(float(args.get("ms", 200)), 0, 1000)
            except (TypeError, ValueError):
                ms = 200
            time.sleep(ms / 1000)
        return self._obs(h, err)

    def observe(self, h):
        return self._obs(h)

    def snapshot(self, h):
        with h.frozen():
            return h.png(self.camera, SIZE)

    def _obs(self, h, err=""):
        with h.frozen():
            return Obs(h.state_text(self.perception), h.png(self.camera, SIZE), h.over(), err)

    def check(self, h, spec, final=False):
        return self.check_all(h, [spec], final)[0]

    def check_all(self, h, specs, final=False):
        with h.frozen():
            done, dropped = h.passes, bool(h.dropped)
        return [float(done >= s.config["passes"] and not dropped) for s in specs]

    def pause(self, h):
        h.pause()
        return True

    def resume(self, h):
        h.resume()

    def held_ms(self, h):
        return h.held * 1000

    def close(self, h):
        try:
            if self.record_dir and h.frames:
                import json
                d = Path(self.record_dir)
                d.mkdir(parents=True, exist_ok=True)
                h.video(d / f"{h.name}.mp4", cameras=("side", "overview"))
                (d / f"{h.name}.json").write_text(json.dumps({"log": h.log, "passes": h.passes, "dropped": h.dropped,
                                                              "t_end": round(h.t, 3)}, indent=1))
        finally:
            if h.renderer is not None:
                h.renderer.close()
                h.renderer = None

    # ---- a policy without a model (for agent/cua_reactive)

    def policy(self, spec: TaskSpec, text: str, memo: dict) -> list:
        """From the readout alone: put each basket where its incoming ball will come down (ballistic); otherwise
        take it to its throw point when it tosses next, else to its catch point; toss on a steady rhythm (``gap_s``),
        the arms strictly in turn (a cascade: no basket gathers all the balls), while catches are still needed and
        the tossing arm has no ball arriving soon."""
        cfg = spec.config
        num = r"\(([-\d.]+), ([-\d.]+), ([-\d.]+)\)"
        mt = re.search(r"t = ([\d.]+) s\. Catches: (\d+) of (\d+)", text)
        if not mt:
            return [("wait", {"ms": 40})]
        t, caught = float(mt.group(1)), int(mt.group(2))
        arms = {m.group(1): {"at": [float(x) for x in m.group(2, 3, 4)], "tossing": ", tossing" in m.group(0),
                             "rest": m.group(5).count("(at rest)"), "held": 0 if m.group(5).startswith("nothing") else m.group(5).count(",") + 1}
                for m in re.finditer(r"Arm (\w): basket at " + num + r" m[^\n]*?\. Holding: ([^\n]*)", text)}
        balls = [(m.group(1), m.group(2), [float(x) for x in m.group(3, 4, 5)], [float(x) for x in m.group(6, 7, 8)])
                 for m in re.finditer(r"Ball (\w+): in the air \(tossed by (\w)\), at " + num + r" m, velocity " + num, text)]
        if "on the floor" in text:
            return []
        goals, arrive = memo.setdefault("goals", {}), {}
        for _, by, p, v in balls:
            to = "b" if by == "a" else "a"
            if (v[0] > 0.3) != (to == "b") or abs(v[0]) <= 0.3:
                continue  # (still rising out of the thrower's basket: not yet on its arc)
            zc = HOMES[to][2] + BALL_R + 0.03
            a_, b_, c_ = -0.5 * G, v[2], p[2] - zc
            disc = b_ * b_ - 4 * a_ * c_
            dt = (-b_ - math.sqrt(disc)) / (2 * a_) if disc >= 0 else -1.0
            if dt <= 0:  # below the catch plane already, falling into (or past) the basket: it lands now, the basket stays
                if v[2] < 0 and p[2] > HOMES[to][2] - 0.1 and abs(p[0] - HOMES[to][0]) < 0.35:
                    arrive[to] = (0.0, goals.get(to) or HOMES[to])
                continue
            if to in arrive and arrive[to][0] <= dt:
                continue
            arrive[to] = (dt, (round(p[0] + v[0] * dt, 3), round(p[1] + v[1] * dt, 3), HOMES[to][2]))

        def send(arm, g):
            old = goals.get(arm)
            if old is not None and max(abs(g[0] - old[0]), abs(g[1] - old[1]), abs(g[2] - old[2])) <= 0.01:
                return None
            goals[arm] = g
            return [("move_basket", {"arm": arm, "x": g[0], "y": g[1], "z": g[2]})]

        turn = memo.get("turn", "a")
        other = "b" if turn == "a" else "a"
        if turn in arms and other in arms and not arms[turn]["held"] and turn not in arrive and arms[other]["held"]:
            turn = memo["turn"] = other  # (its toss did not happen, or it has no ball: the other arm goes)
        more = caught + len(balls) < cfg["passes"]
        a = arms.get(turn)
        # 1. the arm whose turn it is: to its throw point and toss, if the next ball is not due before it is back (a
        # step across, a settle, the scoop and a step back: ~0.75 s; once there, the scoop and the step back: ~0.4 s)
        nxt = arrive.get(turn, (9.0,))[0]
        at_throw = a and max(abs(a["at"][i] - THROWS[turn][i]) for i in range(3)) < 0.03
        committed = memo.get("commit") == turn  # (on its way to throw: it goes on unless a ball is about to land)
        if a and a["held"] and more and not a["tossing"] and nxt > (0.42 if at_throw or committed else 0.75):
            memo["commit"] = turn
            due = t - memo.get("last_toss", -10.0) >= cfg["gap_s"]
            if at_throw and a["rest"] and due:
                memo["last_toss"], memo["turn"], memo["commit"] = t, other, None
                goals.pop(turn, None)
                return [("toss", {"arm": turn})]
            out = send(turn, THROWS[turn])
            if out:
                return out
        elif memo.get("commit") == turn:
            memo["commit"] = None  # (a ball lands before it could throw and be back: catch it first)
        # 2. a basket under every ball coming, soonest first; 3. otherwise back to the catch point
        for arm, (_, g) in sorted(arrive.items(), key=lambda x: x[1][0]):
            going = arm == turn and a and a["held"] and more and arrive[arm][0] > (0.42 if at_throw or committed else 0.75)
            if not going and not arms.get(arm, {}).get("tossing"):
                out = send(arm, g)
                if out:
                    return out
        for arm in ("a", "b"):
            if arm not in arrive and arm in arms and not arms[arm]["tossing"] and not (arm == turn and arms[arm]["held"] and more):
                out = send(arm, HOMES[arm])
                if out:
                    return out
        if caught >= cfg["passes"] and not balls:
            if not memo.get("said"):
                memo["said"] = True
                return [("say", f"That's {caught}.")]
            return []
        return [("wait", {"ms": 40})]
