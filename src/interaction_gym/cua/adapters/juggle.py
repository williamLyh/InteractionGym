"""Juggling with two robot arms, in MuJoCo: a sustained real-time task as a CUA environment.

Two Franka Pandas stand side by side, facing the same way, as a juggler's two hands; each holds a small cup. The
pattern is the cascade: each hand throws from the inside across to the other hand, which catches on the outside,
carries the ball in and throws it back, so the balls cross in the middle and trace a figure eight (the two ways fly
8 cm apart in depth, as a juggler's do a little). Three balls are the classic cascade: one always in the air, a throw
due every ~0.33 s, each timed to the ball coming down. Two balls are an exchange.

The throws are physical: ``toss(hand)`` drives the cup up along the throw's direction with a constant acceleration
and pulls it back down at the release point harder than gravity, so the ball flies out of the cup on its own contact
dynamics — at the cup's speed, give or take the stroke's own error (a few per cent in speed, a few degrees in
direction), so a hand that does not move to the ball misses many. A cup carrying a ball never accelerates downward
faster than 0.9 g (it would leave the ball behind). The third ball comes in from a feeder above the left hand
(``feed()``), falling as a ball from the top of its arc would.

The clock is ``catch``'s (``_Machine``): exact under ``pause`` / ``resume``, so lockstep runs the world only as long
as the simulated time — frozen while the assistant thinks in IG's data mode, running in eval mode.

Two bodies (``robot=``): ``g1`` (default), a Unitree G1 humanoid's upper body (MuJoCo Menagerie's model,
``IG_G1_DIR``), its two arms the hands, the agent seeing through a camera on its head; ``panda``, two Franka Pandas
side by side (``IG_PANDA_DIR``), seen from the front.

Tasks: ``juggle_two`` (two balls, twelve catches), ``juggle_three`` (three, fifteen), ``juggle_three_fast`` (three
on lower, quicker throws, fifteen). Coordinates: metres, x forward (the way both arms face), y to the left, z up.
The arms are Pandas in shape, but faster: a juggling throw leaves the cup at ~2.8-2.9 m/s, and a Panda's joints
(and its 1.7 m/s Cartesian limit) give an upright cup ~1.3-1.7 m/s, so the joints run at 3.5x a Panda's
speed limits, a fast small industrial arm's (``JOINT_SPEED``). Needs ``mujoco`` and the Panda's model
(``IG_PANDA_DIR``), as ``catch`` does.
"""

from __future__ import annotations

import copy
import math
import os
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path

from ...tools import ToolSpec
from ..adapter import CUAEnv, Obs, TaskSpec, register
from .catch import BALL_R, COLORS, DT, FPS, PEDESTAL, QD_MAX, SIZE, G, _clamp, _Machine

HANDS = ("right", "left")  # the right hand throws first
BASE_Y = 0.36  # the arms' bases at y = -/+ this (right / left), x = 0, on pedestals
CUP_R, CUP_B = 0.045, 0.012  # the cup: a 45° funnel, as juggling robots' are (mouth and floor radius, m): a ball
CUP_H = CUP_R - CUP_B  # landing in the mouth slides down to sit in the cone, centred with no play, for the throw
CUP_OFF = 0.115  # the cup's bottom along the hand's axis, past the fingertips (m)
PLANE = {"right": 0.46, "left": 0.54}  # x of the plane each hand's throws fly in: the two ways 8 cm apart in depth (more
# than a ball and a cup's mouth), as a juggler's are a little: a ball going up never meets one coming down where the
# arcs cross
CATCH = {"right": (PLANE["left"], -0.18, 0.90), "left": (PLANE["right"], 0.18, 0.90)}  # the catch points (outside)
THROW = {"right": (PLANE["right"], -0.14, 0.90), "left": (PLANE["left"], 0.14, 0.90)}  # the throw points (inside)
# (level with the catch: between a catch and the throw there is only a short step in; a three-ball cascade gives a
# hand about half a flight from its throw to its next catch, and as long again to throw)
STROKE = 0.10  # the throw stroke's length (m): from the throw point up to the release
AIM_UP = BALL_R + 0.05  # a throw aims the ball's centre this far above the catching cup's bottom (above its rim)
V_MAX, A_MAX = 2.2, 30.0  # a hand's moves: top speed (m/s), acceleration (m/s²)
BRAKE = 4.0 * G  # after the release the cup brakes its upward motion this hard (> g: the ball flies on out of it),
# keeping its sideways motion (the ball's), until the ball is clear of the rim; then it heads for its catch point
JOINT_SPEED = 3.5  # x the Panda's joint speed limits (7.6 rad/s for joints 1-4, 9.1 for 5-7): a fast small industrial
# arm's (ABB IRB 1100: 280-750 °/s, 4.9-13.1 rad/s); a Panda's own give an upright cup ~1.3-1.7 m/s, half a juggling throw
CARRY_DOWN, CARRY_SIDE = 0.9 * G, 0.85 * G  # a cup holding a ball accelerates at most this much downward and sideways
REACH = {"x": (0.35, 0.65), "z": (0.80, 1.25)}
Y_REACH = {"right": (-0.40, 0.02), "left": (-0.02, 0.40)}
FEEDER = (CATCH["left"][0], CATCH["left"][1], CATCH["left"][2] + AIM_UP + 0.60)  # where the feeder holds the third ball
Q_REST = (1.382, 0.841, -1.092, -2.244, -2.005, 0.817, 0.89)  # the right arm's posture (the left one mirrors it): cup upright at
# (0.5, -0.24, 1.0), every joint ≥ 0.64 rad from its limits there and across the hand's workspace (the best of 80
# random-start IK solutions): the posture the arm stays near (IK's null space) while it moves
BALL_M = 0.12  # beanbags (~120 g, 68 mm), which hardly bounce
BALL_SOLREF = ".004 1.5"  # (stiff enough to stay in a cup at 4 g, overdamped: no bounce)
COLORS = {**COLORS, "green": (0.15, 0.65, 0.25)}

TASKS = {  # id -> (instruction, config)
    "juggle_two": ("Juggle the two balls between the two hands: twelve catches, and don't drop any.",
                   {"balls": ["red", "blue"], "catches": 12, "flight_s": 0.6, "back_s": 0.25, "beat_s": 0.3, "spread": 0.05, "turn": 3.0}),
    "juggle_three": ("Now a three-ball cascade: feed in the third ball and keep all three going, fifteen catches with all three up, no drops.",
                     {"balls": ["red", "blue", "yellow"], "catches": 15, "flight_s": 0.6, "back_s": 0.25, "beat_s": 0.3, "spread": 0.05, "turn": 3.0}),
    "juggle_three_fast": ("Three balls again, lower and quicker this time. Fifteen catches, no drops.",
                          {"balls": ["red", "blue", "yellow"], "catches": 15, "flight_s": 0.56, "back_s": 0.24, "beat_s": 0.28, "spread": 0.05, "turn": 3.0}),
}


def _fmt(p) -> str:
    return ", ".join(f"{x:g}" for x in p)


def instructions(b) -> str:
    """What the agent is told it controls, for body ``b``."""
    return (
        "You control {who}; each holds a funnel-shaped cup (9 cm across the mouth, 3.3 cm deep) that takes one ball. The "
        "balls are beanbags. The picture is {view}. Coordinates are metres: x forward (the way the robot faces), y to the "
        "left, z up from the floor. Juggle a cascade: each hand throws from its throw point, inside (right ({rt}), left "
        "({lt})), across to the other hand's catch point, outside (right ({rc}), left ({lc})); toss(hand) makes that throw "
        "with the ball in the cup: the cup must be still, the ball settled in it; the cup swings up {s} m and the ball flies "
        "off it about 0.1 s after the call, aimed at the other catch point, not exactly: watch where it goes. "
        "move_hand(hand, x, y, z) sends that cup's bottom centre there (x {x0}..{x1}, z {z0}..{z1}; right y {ry0}..{ry1}, "
        "left y {ly0}..{ly1}; top speed {v} m/s) and returns at once while it moves; after a toss the cup comes back to its "
        "catch point by itself. feed() drops the third ball from the feeder above the left catch point (it falls about "
        "0.35 s); with three balls, catches count once all three are in play. wait(ms) lets the world run. A ball that "
        "hits the floor ends the run. Time does not wait for you: balls keep flying while you think, unless the "
        "simulation is paused for you."
    ).format(who=b.who, view=b.view, rt=_fmt(b.throw["right"]), lt=_fmt(b.throw["left"]), rc=_fmt(b.catch["right"]),
             lc=_fmt(b.catch["left"]), s=STROKE, x0=b.reach["x"][0], x1=b.reach["x"][1], z0=b.reach["z"][0],
             z1=b.reach["z"][1], ry0=b.y_reach["right"][0], ry1=b.y_reach["right"][1], ly0=b.y_reach["left"][0],
             ly1=b.y_reach["left"][1], v=V_MAX)


PRIMITIVES = (
    " The robot also has two primitives of its own, which run at its control rate (every 10 ms) without you: "
    "catch(hand) makes that hand catch on its own from then on (its cup goes under the next ball coming to it, and "
    "takes a ball it caught to its throw point; move_hand on that hand stops it), and toss(hand, when=\"top\") arms a "
    "throw that goes by itself once the ball is settled at the throw point and the ball coming to this hand is near "
    "the top of its arc (or at once, with no ball coming). The readout says which hand catches on its own and which "
    "toss is armed.")


def other(hand: str) -> str:
    return "left" if hand == "right" else "right"


def plan(hand: str, p0, flight_s: float, catch: dict | None = None):
    """A toss from the cup at ``p0``: the release point and the ball's velocity there that carries it to the other
    hand's catch point (``catch``: a body's; the Panda pair's by default) in ``flight_s``, the stroke's direction being
    that velocity's."""
    import numpy as np
    p0, aim = np.asarray(p0, float), np.array((catch or CATCH)[other(hand)]) + (0, 0, AIM_UP)
    d = np.array([0.0, 0.0, 1.0])
    for _ in range(4):
        rel = p0 + STROKE * d
        ball = rel + (0, 0, BALL_R + 0.002)
        v = (aim - ball) / flight_s
        v[2] += 0.5 * G * flight_s
        d = v / np.linalg.norm(v)
    return rel, v


def stroke_s(v) -> float:
    """The stroke's duration: from rest to ``|v|`` over ``STROKE`` at constant acceleration."""
    return 2 * STROKE / math.sqrt(sum(x * x for x in v))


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


def _mirror(q):
    """The left arm's posture for the right arm's ``q``: the mirror image in the x-z plane."""
    return tuple(-x if i in (0, 2, 4, 6) else x for i, x in enumerate(q))


def _cup_xml(off: float, pos: str = "0 0 0", stem: tuple | None = None) -> str:
    """A funnel cup as a body named ``cup``: its axis the body's z, its floor ``off`` above the body's origin, on a
    stem (``(radius, from z)``; None: none)."""
    n, tilt = 20, math.atan2(CUP_R - CUP_B, CUP_H)
    half = (math.hypot(CUP_R - CUP_B, CUP_H) / 2, (CUP_R + 0.004) * math.pi / n + 0.002)

    def quat(th):  # (about z by th, then tilted outward about the slat's own y by the funnel's angle)
        cz, sz, cy, sy = math.cos(th / 2), math.sin(th / 2), math.cos(tilt / 2), math.sin(tilt / 2)
        return f"{cz * cy:.5f} {-sz * sy:.5f} {cz * sy:.5f} {sz * cy:.5f}"

    rm = (CUP_R + CUP_B) / 2 + 0.003 * math.cos(tilt)
    slats = "".join(
        f'<geom type="box" size=".003 {half[1]:.4f} {half[0]:.4f}" pos="{rm * math.cos(2 * math.pi * i / n):.4f} '
        f'{rm * math.sin(2 * math.pi * i / n):.4f} {off + CUP_H / 2:.4f}" quat="{quat(2 * math.pi * i / n)}" material="cup" '
        f'class="cup"/>' for i in range(n))
    st = (f'<geom type="cylinder" size="{stem[0]} {(off - stem[1]) / 2:.4f}" pos="0 0 {stem[1] + (off - stem[1]) / 2:.4f}" '
          f'material="dark" contype="0" conaffinity="0"/>') if stem else ""
    return (f'<body name="cup" pos="{pos}"><site name="cup" pos="0 0 {off}" size=".01"/>'
            f'<geom type="cylinder" size="{CUP_B + 0.006} .004" pos="0 0 {off - 0.004}" material="cup" class="cup"/>{st}{slats}</body>')


def _arm_xml(panda: Path, p: str) -> str:
    """One Panda with its cup, every name prefixed (``right_link0``, ``right_cup``, ...): two of them in one model."""
    arm = (panda / "arm.xml").read_text()
    arm = arm.replace('<body name="left_finger"', _cup_xml(CUP_OFF, stem=(0.025, 0.06)) + '<body name="left_finger"', 1)
    # (the arm is driven kinematically: no joint damping to slow it inside a step, and a heavy armature, so the cup
    # meets the ball at the commanded velocity and a ball does not push the arm)
    arm = re.sub(r'damping="30" armature="\.05"', 'damping="0" armature="20"', arm)
    return re.sub(r'(?<![\w-])name="', f'name="{p}_', arm)


ASSETS = """<texture name="sky" type="skybox" builtin="gradient" rgb1=".62 .76 .92" rgb2=".95 .96 .97" width="512" height="512"/>
    <texture name="grid" type="2d" builtin="checker" rgb1=".62 .70 .56" rgb2=".58 .66 .52" width="512" height="512"/>
    <material name="grid" texture="grid" texrepeat="16 16" reflectance="0"/>
    <material name="dark" rgba=".25 .25 .27 1"/><material name="cup" rgba=".85 .45 .15 1"/>"""
CUP_CLASS = '<default class="cup"><geom solref=".004 1.5" solimp=".95 .99 .001" friction="1 .05 .01" condim="4"/></default>'


def _world_xml(body, balls: list[str], feeder: bool) -> str:
    """What every body's scene has besides the robot: the light, the floor, the balls, the feeder and the fixed cameras."""
    ball_bodies = "".join(
        f'<body name="ball_{c}" pos="0 {k} -5"><freejoint name="ball_{c}"/>'
        f'<geom name="ball_{c}" type="sphere" size="{BALL_R}" mass="{BALL_M}" rgba="{COLORS[c][0]} {COLORS[c][1]} {COLORS[c][2]} 1" '
        f'solref="{BALL_SOLREF}" friction="1 0.05 0.03" condim="6"/></body>' for k, c in enumerate(balls))  # (a beanbag does not roll)
    fx, fy, fz = body.feeder
    py = fy + 0.40  # (the post stands out to the left, clear of the pattern in the front view)
    rig = (f'<geom type="box" size=".03 .03 {(fz + 0.25) / 2:.3f}" pos="{fx} {py} {(fz + 0.25) / 2:.3f}" material="dark" contype="0" conaffinity="0"/>'
           f'<geom type="box" size=".015 {(py - fy) / 2:.3f} .015" pos="{fx} {(py + fy) / 2:.3f} {fz + 0.25:.3f}" material="dark" contype="0" conaffinity="0"/>'
           f'<geom type="cylinder" size="{BALL_R + 0.006} .11" pos="{fx} {fy} {fz + 0.13:.3f}" rgba=".75 .8 .85 .35" contype="0" conaffinity="0"/>'
           ) if feeder else ""
    cams = "".join(f'<camera name="{n}" pos="{" ".join(map(str, pos))}" xyaxes="{_lookat(pos, at)}" fovy="{fovy}"/>'
                   for n, (pos, at, fovy) in body.views.items())
    return f"""<light pos="1.5 -1 4" dir="-.3 .25 -1" diffuse=".7 .7 .7" castshadow="true"/>
    <geom name="floor" type="plane" size="8 8 .1" material="grid" solref=".004 .3" friction="0.8 0.02 0.002"/>
    {rig}{ball_bodies}{cams}"""


def _panda_xml(body, panda: Path, balls: list[str], feeder: bool) -> str:
    meshes = "".join(f'<mesh name="{q.stem}" file="{q.name}"/>' for q in sorted(panda.glob("*.stl")))
    robots = "".join(
        f'<geom type="cylinder" size=".11 {PEDESTAL / 2}" pos="0 {y} {PEDESTAL / 2}" material="dark"/>'
        f'<body name="{p}_robot" pos="0 {y} {PEDESTAL}">{_arm_xml(panda, p)}</body>'
        for p, y in (("right", -BASE_Y), ("left", BASE_Y)))
    return f"""<mujoco model="juggle">
  <compiler angle="degree" meshdir="{panda}" autolimits="true"/>
  <option timestep="{DT}" gravity="0 0 -{G}" integrator="implicitfast"/>
  <visual><global offwidth="1280" offheight="800"/><quality shadowsize="4096"/><headlight ambient=".35 .35 .35" diffuse=".4 .4 .4"/></visual>
  <default>{CUP_CLASS}</default>
  <asset>
    {ASSETS}
    <material name="white" rgba="1 1 1 1"/><material name="off_white" rgba=".90 .92 .93 1"/>
    <material name="black" rgba=".19 .19 .21 1"/><material name="green" rgba="0 .8 .1 1"/>
    <material name="light_blue" rgba=".04 .54 .78 1"/>
    {meshes}
  </asset>
  <worldbody>
    {robots}
    {_world_xml(body, balls, feeder)}
  </worldbody>
</mujoco>"""


G1_ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")


def _head_camera(name: str, pitch: float, fovy: float) -> str:
    """A camera where the G1's head RealSense sits (unitree_ros g1_description: d435_joint on torso_link), looking ahead
    and ``pitch`` radians down."""
    c, s_ = math.cos(pitch), math.sin(pitch)
    return f'<camera name="{name}" pos="0.0576235 0.01753 0.42987" xyaxes="0 -1 0 {s_:.4f} 0 {c:.4f}" fovy="{fovy}"/>'


def _g1_xml(body, g1: Path, balls: list[str], feeder: bool) -> str:
    """MuJoCo Menagerie's Unitree G1 (29 DoF) standing still, its base, legs and waist fixed, its arms driven
    kinematically (no damping, a heavy armature, no friction loss: they move as commanded and a ball does not push
    them), a cup on the back of each hand, and two head cameras: ``ego``, the juggler's (level and 112° high, from the
    hands to the top of the arcs: the stock mount looks 47.6° down), and ``ego_stock``, the stock RealSense colour camera (42° high) pitched 47.6° down at the hands."""
    x = (g1 / "g1.xml").read_text()
    x = x.replace('meshdir="assets"', f'meshdir="{g1}/assets"')
    x = re.sub(r"<freejoint[^>]*/>", "", x)
    x = re.sub(r"<(actuator|sensor|keyframe)>.*?</\1>", "", x, flags=re.DOTALL)
    arm = re.compile(r"(left|right)_(" + "|".join(G1_ARM) + r")_joint$")
    x = re.sub(r'<joint name="([a-z_]+)"([^>]*)/>',
               lambda m: f'<joint name="{m.group(1)}"{m.group(2)} damping="0" armature="20" frictionloss="0"/>' if arm.match(m.group(1)) else "", x)
    for h in ("left", "right"):  # (the cup on a 6 cm stem on the back of the hand, its rim clear of the wrist: its axis up when the forearm points ahead)
        x = x.replace(f'mesh="{h}_rubber_hand"/>', f'mesh="{h}_rubber_hand"/>' + _cup_xml(0.035, "0.07 0 0.03", stem=(0.012, 0.0)).replace(
            'name="cup"', f'name="{h}_cup"'), 1)
    x = x.replace('<body name="left_shoulder_pitch_link"', _head_camera("ego", *body.ego) + _head_camera("ego_stock", 0.8307767, 42)
                  + '<body name="left_shoulder_pitch_link"', 1)
    x = x.replace('<option integrator="implicitfast"/>', f'<option timestep="{DT}" gravity="0 0 -{G}" integrator="implicitfast"/>'
                  '<visual><global offwidth="1280" offheight="800"/><quality shadowsize="4096"/>'
                  '<headlight ambient=".35 .35 .35" diffuse=".4 .4 .4"/></visual>')
    x = x.replace("<default>", f"<default>{CUP_CLASS}", 1)
    x = x.replace("<asset>", f"<asset>{ASSETS}", 1)
    return x.replace("</worldbody>", _world_xml(body, balls, feeder) + "</worldbody>")


@dataclass
class Body:
    """A juggling robot: its two hands' points and reach, its arms' joints and speed limits, its cameras, its model."""

    name: str
    who: str  # (for the instructions: what the agent controls)
    view: str  # (for the instructions: what its picture is)
    plane: dict
    catch: dict
    throw: dict
    reach: dict
    y_reach: dict
    joints: dict  # hand -> its arm's joint names
    rest: dict  # hand -> the posture its arm stays near (inverse kinematics' null space)
    qd_max: tuple  # each arm joint's speed limit (rad/s)
    camera: str  # the agent's camera
    video: tuple  # the recording's cameras
    views: dict  # the fixed cameras: name -> (pos, look-at, fovy)
    model_env: str  # the environment variable with the model's directory
    model_file: str  # a file that must be in it
    xml: object = None  # (body, model dir, balls, feeder) -> MJCF
    ego: tuple = ()  # the head camera: (pitch down, rad; fovy, °)
    tasks: dict = None  # task id -> its config's values for this body (its arms' own timing)
    stroke_up: float = 0.12  # how hard the cup is held upright during a throw (low: it may tilt, which the Pandas need for
    # speed; high: a cup on a stem does not swing and add to the throw)

    @property
    def feeder(self):
        c = self.catch["left"]
        return (c[0], c[1], c[2] + AIM_UP + 0.60)


PANDA = Body(
    "panda", "two robot arms standing side by side as a juggler's right and left hands", "the view from the front",
    PLANE, CATCH, THROW, REACH, Y_REACH,
    {h: [f"{h}_joint{i}" for i in range(1, 8)] for h in HANDS}, {"right": Q_REST, "left": _mirror(Q_REST)},
    tuple(q * JOINT_SPEED for q in QD_MAX), "front", ("front", "side"),
    {"front": ((2.1, 0.0, 1.2), (0.4, 0, 1.05), 45), "side": ((1.55, -1.75, 1.55), (0.35, 0, 1.1), 45)},
    "IG_PANDA_DIR", "arm.xml", _panda_xml)

G1_Z = 0.953  # the cups' height at the catch and throw points (the hands at 0.93: where their arms throw fastest)
G1_PLANE = {"right": 0.23, "left": 0.31}  # (as the Pandas': the two ways 8 cm apart in depth; close to the body, where
# its short arms throw fastest: an upright cup reaches ~3.5 m/s at x 0.23-0.29, 3.2 at 0.32, 2.5 at 0.35)
_G1_R = (-0.267, -0.787, 0.837, 0.192, 0.828, -0.485, 0.727)  # the right arm at its throw point, cup upright: of 200
# random-start IK solutions, the one whose joints (within the G1's own speed limits) give the cup the fastest throw, 3.5
# m/s (a linear program over the joint speeds; the zero posture, forearm ahead: 2.3), every joint ≥ 0.89 rad from its
# limits; the left arm, likewise at its own throw point (3.3 m/s), as the mirror image of a right arm's posture:
_G1_L = tuple(-q if i in (1, 2, 4, 6) else q for i, q in enumerate((-0.453, -0.386, 0.361, 0.666, 0.542, -0.31, 0.928)))
G1 = Body(
    "g1", "a humanoid robot's two arms (a Unitree G1 standing still), its right and left hands",
    "what the camera on its head sees", G1_PLANE,
    {"right": (G1_PLANE["left"], -0.20, G1_Z), "left": (G1_PLANE["right"], 0.20, G1_Z)},
    {"right": (G1_PLANE["right"], -0.12, G1_Z), "left": (G1_PLANE["left"], 0.12, G1_Z)},
    {"x": (0.15, 0.42), "z": (0.87, 1.17)}, {"right": (-0.32, 0.02), "left": (-0.02, 0.32)},
    {h: [f"{h}_{j}_joint" for j in G1_ARM] for h in HANDS},
    {"right": _G1_R, "left": _G1_L},  # (a mirror image: the roll and yaw joints change sign)
    # the arm joints' speed: 14.3 rad/s (shoulders, elbow, wrist roll; Unitree's G1 sheet, its lowest), 15.3 (wrist
    # pitch and yaw, W4010 motors; unitree_rl_lab) — the G1's own, ~6x a Panda's: fast enough to juggle unaided
    (14.3, 14.3, 14.3, 14.3, 14.3, 15.3, 15.3), "ego", ("ego", "front"),
    {"front": ((1.35, 0.0, 1.25), (0.2, 0, 1.15), 55), "side": ((1.1, -1.2, 1.45), (0.25, 0, 1.15), 50)},
    "IG_G1_DIR", "g1.xml", _g1_xml, ego=(0.0, 112), stroke_up=0.5,
    # (its arms come back from a throw more slowly than the Pandas': the elbow is at its speed limit; a longer margin
    # for the way back, and with three balls a longer flight so the carry and the throw still fit)
    tasks={"juggle_two": {"back_s": 0.28}, "juggle_three": {"flight_s": 0.64, "back_s": 0.28},
           "juggle_three_fast": {"flight_s": 0.6, "back_s": 0.28}})  
BODIES = {"g1": G1, "panda": PANDA}

class _Arm:
    """One arm following its cup's set point by damped-least-squares inverse kinematics (cup upright, the joints'
    speed limits): a move goes toward the target with the hand's top speed and acceleration; a toss is a straight
    stroke at constant acceleration to the release, a brake, then back to the catch point."""

    def __init__(self, w, p: str):
        np, m = w.np, w.m
        self.w, self.p = w, p
        b = w.body
        self.qa = [m.joint(j).qposadr[0] for j in b.joints[p]]
        self.va = [m.joint(j).dofadr[0] for j in b.joints[p]]
        self.lo = np.array([m.joint(j).range[0] for j in b.joints[p]])
        self.hi = np.array([m.joint(j).range[1] for j in b.joints[p]])
        self.qd_max = np.array(b.qd_max)
        self.site = m.site(f"{p}_cup").id
        self.home = np.array(b.catch[p])
        self.rest = np.array(b.rest[p], dtype=float)
        self.yaw = None
        self.q = self.rest.copy()
        self.set_q(np.zeros(7))
        for _ in range(1000):
            self.ik(self.home, 1.0, free=True)
        self.sp, self.sv, self.target = self.cup(), np.zeros(3), self.home.copy()
        self.yaw = w.d.site_xmat[self.site].reshape(3, 3)[:, 0].copy()
        self.stroke = None  # a toss in progress: {"t0", "T", "p0", "a" (vector), "ball", "v"}
        self.braking, self.carrying, self.qd_peak = None, False, np.zeros(7)

    def cup(self):
        return self.w.d.site_xpos[self.site].copy()

    def set_q(self, qd):
        d = self.w.d
        for i, (a, v) in enumerate(zip(self.qa, self.va)):
            d.qpos[a], d.qvel[v] = self.q[i], qd[i]

    def ik(self, goal, dt, free=False, w_up=0.5):
        np, mj, m, d = self.w.np, self.w.mj, self.w.m, self.w.d
        q0 = self.q.copy()
        for _ in range(1 if free else 2):
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
            mj.mj_jacSite(m, d, jp, jr, self.site)
            R = d.site_xmat[self.site].reshape(3, 3)
            if free or self.yaw is None:  # (upright; the heading free while settling, then held: a cup spinning about
                rot = np.cross(R[:, 2], [0, 0, 1.0])  # its axis would roll the ball out of it)
            else:
                rot = np.cross(R[:, 2], [0, 0, 1.0]) + 0.5 * np.cross(R[:, 0], self.yaw)
            e = np.concatenate([goal - self.cup(), w_up * rot])
            J = np.vstack([jp[:, self.va], w_up * jr[:, self.va]])
            JJ = J @ J.T + 0.02 ** 2 * np.eye(6)
            dq = J.T @ np.linalg.solve(JJ, e)
            dq += (np.eye(7) - np.linalg.pinv(J) @ J) @ (0.05 * (self.rest - self.q))  # (toward its rest posture
            # in the exact null space: with the damped one the pull leaks into the cup's position, a cm off far from rest)
            if free:  # (settling at reset: small steps, so it does not jump into a far posture)
                dq *= 0.1
            self.q = np.clip(self.q + dq, self.lo, self.hi)
            self.set_q(np.zeros(7))
        if not free:  # (the joints' speed limits: the whole step scaled down, so the cup keeps its direction)
            step = self.q - q0
            step *= min(1.0, float(np.min(self.qd_max * dt / np.maximum(np.abs(step), 1e-12))))
            self.q = q0 + step
            self.qd_peak = np.maximum(self.qd_peak, np.abs(step) / dt)
            self.set_q(step / dt)
            if self.yaw is not None:  # (the heading it resists turning away from is where it pointed a step ago: no
                mj.mj_kinematics(m, d)  # spin, but no fixed heading for a far reach to fight either)
                self.yaw = d.site_xmat[self.site].reshape(3, 3)[:, 0].copy()

    def toss(self, t, ball, flight_s, spread, turn):
        np = self.w.np
        _, v = plan(self.p, self.sp, flight_s, self.w.body.catch)
        c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
        v = np.array([v[0] * c - v[1] * s, v[0] * s + v[1] * c, v[2]]) * (1 + spread)  # (the stroke's own error)
        d = v / np.linalg.norm(v)
        a = float(v @ v) / (2 * STROKE)
        self.stroke = {"t0": t, "T": stroke_s(v), "p0": self.sp.copy(), "a": a * d, "ball": ball, "v": v}
        self.target = self.home.copy()

    def track(self, t):
        np = self.w.np
        if self.stroke is not None:
            s = self.stroke
            tau = min(t + DT - s["t0"], s["T"])
            self.sp, self.sv = s["p0"] + 0.5 * s["a"] * tau * tau, s["a"] * tau
            if tau >= s["T"]:
                self.stroke, self.braking = None, s["ball"]
                self.w.released(self.p, s)
        elif self.braking:
            self.sv = self.sv - np.array([0.0, 0.0, min(BRAKE * DT, max(self.sv[2], 0.0))])
            clear = self.w.ball(self.braking)[0][2] - self.cup()[2] > CUP_H + BALL_R + 0.005
            if clear or self.sv[2] <= 0:
                self.braking = None if clear else self.braking
                if self.sv[2] <= 0:
                    self.sv[:] = 0.0  # (stopped at the top: waits there the moment the ball needs to clear)
            self.sp = self.sp + self.sv * DT
        else:
            d = self.target - self.sp
            dist = float(np.linalg.norm(d))
            brake = A_MAX  # (limited while carrying a ball: braking an upward move is a downward acceleration)
            if self.carrying and dist > 1e-6:
                brake = min(A_MAX, CARRY_SIDE * dist / max(math.hypot(d[0], d[1]), 1e-9))
                if d[2] > 0:
                    brake = min(brake, CARRY_DOWN * dist / d[2])
            want = d / dist * min(V_MAX, math.sqrt(2 * brake * dist)) if dist > 1e-6 else np.zeros(3)
            dv = want - self.sv
            n = float(np.linalg.norm(dv))
            if n > A_MAX * DT:
                dv *= A_MAX * DT / n
            if self.carrying:  # (a cup with a ball in it neither drops away from the ball nor slings it out sideways)
                dv[2] = max(dv[2], -CARRY_DOWN * DT)
                side = math.hypot(dv[0], dv[1])
                if side > CARRY_SIDE * DT:
                    dv[:2] *= CARRY_SIDE * DT / side
            self.sv = self.sv + dv
            self.sp = self.sp + self.sv * DT
        self.ik(self.sp, DT, w_up=self.w.body.stroke_up if self.stroke is not None else 0.5)

    def busy(self) -> bool:
        return self.stroke is not None or self.braking is not None


class _World(_Machine):
    def __init__(self, body: Body, model_dir: Path, spec: TaskSpec, seed: int, record: bool):
        import mujoco
        import numpy as np
        self.mj, self.np, self.body = mujoco, np, body
        self.cfg, self.seed, self.name = spec.config, seed, f"{spec.id}_s{seed}"
        self.balls = list(spec.config["balls"])
        self.feeder = len(self.balls) > 2
        self.m = mujoco.MjModel.from_xml_string(body.xml(body, model_dir, self.balls, self.feeder))
        self.d = mujoco.MjData(self.m)
        self.arms = {p: _Arm(self, p) for p in HANDS}
        self.bq = {c: self.m.joint(f"ball_{c}").qposadr[0] for c in self.balls}
        self.bv = {c: self.m.joint(f"ball_{c}").dofadr[0] for c in self.balls}
        self.bg = {c: self.m.geom(f"ball_{c}").id for c in self.balls}
        self.floor = self.m.geom("floor").id
        # where each ball is: in a hand's cup, "air" (thrown by "from"), "feeder", or "floor"
        self.state = {}
        for k, c in enumerate(self.balls):
            if k < 2:
                self._put(c, self.arms[HANDS[k]].cup() + np.array([0.0, 0.0, BALL_R + 0.002]))
                self.state[c] = {"at": HANDS[k], "from": None}
            else:
                self._put(c, np.array(self.body.feeder))
                self.state[c] = {"at": "feeder", "from": None}
                self.m.geom_contype[self.bg[c]] = self.m.geom_conaffinity[self.bg[c]] = 0
        mujoco.mj_forward(self.m, self.d)
        self.t, self.catches, self.tosses, self.done_at = 0.0, 0, 0, None
        self.dropped: list[str] = []
        self.idle = {c: 0.0 for c in self.balls}
        # the body's primitives: a hand that catches on its own (to the next ball coming, then the ball to its throw
        # point), a toss armed to go when the ball coming to that hand is near the top of its arc
        self.auto, self.armed, self.n = {p: False for p in HANDS}, {p: False for p in HANDS}, 0
        self.frames, self.record, self.next_frame, self.renderer = [], record, 0.0, None
        self.log: list[dict] = []
        self.start_clock()

    def _put(self, c, pos):
        a, v = self.bq[c], self.bv[c]
        self.d.qpos[a:a + 3], self.d.qpos[a + 3:a + 7] = pos, (1, 0, 0, 0)
        self.d.qvel[v:v + 6] = 0

    # ---- reading the state

    def ball(self, c):
        a, v = self.bq[c], self.bv[c]
        return self.d.qpos[a:a + 3].copy(), self.d.qvel[v:v + 3].copy()

    def inside(self, c, hand) -> bool:
        p, _ = self.ball(c)
        rel = p - self.arms[hand].cup()
        return float(self.np.hypot(rel[0], rel[1])) < CUP_R and -0.01 < rel[2] < CUP_H + BALL_R

    def resting(self, c, hand) -> bool:
        return self.inside(c, hand) and float(self.np.linalg.norm(self.ball(c)[1] - self.arms[hand].sv)) < 0.3

    def over(self) -> bool:
        """A drop, or the catches made (the pattern still going: three balls do not come to rest in two cups)."""
        return bool(self.dropped) or self.done_at is not None

    # ---- physics

    def toss(self, hand) -> str:
        a = self.arms[hand]
        if a.busy():
            return f"the {hand} hand is already tossing"
        ready = [c for c, s in self.state.items() if s["at"] == hand and self.resting(c, hand)]
        if not ready:
            return f"no ball settled in the {hand} cup"
        if float(self.np.linalg.norm(a.sv)) > 0.25:
            return f"the {hand} cup is still moving"
        rng = random.Random(f"juggle:{self.name}:{self.tosses}")
        self.tosses += 1
        a.toss(self.t, ready[0], self.cfg["flight_s"], rng.uniform(-1, 1) * self.cfg["spread"],
               rng.uniform(-1, 1) * self.cfg["turn"])
        a.carrying = False
        return ""

    def released(self, hand, s):
        """The stroke is at its release: from here the cup brakes and the ball flies on by itself."""
        c = s["ball"]
        self.state[c] = {"at": "air", "from": hand}
        self.log.append({"t": round(self.t, 3), "event": f"{hand} tossed {c}", "v_cup": [round(float(x), 3) for x in self.arms[hand].sv],
                         "v_planned": [round(float(x), 3) for x in s["v"]]})

    def move(self, hand, want) -> str:
        """Send that cup to ``want`` (x, y, z), within its reach; the error if it was out of it."""
        r, yr = self.body.reach, self.body.y_reach[hand]
        got = [_clamp(want[0], *r["x"]), _clamp(want[1], *yr), _clamp(want[2], *r["z"])]
        self.arms[hand].target = self.np.array(got)
        return "" if got == list(want) else f"out of reach: the {hand} cup sent to ({got[0]:.2f}, {got[1]:.2f}, {got[2]:.2f}) instead"

    def feed(self) -> str:
        fed = [c for c, s in self.state.items() if s["at"] == "feeder"]
        if not fed:
            return "the feeder is empty"
        c = fed[0]
        self.m.geom_contype[self.bg[c]] = self.m.geom_conaffinity[self.bg[c]] = 1
        self.state[c] = {"at": "air", "from": "feeder"}
        self.log.append({"t": round(self.t, 3), "event": f"fed {c}"})
        return ""

    def step_to(self, t_end: float):
        mj, np = self.mj, self.np
        while self.t + DT <= t_end + 1e-9:
            for c, s in self.state.items():
                if s["at"] == "feeder":
                    self._put(c, np.array(self.body.feeder))
            for a in self.arms.values():
                a.track(self.t)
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
                            self._drop(c)
            for c, s in self.state.items():
                if s["at"] == "air":
                    for hand in self.arms:
                        if hand != s["from"] and self.resting(c, hand):
                            self.state[c] = {"at": hand, "from": s["from"]}
                            if s["from"] in self.arms and not any(x["at"] == "feeder" for x in self.state.values()):
                                self.catches += 1  # (with a feeder, the catches count once every ball is in play)
                                if self.catches >= self.cfg["catches"] and self.done_at is None and not self.dropped:
                                    self.done_at = self.t
                            self.log.append({"t": round(self.t, 3), "event": f"{hand} caught {c}", "catches": self.catches})
                    p, v = self.ball(c)
                    # (stuck somewhere that is not a cup — on an arm, on the other cup's rim — is a drop too)
                    self.idle[c] = self.idle[c] + DT if float(np.linalg.norm(v)) < 0.05 else 0.0
                    if self.idle[c] > 0.5 and self.state[c]["at"] == "air":
                        self._drop(c)
            for p, a in self.arms.items():  # (a ball in the cup, caught or still landing: the cup carries it gently)
                a.carrying = any(s["at"] in (p, "air") and self.inside(c, p) for c, s in self.state.items())
            self.n += 1
            if self.n % 5 == 0 and (any(self.auto.values()) or any(self.armed.values())):
                self._reflexes()
            if self.record and self.t >= self.next_frame:
                self.frames.append((round(self.t, 4), self.d.qpos.copy(), self.d.mocap_quat.copy()))
                self.next_frame += 1.0 / FPS

    def incoming(self, hand):
        """The next ball coming down to this hand, from the tracker: (seconds until it is at the cup's rim, where)."""
        np, b = self.np, self.body
        best = None
        for c, s in self.state.items():
            if s["at"] != "air" or s["from"] == hand or (s["from"] == "feeder" and hand != "left"):
                continue
            p, v = self.ball(c)
            zc = b.catch[hand][2] + AIM_UP
            disc = v[2] * v[2] + 2 * G * (p[2] - zc)
            if disc < 0:
                continue
            dt = (v[2] + math.sqrt(disc)) / G
            if dt <= 0 or v[2] > 0 and p[2] < zc and abs(v[1]) < 0.05:
                continue
            if best is None or dt < best[0]:
                best = (dt, np.array([p[0] + v[0] * dt, p[1] + v[1] * dt, b.catch[hand][2]]))
        return best

    def _reflexes(self):
        np, b = self.np, self.body
        for hand, a in self.arms.items():
            if a.busy():
                continue
            held = [c for c, s in self.state.items() if s["at"] == hand]
            inc = self.incoming(hand)
            if self.auto[hand]:
                if held:
                    goal = b.throw[hand]
                elif inc is not None:
                    goal = inc[1] if inc[0] > 0.02 else a.target  # (about to land: the cup stays)
                else:
                    goal = b.catch[hand]
                self.move(hand, list(goal))
            if self.armed[hand] and held and self.resting(held[0], hand) and float(np.linalg.norm(a.sv)) < 0.05 \
                    and float(np.linalg.norm(a.cup() - np.array(b.throw[hand]))) < 0.015:
                lead = stroke_s(plan(hand, b.throw[hand], self.cfg["flight_s"], b.catch)[1])
                quiet = not any(x["at"] == "air" for x in self.state.values()) and not any(x.busy() for x in self.arms.values())
                if (inc is not None and inc[0] <= self.cfg["back_s"] + lead) or (inc is None and quiet):  # (with nothing
                    # coming, only into a quiet air: one hand starts, the other then waits for that ball)
                    self.armed[hand] = False
                    self.toss(hand)

    def _drop(self, c):
        self.state[c] = {"at": "floor", "from": self.state[c]["from"]}
        self.dropped.append(c)
        self.log.append({"t": round(self.t, 3), "event": f"{c} dropped"})

    def state_text(self, perception: str) -> str:
        np = self.np
        lines = [f"t = {self.t:.2f} s. Catches: {self.catches} of {self.cfg['catches']}."]
        for p, a in self.arms.items():
            b = a.cup()
            still = not a.busy() and float(np.linalg.norm(a.sv)) < 0.05 and float(np.linalg.norm(a.target - b)) < 0.01
            held = [c for c, s in self.state.items() if s["at"] == p]
            lines.append(f"Hand {p}: cup at ({b[0]:.2f}, {b[1]:.2f}, {b[2]:.2f}) m"
                         + (", tossing" if a.busy() else ", still" if still else
                            f", moving toward ({a.target[0]:.2f}, {a.target[1]:.2f}, {a.target[2]:.2f})")
                         + f"; holding: {', '.join(c + (' (settled)' if self.resting(c, p) else '') for c in held) or 'nothing'}."
                         + (" It catches on its own." if self.auto[p] else "") + (" Its toss is armed." if self.armed[p] else ""))
        if self.feeder:
            fed = [c for c, s in self.state.items() if s["at"] == "feeder"]
            lines.append(f"Feeder: {'holding ' + fed[0] if fed else 'empty'}.")
        if perception == "none":
            return "\n".join(lines)
        for c, s in self.state.items():
            if s["at"] in self.arms or s["at"] == "feeder":
                continue
            p, v = self.ball(c)
            where = {"air": f"in the air ({'from the feeder' if s['from'] == 'feeder' else 'thrown by ' + str(s['from'])})",
                     "floor": "on the floor"}[s["at"]]
            lines.append(f"Ball {c}: {where}, at ({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f}) m, velocity ({v[0]:.2f}, {v[1]:.2f}, {v[2]:.2f}) m/s.")
        return "\n".join(lines)


@register
class JuggleEnv(CUAEnv):
    name, device = "juggle", "robots"

    @property
    def instructions_text(self):
        return instructions(self.body) + (PRIMITIVES if self.primitives else "")
    coords = "metres"

    def __init__(self, robot: str = "g1", model_dir: str | None = None, panda_dir: str | None = None, perception: str = "state",
                 record_dir: str | None = None, camera: str | None = None, primitives: bool = False):
        self.body, self.primitives = BODIES[robot], primitives
        self.dir = Path(model_dir or (panda_dir if robot == "panda" else None) or os.environ.get(self.body.model_env, ""))
        self.perception, self.record_dir, self.camera = perception, record_dir, camera or self.body.camera

    def task_ids(self):
        return list(TASKS)

    def load(self, task_id, seed=0):
        text, cfg = TASKS[task_id]
        cfg = {**copy.deepcopy(cfg), **(self.body.tasks or {}).get(task_id, {})}
        return TaskSpec(self.name, task_id, text, cfg, meta={"seed": seed})

    def slots(self, spec):
        return []

    def open(self, specs, seed=0):
        b = self.body
        if not (self.dir / b.model_file).exists():
            raise RuntimeError(f"juggle: no {b.name} model in {str(self.dir)!r} (set {b.model_env} or model_dir)")
        return _World(b, self.dir, specs[0], seed, record=bool(self.record_dir))

    def tools(self):
        num, hand = {"type": "number"}, {"type": "string", "enum": list(HANDS)}
        if self.primitives:
            toss = [ToolSpec("toss", "Throw the ball settled in this hand's still cup across to the other hand: now, or (when: top) "
                             "armed to go by itself once it is ready and the ball coming to this hand is near the top of its arc.",
                             {"type": "object", "properties": {"hand": hand, "when": {"type": "string", "enum": ["now", "top"]}},
                              "required": ["hand"]}),
                    ToolSpec("catch", "This hand catches on its own from now on: its cup goes under the next ball coming to it, "
                             "and takes a ball it caught to its throw point (until you move it yourself).",
                             {"type": "object", "properties": {"hand": hand}, "required": ["hand"]})]
        else:
            toss = [ToolSpec("toss", "Throw the ball settled in this hand's still cup across to the other hand.",
                             {"type": "object", "properties": {"hand": hand}, "required": ["hand"]})]
        return toss + [
            ToolSpec("move_hand", "Send this hand's cup (its bottom centre) to (x, y, z), metres; returns at once.",
                     {"type": "object", "properties": {"hand": hand, "x": num, "y": num, "z": num}, "required": ["hand", "x", "y", "z"]}),
            ToolSpec("feed", "Drop the third ball from the feeder above the left catch point.", {"type": "object", "properties": {}}),
            ToolSpec("wait", "Let the world run this many milliseconds (up to 1000), then look.",
                     {"type": "object", "properties": {"ms": num}, "required": ["ms"]})]

    def act(self, h: _World, name, args):
        err = ""
        hand = args.get("hand")
        with h.frozen():
            if name in ("toss", "move_hand", "catch") and hand not in h.arms:
                err = f"{name} needs hand right or left"
            elif name == "toss" and args.get("when") == "top" and self.primitives:
                h.armed[hand] = True
            elif name == "toss":
                err = h.toss(hand)
            elif name == "catch" and self.primitives:
                h.auto[hand] = True
            elif name == "feed":
                err = h.feed() if h.feeder else "there is no feeder in this task"
            elif name == "move_hand":
                try:
                    want = [float(args[k]) for k in "xyz"]
                except (KeyError, TypeError, ValueError):
                    err = "move_hand needs numbers x, y, z"
                else:
                    h.auto[hand] = False  # (moved by hand: no longer on its own)
                    err = h.move(hand, want)
            elif name != "wait":
                err = f"unknown action {name}"
        ms = 0.0  # (a command is immediate; the picture's rendering is the simulator's time, not the world's)
        if name == "wait":
            try:
                ms = _clamp(float(args.get("ms", 200)), 0, 1000)
            except (TypeError, ValueError):
                ms = 200.0
            time.sleep(ms / 1000)
        obs = self._obs(h, err)
        obs.ms = ms  # (the action's duration on the machine: tool_world's latency_ms "measured" takes it as is)
        return obs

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
            done = h.done_at is not None  # (the catches made before any drop)
        return [float(done) for _ in specs]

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
                h.video(d / f"{h.name}.mp4", cameras=self.body.video)
                (d / f"{h.name}.json").write_text(json.dumps({"log": h.log, "catches": h.catches, "dropped": h.dropped,
                                                              "done_at": h.done_at, "t_end": round(h.t, 3)}, indent=1))
        finally:
            if h.renderer is not None:
                h.renderer.close()
                h.renderer = None

    # ---- a policy without a model (for agent/cua_reactive)

    def policy(self, spec: TaskSpec, text: str, memo: dict) -> list:
        if self.primitives:
            return self._policy_primitives(spec, text, memo)
        return self._policy_moves(spec, text, memo)

    def _policy_primitives(self, spec: TaskSpec, text: str, memo: dict) -> list:
        """With the body's primitives: both hands catch on their own; a hand holding a ball arms its toss for the top of
        the incoming arc (the right hand's first: it starts); the feeder's ball goes in once the left hand's toss is
        armed, its ball settled at its throw point, and no ball is coming to it. One call per decision, as a model would make them."""
        mt = re.search(r"t = ([\d.]+) s\. Catches: (\d+) of (\d+)", text)
        if not mt:
            return [("wait", {"ms": 0})]
        if "on the floor" in text:
            return []
        caught = int(mt.group(2))
        if caught >= spec.config["catches"]:
            if not memo.get("said"):
                memo["said"] = True
                return [("say", f"That's {caught}.")]
            return []
        lines = {m.group(1): m.group(0) for m in re.finditer(r"Hand (\w+): [^\n]*", text)}
        for hand in HANDS:
            if hand in lines and "catches on its own" not in lines[hand]:
                return [("catch", {"hand": hand})]
        if not memo.get("started"):
            memo["started"] = True
            return [("toss", {"hand": "right", "when": "top"})]
        for hand in HANDS:
            ln = lines.get(hand, "")
            if "holding: nothing" not in ln and "toss is armed" not in ln and ", tossing" not in ln:
                memo["tossed"] = memo.get("tossed", 0) + 1
                return [("toss", {"hand": hand, "when": "top"})]
        left = lines.get("left", "")
        if "Feeder: holding" in text and "toss is armed" in left and ", still" in left and "(settled)" in left \
                and "thrown by right" not in text and memo.get("tossed", 0) >= 2:  # (the fed ball comes down as a thrown one would: the left hand's
            return [("feed", {})]  # armed toss goes as it falls, and the hand is back to catch it)
        return [("wait", {"ms": 0})]

    def _policy_moves(self, spec: TaskSpec, text: str, memo: dict) -> list:
        """The cascade from the readout alone, timed as a juggler times it: a hand holding a settled ball in its
        still cup at its throw point tosses when the ball coming to it is near the top of its arc (``back_s`` before
        it lands); with no ball in the air the hands take turns. A hand holding a ball carries it to its throw
        point; a hand with a ball coming goes to where it will come down (ballistic); otherwise it waits at its catch
        point. The feeder's ball goes in when the left hand is ready to throw and nothing else is coming to it."""
        cfg = spec.config
        CATCH, THROW = self.body.catch, self.body.throw
        num = r"\(([-\d.]+), ([-\d.]+), ([-\d.]+)\)"
        mt = re.search(r"t = ([\d.]+) s\. Catches: (\d+) of (\d+)", text)
        if not mt:
            return [("wait", {"ms": 0})]
        if "on the floor" in text:
            return []
        t, caught = float(mt.group(1)), int(mt.group(2))
        hands = {m.group(1): {"at": [float(x) for x in m.group(2, 3, 4)], "tossing": m.group(5) == ", tossing",
                              "still": m.group(5) == ", still", "settled": "(settled)" in m.group(6),
                              "held": not m.group(6).startswith("nothing")}
                 for m in re.finditer(r"Hand (\w+): cup at " + num + r" m(, tossing|, still|, moving toward [^;]*); holding: ([^\n]*)", text)}
        balls = [(m.group(2), [float(x) for x in m.group(3, 4, 5)], [float(x) for x in m.group(6, 7, 8)])
                 for m in re.finditer(r"Ball (\w+): in the air \((?:thrown by (\w+)|from the feeder)\), at " + num + r" m, velocity " + num, text)]
        beat, flight = cfg["beat_s"], cfg["flight_s"]
        goals = memo.setdefault("goals", {})

        def send(hand, g):
            g = tuple(round(x, 3) for x in g)
            old = goals.get(hand)
            if old is not None and max(abs(a - b) for a, b in zip(g, old)) <= 0.008:
                return None
            goals[hand] = g
            return [("move_hand", {"hand": hand, "x": g[0], "y": g[1], "z": g[2]})]

        # where each ball in the air comes down: the hand it goes to, when, and where its cup must be
        arrive = {}
        for by, p, v in balls:
            to = "left" if by in (None, "right") else "right"
            zc = CATCH[to][2] + AIM_UP
            a_, b_, c_ = -0.5 * G, v[2], p[2] - zc
            disc = b_ * b_ - 4 * a_ * c_
            dt = (-b_ - math.sqrt(disc)) / (2 * a_) if disc >= 0 else -1.0
            if dt <= 0:
                if v[2] < 0 and p[2] > CATCH[to][2] - 0.05:  # (falling into the cup now: the cup stays)
                    arrive[to] = (0.0, goals.get(to) or CATCH[to])
                continue
            if to not in arrive or dt < arrive[to][0]:
                arrive[to] = (dt, (p[0] + v[0] * dt, p[1] + v[1] * dt, CATCH[to][2]))

        turn = memo.setdefault("turn", "right")
        ready = {hand: bool(h["held"] and h["still"] and h["settled"] and not h["tossing"]
                            and max(abs(a - b) for a, b in zip(h["at"], THROW[hand])) < 0.015) for hand, h in hands.items()}
        lead = stroke_s(plan("right", THROW["right"], flight, CATCH)[1])
        # the feeder's ball goes in when the left hand is ready to throw and nothing else is coming to it: it falls
        # as a ball from the top of its arc would, so the left hand throws at once and is back out to catch it
        if "Feeder: holding" in text and memo.get("tosses", 0) >= 2 and ready.get("left") and "left" not in arrive:
            return [("feed", {})]
        for hand in HANDS:
            if not ready.get(hand):
                continue
            inc = arrive.get(hand, (None,))[0]
            # a juggler's rule: throw when the ball coming to this hand is about at the top of its arc (``back_s``
            # before it lands: the time the hand needs to be back under it), or at once if that has passed; with no ball in the air (the start; two balls, both
            # caught), the hands take turns, a beat apart
            if (inc is not None and inc <= cfg["back_s"] + lead) or \
                    (not balls and turn == hand and t - memo.get("last", -9.0) >= beat):
                memo["turn"], memo["last"], memo["tosses"] = other(hand), t, memo.get("tosses", 0) + 1
                goals.pop(hand, None)
                return [("toss", {"hand": hand})]
        if not balls and turn in hands and not hands[turn]["held"] and hands[other(turn)]["held"]:
            memo["turn"] = other(turn)  # (nothing to throw: the other hand goes)
        out = []
        for hand in sorted(HANDS, key=lambda x: arrive.get(x, (9.0,))[0]):
            h = hands.get(hand)
            if not h or h["tossing"]:
                continue
            if hand in arrive and not h["held"]:
                o = send(hand, arrive[hand][1])
            elif h["held"]:
                o = send(hand, THROW[hand])
            else:
                o = send(hand, CATCH[hand])
            if o:
                out = o
                break
        if caught >= cfg["catches"]:
            if not memo.get("said"):
                memo["said"] = True
                return [("say", f"That's {caught}.")]
            return []
        return out or [("wait", {"ms": 0})]  # (a look: the next round is the next chunk)
