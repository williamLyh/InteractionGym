"""The ``juggle`` CUA adapter (two robot arms juggling a cascade in MuJoCo), on both bodies (the Panda pair:
``IG_PANDA_DIR``; the Unitree G1: ``IG_G1_DIR``, the lockstep call too): the arms upright at their catch points,
a physical toss that leaves the cup at the planned velocity and lands in the other cup, the oracle keeping the
cascade going with the world paused and failing with a delay, and a call through the bundle. Skipped without
``mujoco`` or the Panda's model (``IG_PANDA_DIR``)."""

import json
import os
from pathlib import Path

import pytest

mujoco = pytest.importorskip("mujoco")
PANDA = os.environ.get("IG_PANDA_DIR", "")
G1_DIR = os.environ.get("IG_G1_DIR", "")
panda = pytest.mark.skipif(not (Path(PANDA) / "arm.xml").exists(), reason="needs IG_PANDA_DIR (the Panda's arm.xml + meshes)")
g1 = pytest.mark.skipif(not (Path(G1_DIR) / "g1.xml").exists(), reason="needs IG_G1_DIR (MuJoCo Menagerie's unitree_g1)")

from interaction_gym.cua.adapters.juggle import BODIES, JuggleEnv


def drive(env, spec, think_s: float, until_s: float = 15.0):
    """Step the world by hand: the policy reads the tracker at t and its action lands think_s later."""
    h = env.open([spec], spec.meta["seed"])
    h.pause()
    memo, t, busy, pending = {}, 0.0, 0.0, None
    while t < until_s and not h.over():
        h.step_to(t)
        if pending and t >= pending[0]:
            name, args = pending[1]
            if name == "toss" and args.get("when") == "top":
                h.armed[args["hand"]] = True
            elif name == "catch":
                h.auto[args["hand"]] = True
            elif name == "toss":
                h.toss(args["hand"])
            elif name == "feed":
                h.feed()
            else:
                h.move(args["hand"], [args[k] for k in "xyz"])
            pending, busy = None, t
        if pending is None and t >= busy:
            acts = [a for a in env.policy(spec, h.state_text("state"), memo) if a[0] in ("toss", "move_hand", "feed", "catch")]
            if acts:
                pending = (t + think_s, acts[0])
            else:
                busy = t + 0.02
        t = round(t + 0.01, 4)
    return h


ROBOTS = [pytest.param("panda", marks=panda), pytest.param("g1", marks=g1)]


@pytest.fixture(params=ROBOTS)
def env(request):
    return JuggleEnv(robot=request.param, model_dir=PANDA if request.param == "panda" else G1_DIR)


def test_both_cups_stand_upright_at_their_catch_points(env):
    import numpy as np
    h = env.open([env.load("juggle_three")])
    for p, a in h.arms.items():
        assert np.linalg.norm(a.cup() - np.array(env.body.catch[p])) < 0.008
        assert h.d.site_xmat[a.site].reshape(3, 3)[2, 2] > 0.999
    assert sorted(s["at"] for s in h.state.values()) == ["feeder", "left", "right"]
    env.close(h)


def test_a_toss_flies_off_the_cup_at_the_planned_velocity_into_the_other_cup(env):
    import numpy as np
    spec = env.load("juggle_two")
    spec.config.update(spread=0.0, turn=0.0)
    h = env.open([spec])
    h.pause()
    h._put("blue", np.array([2.0, 2.0, 0.05]))  # (the left cup empty)
    h.state["blue"] = {"at": "floor", "from": None}
    assert "not at its throw point" in h.toss("right")  # (from the catch point it would be a wild throw)
    h.move("right", env.body.throw["right"])
    h.step_to(0.5)
    assert h.toss("right") == "" and h.toss("right") == "the right hand is already tossing"
    planned = h.arms["right"].stroke["v"]
    h.step_to(0.65)
    (toss,) = [e for e in h.log if "tossed" in e["event"]]
    _, v = h.ball("red")
    launched = v + np.array([0, 0, 9.81 * (0.65 - toss["t"])])
    assert np.linalg.norm(launched - planned) < 0.05 * np.linalg.norm(planned)  # (the cup threw it, nothing set its velocity)
    assert (h.arms["right"].qd_peak <= h.arms["right"].qd_max + 1e-6).all()  # (within the arm's joint speed limits)
    h.step_to(1.5)
    assert h.state["red"]["at"] == "left" and h.catches == 1
    env.close(h)


def test_the_cascade_kept_going_when_paused_and_dropped_with_a_delay(env):
    spec = env.load("juggle_three", 0)  # (a seed the oracle juggles through on both bodies)
    h = drive(env, spec, 0.0)
    assert h.catches >= 15 and not h.dropped and env.check(h, spec) == 1.0
    env.close(h)
    h = drive(env, spec, 0.3)  # (it cannot keep three going: a drop, or the third ball never fed in)
    assert env.check(h, spec) == 0.0 and (h.dropped or h.catches < 15)
    env.close(h)


@g1
def test_the_g1_sees_through_its_stock_head_camera():
    env = JuggleEnv(robot="g1", model_dir=G1_DIR)
    h = env.open([env.load("juggle_two")])
    assert env.camera == "head" and "head" in {h.m.camera(i).name for i in range(h.m.ncam)}
    assert abs(h.m.cam_fovy[h.m.camera("head").id] - 42) < 1e-6  # (the D435i colour camera, as mounted)
    assert BODIES["g1"].qd_max[0] == 14.3  # (the G1's own speed limits: no speed-up)
    env.close(h)


def test_the_robot_knows_the_balls_only_from_its_camera():
    """The tracker and the skills never read the simulator's balls: only pixels, the arms and their own commands."""
    import inspect

    from interaction_gym.cua.adapters import juggle, juggle_eyes
    src = inspect.getsource(juggle_eyes)
    for leak in ("w.state", ".ball(", "qpos", "qvel", "resting(", "w.d.xpos", "geom_xpos"):
        assert leak not in src, leak
    for fn in (juggle._World._reflexes, juggle._World.state_text, juggle._Arm.track):
        body = inspect.getsource(fn)
        assert "self.state" not in body and "self.ball(" not in body and "self.w.ball(" not in body, fn.__name__


@g1
@pytest.mark.parametrize("view,tol", [("head", 0.04), ("tripod", 0.02)])
def test_the_camera_tracker_follows_the_balls(view, tol):
    """The head camera sees a flight only at its ends (predicted between); the tripod sees all of it."""
    import numpy as np
    env = JuggleEnv(robot="g1", model_dir=G1_DIR, view=view)
    spec = env.load("juggle_two", 0)
    h = env.open([spec], 0)
    h.pause()
    assert {c for c, k in h.seen.tracks.items() if k.where in ("right", "left")} == {"red", "blue"}  # (seen in the cups)
    h._put("blue", np.array([2.0, 2.0, 0.05]))  # (the left cup empty)
    h.state["blue"] = {"at": "floor", "from": None}
    h.move("right", env.body.throw["right"])
    h.step_to(0.5)
    assert h.toss("right") == ""
    errs = []
    t = 0.5
    while t < 1.4:
        t = round(t + 0.01, 4)
        h.step_to(t)
        k = h.seen.tracks["red"]
        if k.where == "air" and h.state["red"]["at"] == "air" and h.ball("red")[0][2] > env.body.catch["left"][2] + 0.1:
            errs.append(float(np.linalg.norm(h.seen.path(k, h.t)[0] - h.ball("red")[0])))
    assert errs and max(errs) < tol
    assert "Ball red" in h.state_text("camera") or h.seen.tracks["red"].where == "left"
    env.close(h)


@g1
def test_a_call_in_lockstep(tmp_path, monkeypatch):
    monkeypatch.setenv("IG_G1_DIR", G1_DIR)
    from interaction_gym.plugins.cli import main as ig
    ig(["run", "cua_juggle", "--set", "tasks.ids=[juggle_two]", "--set", "env.max_ms=20000", "--out", str(tmp_path)])
    ep = json.loads((tmp_path / "episodes.jsonl").read_text().splitlines()[0])
    assert ep["eval"]["reward"]["total"] == 1.0
    assert ep["meta"]["cua"]["clock"]["max_ahead_ms"] < 50


@g1
def test_with_the_robots_skills_a_tenth_of_a_second_a_decision_still_juggles():
    env = JuggleEnv(robot="g1", model_dir=G1_DIR, skills=True)
    assert {"catch", "toss"} <= {t.name for t in env.tools()} and "skills" in env.instructions_text
    spec = env.load("juggle_three", 1)  # (a seed it juggles through at 0.1 s)
    h = drive(env, spec, 0.1)
    assert env.check(h, spec) == 1.0 and h.catches >= 15
    env.close(h)
    h = drive(env, spec, 0.3)  # (0.3 s a decision: the third ball never goes in in time)
    assert env.check(h, spec) == 0.0
    env.close(h)


@g1
def test_a_command_set_for_a_time_is_done_on_that_frame():
    """Without the skills, toss / move_hand / feed take ``at`` (the readout's clock): the controller does them then."""
    env = JuggleEnv(robot="g1", model_dir=G1_DIR, skills=False)
    assert all("at" in t.parameters["properties"] for t in env.tools() if t.name in ("toss", "move_hand", "feed"))
    spec = env.load("juggle_two", 0)
    h = env.open([spec], 0)
    h.pause()
    x, y, z = env.body.throw["right"]
    env.act(h, "move_hand", {"hand": "right", "x": x, "y": y, "z": z})
    env.act(h, "toss", {"hand": "right", "at": 0.5})
    env.act(h, "toss", {"hand": "right", "at": 0.4})  # (replaces the one before)
    assert "Set for t = 0.40 s: toss." in h.state_text("camera") and "0.50" not in h.state_text("camera")
    h.step_to(0.39)
    assert not h.arms["right"].busy()
    h.step_to(0.42)
    assert h.arms["right"].busy() and "Set for" not in h.state_text("camera")
    assert [e["t"] for e in h.log if e["event"] == "set toss right"] == [0.4]
    env.close(h)


@g1
def test_planned_ahead_a_tenth_of_a_second_a_look_juggles_three():
    """B: no skills; the policy works out landings itself and sets carries and tosses for their moments (``at``)."""
    env = JuggleEnv(robot="g1", model_dir=G1_DIR, skills=False, view="tripod")
    spec = env.load("juggle_three", 0)
    h = env.open([spec], 0)
    h.pause()
    memo, t = {"timed": True}, 0.0
    while t < 20.0 and not h.over():
        h.step_to(t)
        for _ in range(8):  # (every call due at this look, in the paused world)
            acts = [a for a in env.policy(spec, h.state_text("camera"), memo) if a[0] in ("toss", "move_hand", "feed")]
            if not acts:
                break
            env.act(h, *acts[0])
        t = round(t + 0.1, 4)
    assert env.check(h, spec) == 1.0
    env.close(h)
