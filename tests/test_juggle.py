"""The ``juggle`` CUA adapter (two robot arms passing balls in MuJoCo): both arms upright at their catch points, a
toss that lands near the other arm, the oracle keeping three balls going with the world paused and losing them with a
delay, and a call through the bundle. Skipped without ``mujoco`` or the Panda's model (``IG_PANDA_DIR``)."""

import json
import os
from pathlib import Path

import pytest

mujoco = pytest.importorskip("mujoco")
PANDA = os.environ.get("IG_PANDA_DIR", "")
pytestmark = pytest.mark.skipif(not (Path(PANDA) / "arm.xml").exists(), reason="needs IG_PANDA_DIR (the Panda's arm.xml + meshes)")

from interaction_gym.cua.adapters.juggle import HOMES, THROWS, JuggleEnv


def drive(env, spec, think_s: float, until_s: float = 20.0):
    """Step the world by hand: the policy reads the tracker at t and its action lands think_s later."""
    import numpy as np
    h = env.open([spec], spec.meta["seed"])
    h.pause()
    memo, t, busy, pending = {}, 0.0, 0.0, None
    while t < until_s and not h.over():
        h.step_to(t)
        if pending and t >= pending[0]:
            name, args = pending[1]
            if name == "toss":
                h.toss(args["arm"])
            elif args["arm"] in h.scoops:
                h.scoops[args["arm"]]["back"] = np.array([args[k] for k in "xyz"])
            else:
                h.arms[args["arm"]].target = np.array([args[k] for k in "xyz"])
            pending, busy = None, t
        if pending is None and t >= busy:
            acts = [a for a in env.policy(spec, h.state_text("state"), memo) if a[0] in ("toss", "move_basket")]
            if acts:
                pending = (t + think_s, acts[0])
            else:
                busy = t + 0.04
        t = round(t + 0.01, 4)
    return h


@pytest.fixture
def env():
    return JuggleEnv(panda_dir=PANDA)


def test_both_arms_stand_upright_at_their_catch_points(env):
    import numpy as np
    h = env.open([env.load("juggle_three")])
    for p, a in h.arms.items():
        assert np.linalg.norm(a.basket() - np.array(HOMES[p])) < 0.005
        assert h.d.site_xmat[a.site].reshape(3, 3)[2, 2] > 0.999
    assert sorted(s["at"] for s in h.state.values()) == ["a", "a", "b"]
    env.close(h)


def test_a_toss_leaves_the_basket_and_comes_down_near_the_other_arm(env):
    import numpy as np
    h = env.open([env.load("pass_two")])
    h.pause()
    h.arms["a"].target = np.array(THROWS["a"])
    h.step_to(0.6)
    assert h.toss("a") == "" and h.toss("a") == "arm a is already tossing"
    h.step_to(2.2)
    landed = [e for e in h.log if "caught" in e["event"] or "dropped" in e["event"]]
    assert landed and landed[0]["t"] > 1.2  # (it flew: about the planned flight time)
    p, _ = h.ball("red")
    assert abs(p[0] - HOMES["b"][0]) < 0.4
    env.close(h)


def test_three_balls_kept_going_when_paused_and_lost_with_a_delay(env):
    spec = env.load("juggle_three", 0)
    h = drive(env, spec, 0.0)
    assert h.passes >= 12 and not h.dropped and env.check(h, spec) == 1.0
    env.close(h)
    h = drive(env, spec, 0.3)
    assert h.dropped and env.check(h, spec) == 0.0
    env.close(h)


def test_a_call_in_lockstep(tmp_path):
    from interaction_gym.plugins.cli import main as ig
    ig(["run", "cua_juggle", "--set", "tasks.ids=[pass_two]", "--set", "env.max_ms=25000", "--out", str(tmp_path)])
    ep = json.loads((tmp_path / "episodes.jsonl").read_text().splitlines()[0])
    assert ep["eval"]["reward"]["total"] == 1.0
    assert ep["meta"]["cua"]["clock"]["max_ahead_ms"] < 50
