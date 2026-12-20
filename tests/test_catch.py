"""The ``catch`` CUA adapter (a robot arm catching thrown balls in MuJoCo): the clock, the checker, the policy, and a
call through the bundle in both of IG's clock modes. Skipped without ``mujoco`` or the Panda's model (``IG_PANDA_DIR``)."""

import os
import time
from pathlib import Path

import pytest

mujoco = pytest.importorskip("mujoco")
PANDA = os.environ.get("IG_PANDA_DIR", "")
pytestmark = pytest.mark.skipif(not (Path(PANDA) / "arm.xml").exists(), reason="needs IG_PANDA_DIR (the Panda's arm.xml + meshes)")

from interaction_gym.cua.adapters.catch import HOME, CatchEnv, throws


def drive(env, spec, think_s: float, until_s: float = 3.5):
    """Step the world by hand: the policy reads the tracker at t and its move lands think_s later."""
    import numpy as np
    h = env.open([spec], spec.meta["seed"])
    h.pause()
    memo, t, busy, pending = {}, 0.0, 0.0, None
    while t < until_s:
        h.step_to(t)
        if pending and t >= pending[0]:
            h.target, pending, busy = np.array(pending[1]), None, t
        if pending is None and t >= busy:
            moves = [a for a in env.policy(spec, h.state_text("state"), memo) if a[0] == "move_basket"]
            if moves:
                pending = (t + think_s, [moves[0][1][k] for k in "xyz"])
            else:
                busy = t + 0.05
        t = round(t + 0.01, 4)
    return h


@pytest.fixture
def env():
    return CatchEnv(panda_dir=PANDA, throw_at_ms=500)


def test_throws_are_seeded_and_aimed_into_reach():
    a, b = throws("catch_two", 3, 1.0), throws("catch_two", 3, 1.0)
    assert a == b and len(a) == 2 and a[1]["t"] > a[0]["t"]
    assert a[0]["aim"][1] * a[1]["aim"][1] < 0  # (the second ball goes to the other side)


def test_the_arm_holds_the_basket_upright_at_rest(env):
    import numpy as np
    h = env.open([env.load("catch_lob")])
    assert np.linalg.norm(h._basket() - np.array(HOME)) < 0.005
    env.close(h)


def test_a_paused_world_does_not_move(env):
    h = env.open([env.load("catch_lob")])
    h.pause()
    t0 = h.clock()
    time.sleep(0.2)
    assert h.clock() == t0
    h.resume()
    time.sleep(0.1)
    assert h.clock() - t0 >= 0.09
    env.close(h)


def test_the_oracle_catches_with_no_delay_and_misses_after_the_flight(env):
    spec = env.load("catch_lob", 0)
    h = drive(env, spec, 0.0)
    assert env.check(h, spec) == 1.0 and h.settled()
    env.close(h)
    h = drive(env, spec, 2.0)
    assert env.check(h, spec) == 0.0 and "yellow" in h.floored
    env.close(h)


def test_the_colour_is_a_slot_and_its_variant_is_judged(env):
    spec = env.load("catch_color", 0)
    (slot,) = env.slots(spec)
    assert slot.path == ("color",) and slot.alts == ["blue"]
    h = drive(env, spec, 0.0, until_s=5.0)
    assert env.check_all(h, [spec, spec.variant({("color",): "blue"})]) == [1.0, 0.0]
    env.close(h)


@pytest.mark.parametrize("think_ms,caught", [(0, 1.0), (2500, 0.0)])
def test_a_call_in_lockstep(tmp_path, think_ms, caught):
    import json

    from interaction_gym.plugins.cli import main as ig
    ig(["run", "cua_catch", "--set", "tasks.ids=[catch_lob]", "--set", "tasks.env_kw={throw_at_ms: 5000}",
        "--set", "machine.env_kw={throw_at_ms: 5000}", "--set", f"agent.think_ms={think_ms}", "--set", "env.max_ms=9000",
        "--out", str(tmp_path)])
    ep = json.loads((tmp_path / "episodes.jsonl").read_text().splitlines()[0])
    assert ep["eval"]["reward"]["total"] == caught
    assert ep["meta"]["cua"]["clock"]["max_ahead_ms"] < 50  # the world never ran past the simulated time
