"""The ``overcooked`` CUA adapter (cooking with the caller in overcooked_ai): the clock, the walk, the green chef's
half of the work, the checker and its variants, and a call through the bundle. Skipped without ``overcooked-ai``."""

import os
import time

import pytest

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
pytest.importorskip("overcooked_ai_py")

from interaction_gym.cua.adapters.overcooked import OvercookedEnv, met


@pytest.fixture
def env():
    return OvercookedEnv()


def drive(env, spec, think_s, until_s=60.0, dt=0.04):
    """Step the game by hand: the policy reads the readout at t and its action lands think_s later."""
    h = env.open([spec])
    h.pause()
    memo, t, pending = {}, 0.0, None
    while t < until_s and not h.ended():
        h.step_to(t)
        if pending and t >= pending[0]:
            env.act(h, *pending[1])
            pending = None
        if pending is None:
            acts = [a for a in env.policy(spec, h.state_text(), memo) if a[0] not in ("say", "wait")]
            if acts:
                pending = (t + think_s, acts[0])
        t += dt
    return h


def test_a_paused_game_does_not_run(env):
    h = env.open([env.load("cramped_room_serve")])
    h.pause()
    h.step_to(h.clock())
    s0 = h.step
    time.sleep(0.2)
    h.step_to(h.clock())
    assert h.step == s0
    env.close(h)


def test_go_to_walks_to_the_station_and_uses_it(env):
    h = env.open([env.load("cramped_room_cook")])
    h.pause()
    env.act(h, "go_to", {"target": "onion", "interact": True})
    h.step_to(2.0)
    assert h.walk is None and h.state.players[0].held_object.name == "onion"
    assert env.act(h, "go_to", {"target": "nowhere"}).error
    env.close(h)


def test_the_green_chef_does_only_its_half(env):
    """Alone, the green cook fills the pot but no soup is ever served: the agent's half is needed."""
    h = env.open([env.load("cramped_room_serve")])
    h.pause()
    h.step_to(15.0)
    assert h.served == 0 and h.pot((2, 0))[2]  # the soup is ready, waiting for the blue chef
    env.close(h)


@pytest.mark.parametrize("task", ["cramped_room_serve", "cramped_room_cook", "coordination_ring_cook"])
def test_the_policy_serves_both_soups_and_thinking_costs_time(env, task):
    spec = env.load(task)
    fast, slow = drive(env, spec, 0.0), drive(env, spec, 3.0)
    assert fast.done_at is not None and env.check(fast, spec) == 1.0
    assert slow.done_at is None or slow.done_at > fast.done_at + 5


def test_the_number_is_a_slot_and_the_minute_counts(env):
    spec = env.load("cramped_room_serve")
    (slot,) = env.slots(spec)
    assert slot.path == ("n",) and slot.text in spec.instruction
    assert env.instruction_for(spec, {("n",): 3}).startswith("Let's cook 3 onion soups together in the next minute.")
    h = env.open([spec])
    h.serve_times = [20.0, 70.0]
    assert [met(h, spec), met(h, spec.variant({("within_s",): 80}))] == [False, True]
    env.close(h)


def test_a_call_in_lockstep(tmp_path):
    import json

    from interaction_gym.plugins.cli import main as ig
    ig(["run", "cua_overcooked", "--set", "tasks.ids=[cramped_room_serve]", "--set", "env.max_ms=40000", "--out", str(tmp_path)])
    ep = json.loads((tmp_path / "episodes.jsonl").read_text().splitlines()[0])
    assert ep["eval"]["reward"]["total"] == 1.0
    assert ep["meta"]["cua"]["clock"]["max_ahead_ms"] < 50  # the game never ran past the simulated time
