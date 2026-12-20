"""The ``atari`` CUA adapter (Atari shooters on the Arcade Learning Environment): the clock, the tracker, the
checker and its variants, and a call through the bundle. Skipped without ``ale-py``."""

import time

import pytest

pytest.importorskip("ale_py")

from interaction_gym.cua.adapters.atari import HZ, AtariEnv, met


@pytest.fixture
def env():
    return AtariEnv()


def test_a_paused_game_does_not_run(env):
    h = env.open([env.load("space_invaders_score")])
    h.pause()
    h.step_to(h.clock())
    f0 = h.frame
    time.sleep(0.2)
    h.step_to(h.clock())
    assert h.frame == f0
    h.resume()
    time.sleep(0.1)
    h.step_to(h.clock())
    assert h.frame - f0 >= 0.09 * HZ - 1
    env.close(h)


@pytest.mark.parametrize("game", ["space_invaders", "demon_attack", "galaxian"])
def test_the_tracker_follows_the_ship_and_sees_enemies(env, game):
    h = env.open([env.load(f"{game}_score")])
    h.pause()
    h.move, h.fire = "left", False
    h.step_to(2.0)
    x0 = h.ship_x()
    h.move = "right"
    h.step_to(3.0)
    x1 = h.ship_x()
    assert x0 is not None and x1 is not None and x1 > x0 + 10
    assert h.enemies()
    assert "Ship at x = " in h.state_text("state") and "Enemies (x, lowest y): " in h.state_text("state")
    env.close(h)


def test_the_number_is_a_slot_and_its_variant_is_judged(env):
    spec = env.load("space_invaders_hits")
    (slot,) = env.slots(spec)
    assert slot.path == ("n",) and slot.text in spec.instruction
    assert env.instruction_for(spec, {("n",): 15}).endswith("Shoot down 15 invaders.")
    h = env.open([spec])
    h.score, h.hits = 60, 12
    assert [met(h, spec), met(h, spec.variant({("n",): 15}))] == [True, False]
    env.close(h)


def test_galaxian_counts_its_first_ship_into_play_as_no_loss(env):
    h = env.open([env.load("galaxian_survive")])
    h.pause()
    h.step_to(2.0)
    assert h.lost == 0 and not h.ended()
    env.close(h)


def test_a_call_in_lockstep(tmp_path):
    import json

    from interaction_gym.plugins.cli import main as ig
    ig(["run", "cua_atari", "--set", "tasks.ids=[space_invaders_hits]", "--set", "tasks.env_kw={numbers: {space_invaders_hits: 2}}",
        "--set", "machine.env_kw={numbers: {space_invaders_hits: 2}}", "--set", "env.max_ms=20000", "--out", str(tmp_path)])
    ep = json.loads((tmp_path / "episodes.jsonl").read_text().splitlines()[0])
    assert ep["eval"]["reward"]["total"] == 1.0
    assert ep["meta"]["cua"]["clock"]["max_ahead_ms"] < 50  # the game never ran past the simulated time
