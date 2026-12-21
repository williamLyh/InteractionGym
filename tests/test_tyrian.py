"""The ``tyrian`` CUA adapter (OpenTyrian, patched to be stepped over pipes): the clock, the stick, the readout, the
checker and its variants, and a call through the bundle. Skipped without the patched game and its data
(``IG_OPENTYRIAN``, ``IG_TYRIAN_DATA``: patches/opentyrian-stepio)."""

import os
import time
from pathlib import Path

import pytest

BIN, DATA = os.environ.get("IG_OPENTYRIAN", ""), os.environ.get("IG_TYRIAN_DATA", "")
pytestmark = pytest.mark.skipif(not (BIN and Path(BIN).exists() and (Path(DATA) / "tyrian1.lvl").exists()),
                                reason="needs the patched OpenTyrian and the Tyrian 2.1 data (IG_OPENTYRIAN, IG_TYRIAN_DATA)")

from interaction_gym.cua.adapters.tyrian import HZ, TyrianEnv, met


@pytest.fixture
def env():
    return TyrianEnv()


def test_a_paused_game_does_not_run_and_a_look_runs_nothing(env):
    h = env.open([env.load("tyrian_score")])
    h.pause()
    h.step_to(1.0)
    f0, st = h.frame, h.st
    time.sleep(0.2)
    h.step_to(h.clock())
    h.png()
    assert h.frame == f0 and h.st["frame"] == st["frame"]
    env.close(h)


def test_the_stick_moves_the_ship(env):
    h = env.open([env.load("tyrian_score")])
    h.pause()
    h.step_to(1.0)
    x0 = h.ship()[0]
    env.act(h, "stick", {"move": "left", "fire": True})
    h.step_to(2.0)
    assert h.ship()[0] < x0 - 40 and h.frame == int(2.0 * HZ)
    assert env.act(h, "stick", {"move": "sideways", "fire": False}).error
    env.close(h)


def test_the_number_is_a_slot_and_its_variant_is_judged(env):
    spec = env.load("tyrian_score")
    (slot,) = env.slots(spec)
    assert slot.path == ("n",) and slot.text in spec.instruction
    h = env.open([spec])
    h.st["player"]["score"] = h.start_score + 2000
    assert [met(h, spec), met(h, spec.variant({("n",): 3000}))] == [True, False]
    env.close(h)


def test_the_policy_scores_and_the_readout_lists_the_ship_and_enemies(env):
    spec = env.load("tyrian_score")
    h = env.open([spec])
    h.pause()
    memo, t = {}, 0.0
    while t < 40 and not h.ended():
        h.step_to(t)
        for name, args in env.policy(spec, h.state_text("state"), memo):
            if name == "stick":
                env.act(h, name, args)
        t += 1 / 35
    assert h.done_at is not None and env.check(h, spec) == 1.0
    assert "Your ship at (" in h.state_text("state")
    env.close(h)


def test_a_call_in_lockstep(tmp_path):
    import json

    from interaction_gym.plugins.cli import main as ig
    ig(["run", "cua_tyrian", "--set", "tasks.ids=[tyrian_score]", "--set", "tasks.env_kw={numbers: {tyrian_score: 300}}",
        "--set", "machine.env_kw={numbers: {tyrian_score: 300}}", "--set", "env.max_ms=30000", "--out", str(tmp_path)])
    ep = json.loads((tmp_path / "episodes.jsonl").read_text().splitlines()[0])
    assert ep["eval"]["reward"]["total"] == 1.0
    assert ep["meta"]["cua"]["clock"]["max_ahead_ms"] < 50  # the game never ran past the simulated time


def test_survive_is_met_once_flown_whatever_comes_after(env):
    spec = env.load("tyrian_survive")
    h = env.open([spec])
    h.took_over, h.t = 1.0, 50.0
    assert met(h, spec)
    h.failed_at = 48.0  # hit after 47 s flown: still met
    assert met(h, spec)
    h.failed_at = 30.0  # below half before 45 s flown
    assert not met(h, spec)
    env.close(h)


def test_after_game_over_the_last_picture_stays_and_it_reads_ended(env):
    spec = env.load("tyrian_score")
    h = env.open([spec])
    h.pause()
    h.step_to(1.0)
    png = h.png()
    h.st = {**h.st, "ended": 2}  # (as the process says when shot down, and then exits)
    h.frame += 1
    assert env.observe(h).ended and h.png() == png
    env.close(h)


def test_survive_is_unseen_on_the_screen_so_the_caller_waits_for_word(env):
    from interaction_gym.cua.spoken import make_task

    assert make_task(env, "tyrian_survive").scenario["steps"][0]["unseen"] is True
    assert "unseen" not in make_task(env, "tyrian_score").scenario["steps"][0]
