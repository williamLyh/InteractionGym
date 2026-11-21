"""Room reverb and loudspeaker echo (the ``acoustics`` extra): plausible room figures, deterministic responses,
onsets and levels kept, echo at the asked signal-to-echo ratio."""

import math
from array import array

import pytest

pytest.importorskip("pyroomacoustics")

from interaction_gym import acoustics as A
from interaction_gym.audio import Audio, active_level
from interaction_gym.soundscape import SPEECH_DBFS

SR = 16000


def burst(at_ms=500, ms=400, total_ms=2000, level=SPEECH_DBFS, hz=440.0):
    """A tone burst at ``at_ms`` in silence, at an RMS of ``level`` dBFS."""
    a = round(level and 32768 * 10 ** (level / 20) * math.sqrt(2))
    n, i0, n1 = round(total_ms * SR / 1000), round(at_ms * SR / 1000), round(ms * SR / 1000)
    s = array("h", bytes(2 * n))
    for i in range(n1):
        s[i0 + i] = round(a * math.sin(2 * math.pi * hz * i / SR))
    return Audio(s, SR)


def onset(audio, thr=0.05):
    peak = max(abs(x) for x in audio.samples)
    return next(i for i, x in enumerate(audio.samples) if abs(x) >= thr * peak)


def test_plan_contains():
    r = A.LIVING_ROOM
    assert r.contains(A.PLACEMENT.user) and r.contains(A.PLACEMENT.mic)
    assert r.contains((1.0, 4.5, 1.5))  # the kitchen nook
    assert not r.contains((5.0, 4.5, 1.5))  # outside the L
    assert not r.contains((1.0, 1.0, 3.0))  # above the ceiling


def test_rir_is_deterministic_and_plausible():
    h = A.rir()
    assert (h == A.rir()).all()
    A._rir.cache_clear()
    h1 = A.rir(seed=1)
    assert (h == A.rir()).all() and (len(h1) != len(h) or not (h == h1).all())
    st = A.rir_stats(h)
    assert 0.3 <= st["rt60_s"] <= 0.8  # a furnished living room
    assert -16 < st["drr_db"] < 0  # 2 m away: past the critical distance
    assert A.rir_stats(A.rir(src=A.PLACEMENT.speaker))["drr_db"] > 10  # 10 cm away: the direct path dominates


def test_outside_point_is_refused():
    with pytest.raises(AssertionError):
        A.rir(src=(5.0, 4.5, 1.5))


def test_reverberate_keeps_onset_and_level():
    dry = burst()
    wet = A.reverberate(dry)
    assert abs(onset(wet) - onset(dry)) <= 0.002 * SR  # the direct path stays where the dry onset was
    assert abs(active_level(wet) - active_level(dry)) < 0.5
    assert len(wet) > len(dry)  # the tail
    assert len(A.reverberate(dry, tail=False)) == len(dry)
    # the tail: energy well after the burst ends, where the dry track is silent
    end = round(0.95 * SR)
    assert max(abs(x) for x in wet.samples[end: end + round(0.1 * SR)]) > 0


def test_echo_at_ser():
    agent = burst(level=-12.0)
    for ser in (-10.0, 0.0, 10.0):
        e = A.echo(agent, ser_db=ser)
        assert len(e) == len(agent)
        assert abs(active_level(e) - (SPEECH_DBFS - ser)) < 0.5
    assert onset(A.echo(agent, delay_ms=50)) - onset(A.echo(agent)) == pytest.approx(0.05 * SR, abs=2)


def test_mic_track():
    user, agent = burst(at_ms=200), burst(at_ms=1200, hz=660.0)
    headset = A.mic_track(user, agent)  # no echo path
    assert headset == A.mix(A.reverberate(user, tail=False))
    hands_free = A.mic_track(user, agent, echo_ser_db=0.0)
    assert len(hands_free) == len(user)
    late = slice(round(1.3 * SR), round(1.5 * SR))  # the user is silent, the agent is playing
    assert max(abs(x) for x in hands_free.samples[late]) > 10 * max(1, max(abs(x) for x in headset.samples[late]))
