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


# ---------------------------------------------------------------- rooms, spots, scenes


def test_sample_rooms_are_plausible():
    # (RT60 range) per room: a dead bedroom ... a tiled bathroom
    want = {"bedroom": (0.2, 0.5), "living_room": (0.4, 0.7), "kitchen": (0.5, 0.9), "bathroom": (1.0, 2.2),
            "open_office": (0.25, 0.6), "courtyard": (0.8, 2.0)}
    assert set(want) == set(A.ROOMS)
    for name, (lo, hi) in want.items():
        r = A.ROOMS[name]
        assert all(r.contains(p) for _, p in r.spots), name
        pl = r.placement()
        assert lo <= A.rir_stats(A.rir(r, pl.user, pl.mic))["rt60_s"] <= hi, name


def test_spots_and_held_device_change_the_sound():
    r = A.LIVING_ROOM
    far = A.rir_stats(A.rir(r, r.spot("kitchen"), r.spot("coffee_table")))
    near = A.rir_stats(A.rir(r, r.spot("sofa"), r.placement("held", "sofa").mic))
    assert near["drr_db"] > far["drr_db"] + 8  # a phone in hand vs across the room
    assert A._dist(r.placement("held", "sofa").mic, r.spot("sofa")) < 0.35
    with pytest.raises(KeyError):
        r.spot("garage")


def _windows(mic, voice, played=None, ms=100):
    """``mic`` rendered window by window (as an episode runs) over whole float tracks."""
    import numpy as np

    st, n, out = mic.init_state(), round(ms * mic.sr / 1000), []
    for i in range(0, len(voice), n):
        p = None if played is None else played[i: i + n]
        out.append(mic.render(st, i * 1000 / mic.sr, len(voice[i: i + n]), voice[i: i + n], None, p))
    return np.concatenate(out)


def test_streaming_equals_one_go():
    import numpy as np

    voice = A._to_np(burst(at_ms=100, ms=600, total_ms=3000))
    played = A._to_np(burst(at_ms=1500, ms=600, total_ms=3000, hz=660.0))
    for mic in (A.RoomMic(echo_ser_db=0.0), A.RoomMic("bathroom"),
                A.RoomMic(user=[(0, "sofa"), (2000, "window")])):
        one = mic.render(mic.init_state(), 0, len(voice), voice, None, played)
        assert np.allclose(_windows(mic, voice, played), one, atol=1e-6)


def test_moving_user():
    import numpy as np

    mic = A.RoomMic(user=[{"t": 0, "at": "kitchen"}, {"t": 3000, "at": "sofa"}])
    assert mic.moving and len(mic.points) >= 10 and mic.points[0] == A.LIVING_ROOM.spot("kitchen")
    assert mic.spec()["path_ms"] == [0, 3000]
    # a steady tone while walking towards the device: louder at the end than at the start (closer: more direct
    # sound, less reverb in the same total level)... and the level changes smoothly, without jumps
    tone = A._to_np(burst(at_ms=0, ms=4000, total_ms=4000))
    y = mic.render(mic.init_state(), 0, len(tone), tone)
    frames = np.sqrt(np.mean(y[: len(y) // 160 * 160].reshape(-1, 160) ** 2, axis=1))
    db = 20 * np.log10(frames[10:] + 1e-9)
    assert np.abs(np.diff(db)).max() < 3.0  # 10 ms frames: no clicks at the cross-fades
    still = A.RoomMic(user="kitchen").render(A.RoomMic(user="kitchen").init_state(), 0, len(tone), tone)
    assert not np.allclose(y, still)


def test_scene_config():
    s = A.scene({"room": "kitchen", "user": "sink", "echo_ser_db": 5}, seed=3)
    assert s.room.name == "kitchen" and s.path[0][1] == A.ROOMS["kitchen"].spot("sink") and s.seed == 3
    assert s.echo_h is not None and A.scene({}).echo_h is None
    with pytest.raises(KeyError):
        A.scene({"rooom": "kitchen"})


# ---------------------------------------------------------------- in an episode


class _Talker:
    """A user that says one audio clip at t=100 ms."""

    reads = ()

    def __init__(self, clip):
        self.clip = clip

    def init_state(self, task, rng):
        return {}

    async def step(self, state, t, inbox):
        from interaction_gym.core import Frame, Segment

        if t == 0:
            return [Frame("user.speech", 100, Segment("u0", 100, self.clip.dur_ms, self.clip, "hello"))], None
        return [], None

    def fork(self, state, n):
        return [dict(state) for _ in range(n)]


def _episode(scenario=None, acoustics=None, agent_clip=None):
    import asyncio

    from interaction_gym import AgentSpec, Env, Task
    from interaction_gym.core import Chunk, Frame

    async def main():
        sp = AgentSpec(chunk_ms=100, audio="user.audio", sr=SR)
        env = Env({"user": _Talker(burst(at_ms=0, ms=600, total_ms=600))}, sp, max_ms=3000, acoustics=acoustics)
        obs, mic = await env.reset(Task(id="t", scenario=scenario or {}), seed=0), []
        while not env.done:
            act = []
            if agent_clip is not None and env.t == 1000:  # the agent answers at 1 s: a 600 ms clip in one chunk
                act = [Frame(sp.out, env.t, Chunk("a0", env.t, agent_clip.dur_ms, agent_clip, "hi", first=True, last=True))]
            obs, _, _ = await env.step(act)
            mic += [f.data for f in obs if f.stream == "user.audio"]
        return env, mic

    env, mic = asyncio.run(main())
    out = mic[0]
    for m in mic[1:]:
        out = out + m
    return env, out


def test_episode_microphone_through_the_room():
    import numpy as np

    _, dry = _episode()
    env, wet = _episode(acoustics={"room": "bathroom"})
    assert env.room is not None and env.room.room.name == "bathroom"
    assert len(wet) == len(dry)
    # the same as rendering the dry microphone track in one go (window boundaries leave no trace)
    ref = env.room.render(env.room.init_state(), 0, len(dry), A._to_np(dry))
    assert np.abs(A._to_np(wet) - np.trunc(ref)).max() <= 1
    # the tail rings on after the user stopped (0.7 s), where the dry track is silent
    after = slice(round(0.8 * SR), round(1.0 * SR))
    assert max(abs(x) for x in dry.samples[after]) == 0 and max(abs(x) for x in wet.samples[after]) > 50
    from interaction_gym.traj import _env_context

    assert _env_context(env, env.log)["acoustics"]["room"] == "bathroom"


def test_episode_scenario_overrides_and_echo():
    env, _ = _episode(scenario={"acoustics": False}, acoustics={"room": "bathroom"})
    assert env.room is None
    env, _ = _episode(scenario={"acoustics": {"room": "bedroom"}})
    assert env.room.room.name == "bedroom"
    agent = burst(at_ms=0, ms=600, total_ms=600, hz=660.0)
    _, headset = _episode(acoustics={"room": "living_room"}, agent_clip=agent)
    _, hands_free = _episode(acoustics={"room": "living_room", "echo_ser_db": 0}, agent_clip=agent)
    during = slice(round(1.1 * SR), round(1.5 * SR))  # the user is silent, the agent is playing
    lv = lambda a: active_level(a[during.start: during.stop]) or -120
    # calibrated on speech-like (pink) noise: a pure tone in the loudspeaker's band comes out a few dB hotter
    assert lv(hands_free) > lv(headset) + 20 and abs(lv(hands_free) - SPEECH_DBFS) < 6


def test_plan_drawing_in_trajectory_viewer_and_sink(tmp_path):
    from interaction_gym.plugins.builtin.sinks import RoomPlansSink, RoomPlansSinkConfig
    from interaction_gym.traj import episode
    from interaction_gym.viewer import render_html

    env, _ = _episode(acoustics={"room": "living_room", "user": [{"t": 0, "at": "kitchen"}, {"t": 2000, "at": "sofa"}],
                                 "echo_ser_db": 0})
    ep = episode(env, "x/e")
    room = ep["meta"]["env"]["acoustics"]
    assert room["plan"]["corners"][0] == [0.0, 0.0] and room["edc_db"][0] == 0.0 and room["path_ms"] == [0, 2000]
    svg = A.plan_svg(room)
    assert svg.startswith("<svg") and svg.endswith("</svg>") and "user · kitchen" in svg and "echo 0 dB SER" in svg
    assert "Room acoustics" in render_html([ep]) and "user · kitchen" in render_html([ep])
    sink = RoomPlansSink(RoomPlansSinkConfig())
    sink.out = tmp_path
    sink.write(ep, env, None)
    assert (tmp_path / "rooms" / "x__e.svg").read_text() == svg


def test_room_from_plain_data_with_an_outline():
    d = {"name": "flat-living", "corners": [[0, 0], [4, 0], [4, 3], [0, 3]], "height": 2.5,
         "walls": ["plasterboard", "glass_window", "plasterboard", "wooden_door"], "floor": "carpet_cotton",
         "spots": {"shelf": [0.4, 1.5, 0.8], "center": [2.5, 1.5, 1.2]}, "device": "shelf", "user": "center",
         "noise": "center", "outline": [[[4, 0], [7, 0], [7, 3], [4, 3]]]}
    r = A.room(d)
    assert isinstance(r, A.Room) and r.spot("shelf") == (0.4, 1.5, 0.8) and hash(r)
    s = A.scene({"room": d})
    assert s.room == r and s.spec()["plan"]["outline"] == [[[4, 0], [7, 0], [7, 3], [4, 3]]]
    assert 'clip-path="url(#planbox)"' in A.plan_svg(s.spec())
