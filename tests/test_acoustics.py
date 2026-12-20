"""The env's microphone in a room (the ``acoustics`` extra: RealEcho, whose own tests cover the acoustics): the
post-hoc helpers on ``Audio``, an episode rendered through a room (window by window = in one go), scenario overrides,
the echo of the agent's own playback, and the scene recorded, drawn in the viewer and by the sink."""

import math
from array import array

import pytest

pytest.importorskip("realecho")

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


def test_episode_in_a_room_from_the_bank():
    env, wet = _episode(acoustics={"room": "procthor:living", "echo_ser_db": 5})
    from interaction_gym.traj import _env_context

    ac = _env_context(env, env.log)["acoustics"]
    assert ac["room"].startswith("val") and ac["room"].endswith("-living") and ac["plan"]["furniture"]
    assert ac["device"] in ("tvstand", "sidetable", "coffeetable", "shelf", "diningtable", "desk", "dresser", "shelvingunit", "countertop", "nightstand")
    assert len(wet) and max(abs(x) for x in wet.samples) > 1000
    other, _ = _episode(acoustics={"room": "procthor:living"})  # the same seed draws the same room
    assert other.room.room.name == env.room.room.name


def test_episode_with_a_device_chain_and_ambience():
    env, wet = _episode(acoustics={"room": "procthor:kitchen", "hardware": "smart_speaker", "ambience": {}})
    from interaction_gym.traj import _env_context

    ac = _env_context(env, env.log)["acoustics"]
    assert ac["hardware"] == "smart_speaker" and any(a["name"] == "vent" for a in ac["ambience"])
    quiet = wet.samples[: round(0.08 * SR)]  # before the user speaks: the floor and the vent, not digital silence
    assert 0 < max(abs(x) for x in quiet) < 400


def test_synthetic_bed_through_the_room_and_the_room_for_the_surroundings():
    """A synthetic bed (coloured noise) is dry and goes through the room's diffuse response; a recording goes in as it
    is. ``room: "auto"`` takes the room from where the user is calling from."""
    from interaction_gym.core import Background
    from interaction_gym.soundscape import colored_noise

    bed = colored_noise("pink", SR, -30.0, seconds=2)
    dry = Background(bed, loop=True, spec={"type": "pink", "level_dbfs": -30.0, "source": "synthetic:pink"})
    rec = Background(bed, loop=True, spec={"type": "ambience:home", "level_dbfs": -30.0, "source": "file:x.wav"})
    import asyncio

    from interaction_gym import AgentSpec, Env, Task

    async def mic(bg, acoustics):
        sp = AgentSpec(chunk_ms=100, audio="user.audio", sr=SR)
        env = Env({"user": _Talker(Audio.silence(10, SR))}, sp, max_ms=1000, acoustics=acoustics, background=[bg])
        obs = await env.reset(Task(id="t", scenario={}), seed=0)
        out = []
        while not env.done:
            obs, _, _ = await env.step([])
            out += [x for f in obs if f.stream == "user.audio" for x in f.data.samples]
        return env, out

    env_d, y_dry = asyncio.run(mic(dry, {"room": "bathroom"}))
    env_r, y_rec = asyncio.run(mic(rec, {"room": "bathroom"}))
    _, y_none = asyncio.run(mic(rec, None))
    tail = slice(round(0.5 * SR), SR)
    assert y_rec[tail] == y_none[tail]  # the recording: as it is (no device chain here)
    assert y_dry[tail] != y_rec[tail]  # the bed: through the room
    spec = lambda y: [abs(v) for v in __import__("numpy").fft.rfft(__import__("numpy").array(y[tail], dtype=float))]
    sd, sr_ = spec(y_dry), spec(y_rec)
    hi = slice(len(sd) * 3 // 4, len(sd))  # the tiled room's late response darkens the bed's treble a little, keeps its level
    assert sum(sd[hi]) < sum(sr_[hi]) and abs(active_level(Audio(array("h", y_dry[tail]), SR)) - active_level(Audio(array("h", y_rec[tail]), SR))) < 3
    # the room for the surroundings
    from interaction_gym.user import Behaviors, LLMSource, UserSim, Voice
    from interaction_gym.soundscape import Soundscape

    from interaction_gym.clients import FakeChat

    user = UserSim(LLMSource(FakeChat(["Hello ###STOP###"])), Voice(), listener=None, interrupt=None, behaviors=Behaviors(), soundscape=Soundscape(bank=None))
    car = Task(id="c", scenario={"profile": {"surroundings": "car"}})
    assert user.surroundings(car) == "car" and A.room_for("car") == "car" and A.room_for(None) == "procthor"
    sp = AgentSpec(chunk_ms=100, audio="user.audio", sr=SR)
    env = Env({"user": user}, sp, max_ms=1000, acoustics={"room": "auto"})
    asyncio.run(env.reset(car, seed=1))
    assert env.room.room.name == "car"
    asyncio.run(env.reset(Task(id="h", scenario={"profile": {"surroundings": "home"}}), seed=1))
    assert env.room.room.name.startswith("val") and not env.room.room.name.endswith("bathroom")  # a bank room, not the bathroom
    # the draws come from the seed and the task: another task with the same seed gets another room (and may get another
    # device); the same task again gets the same; env.acoustics.seed pins them
    first = env.room.room.name
    asyncio.run(env.reset(Task(id="h", scenario={"profile": {"surroundings": "home"}}), seed=1))
    assert env.room.room.name == first
    names = set()
    for tid in ("h2", "h3", "h4"):
        asyncio.run(env.reset(Task(id=tid, scenario={"profile": {"surroundings": "home"}}), seed=1))
        names.add(env.room.room.name)
    assert first not in names or len(names) > 1
    kinds = {A.room_for("home", s).split(":")[1] for s in range(40)}
    assert kinds == {"living", "kitchen", "bedroom"} and A.room_for("home", 3) == A.room_for("home", 3)
    hw = {A.scene({"room": "car", "hardware": "random"}, int(__import__("hashlib").sha1(f"1:{t}".encode()).hexdigest()[:8], 16)).hardware.name for t in ("a", "b", "c", "d", "e", "f")}
    assert len(hw) > 1
    env2 = Env({"user": user}, sp, max_ms=1000, acoustics={"room": "auto", "seed": 5})
    asyncio.run(env2.reset(Task(id="x", scenario={"profile": {"surroundings": "home"}}), seed=1))
    asyncio.run(env.reset(Task(id="y", scenario={"profile": {"surroundings": "home"}}), seed=1))
    pinned = env2.room.room.name
    asyncio.run(env2.reset(Task(id="z", scenario={"profile": {"surroundings": "home"}}), seed=2))
    assert env2.room.room.name == pinned
