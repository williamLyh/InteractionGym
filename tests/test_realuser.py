"""realuser: a real recording's profile, its continued noise floor, and synthesized turns matched into it."""

import math
import random
from array import array

import pytest

from interaction_gym.audio import Audio, active_level, frame_levels

np = pytest.importorskip("numpy")

from interaction_gym import realuser  # noqa: E402

SR = 16000


def _tone(t, freqs, amp):
    return sum(amp * np.sin(2 * math.pi * f * t) for f in freqs) / len(freqs)


def recording(floor_dbfs: float = -40.0, speech_dbfs: float = -20.0, breath: bool = True, seed: int = 1) -> Audio:
    """3 s: a steady low-passed noise floor, two 'words' (tone bursts), and a breath between them that is louder than
    the floor but not speech."""
    rng = np.random.default_rng(seed)
    n = 3 * SR
    t = np.arange(n) / SR
    noise = rng.standard_normal(n)
    noise = np.convolve(noise, np.ones(8) / 8, mode="same")  # dull it: a room, not white noise
    noise *= 10 ** (floor_dbfs / 20) / (np.sqrt(np.mean(noise ** 2)) + 1e-12)
    x = noise.copy()
    for a, b in ((0.4, 1.2), (1.6, 2.4)):
        i, j = int(a * SR), int(b * SR)
        env = np.hanning(j - i) ** 0.3
        seg = np.convolve(rng.standard_normal(j - i), np.ones(6) / 6, mode="same") * env  # a dull broadband 'voice'
        x[i:j] += seg * 10 ** (speech_dbfs / 20) / (np.sqrt(np.mean(seg ** 2)) + 1e-12)
    if breath:
        i, j = int(2.55 * SR), int(2.75 * SR)
        br = rng.standard_normal(j - i) * np.hanning(j - i)
        x[i:j] += br * 10 ** ((floor_dbfs + 14) / 20) / (np.sqrt(np.mean(br ** 2)) + 1e-12)
    return realuser._from_f(x, SR)


def dbfs(audio: Audio) -> float:
    return realuser._dbfs(realuser._to_f(audio))


def test_analyze_reads_floor_speech_and_pauses():
    rv = realuser.analyze(recording())
    assert abs(rv.floor_dbfs - -40) < 2.5
    assert abs(rv.speech_dbfs - -20) < 3.5  # active-speech RMS over the envelope edges too
    assert rv.bed_kind == "gaps" and rv.bed.dur_ms >= 300
    assert not rv.gated
    # the bed is pause material: no frame of it is far above the floor (the words and the breath are not in it)
    assert max(frame_levels(rv.bed)) < rv.floor_dbfs + 8
    assert rv.describe()["snr_db"] == pytest.approx(rv.speech_dbfs - rv.floor_dbfs, abs=0.1)


def test_continue_bed_sits_at_the_floor_without_bursts():
    rv = realuser.analyze(recording())
    bed = realuser.continue_bed(rv, 10_000, seed=3)
    assert bed.dur_ms == 10_000 and bed.sr == SR
    assert abs(dbfs(bed) - rv.floor_dbfs) < 1.5
    lv = np.array([realuser._dbfs(realuser._to_f(bed)[i:i + SR // 20]) for i in range(0, len(bed) - SR // 20, SR // 20)])
    assert lv.max() - np.median(lv) < 8  # the breath never comes back as an echo
    assert realuser.continue_bed(rv, 10_000, seed=3) == bed  # seeded


def test_continue_bed_without_pauses_is_a_stationary_texture():
    rv = realuser.analyze(recording()[int(0.4 * SR):int(1.2 * SR)])  # one word, no pause at all
    assert rv.bed_kind == "quietest"
    bed = realuser.continue_bed(rv, 4_000)
    assert bed.dur_ms == 4_000 and abs(dbfs(bed) - rv.floor_dbfs) < 1.5


def test_match_takes_the_real_level_colour_and_edges():
    rv = realuser.analyze(recording())
    rng = np.random.default_rng(7)
    synth = rng.standard_normal(2 * SR)  # a bright, flat 'voice' at -30 dBFS
    synth *= 10 ** (-30 / 20) / np.sqrt(np.mean(synth ** 2))
    synth = realuser._from_f(synth, SR)
    out = realuser.match(synth, rv)
    assert out.sr == SR and len(out) == len(synth)
    assert abs(active_level(out) - rv.speech_dbfs) < 1.0
    before = np.abs(np.array(realuser._ltas(realuser._to_f(synth), SR)) - np.array(rv.ltas))
    after = np.abs(np.array(realuser._ltas(realuser._to_f(out), SR)) - np.array(rv.ltas))
    f = np.fft.rfftfreq(realuser.N_FFT, 1 / SR)
    band = (f >= realuser.LO_HZ) & (f <= realuser.HI_HZ)
    assert after[band].mean() < before[band].mean() * 0.6  # the colour moved toward the recording's
    assert max(abs(v) for v in out.samples[:8]) < 200 and max(abs(v) for v in out.samples[-8:]) < 200  # faded edges


def test_match_resamples_to_the_recording_rate():
    rv = realuser.analyze(recording())
    out = realuser.match(Audio.silence(500, 24000), rv)
    assert out.sr == SR and out.dur_ms == 500


def test_gated_recording_is_flagged_and_can_be_filled():
    rec = recording(floor_dbfs=-85.0)
    rv = realuser.analyze(rec)
    assert rv.gated and rv.floor_dbfs < realuser.GATED_DBFS
    filled = realuser.prepare_reference(rec, rv, fill_dbfs=-50.0)
    assert abs(realuser.analyze(filled).floor_dbfs - -50) < 3
    assert realuser.prepare_reference(recording(), realuser.analyze(recording())) == recording()  # unchanged when not gated


def test_recorded_first_turn_from_scenario(tmp_path):
    from interaction_gym import Task

    rec = recording()
    p = tmp_path / "u0.wav"
    rec.write_wav(p)
    assert realuser.recorded_first_turn(Task(scenario={})) is None
    assert realuser.recorded_first_turn(Task(scenario={"first_turn": "hello there"})) is None
    a, text = realuser.recorded_first_turn(Task(scenario={"first_turn": {"audio": str(p), "text": "hi"}}))
    assert a == rec and text == "hi"
    a, _ = realuser.recorded_first_turn(Task(scenario={"turns": [{"audio": rec, "text": "hi"}, "then this"]}))
    assert a == rec


# ---------------------------------------------------------------- in an episode


def _run_episode(rec: Audio, real_bed: bool, acoustics=None):
    import asyncio

    from interaction_gym import AgentSpec, Env, Task
    from interaction_gym.agents import CannedAgent
    from interaction_gym.clients import FakeSpeech
    from interaction_gym.traj import episode
    from interaction_gym.user import ResponseDelay, ScriptSource, TurnTaking, UserSim, Voice

    sp = AgentSpec(chunk_ms=100, audio="user.audio", sr=SR)
    turns = [{"audio": rec, "text": "are there any alarms for today"}, "move it to half past seven please"]
    user = UserSim(ScriptSource(turns), voice=Voice(FakeSpeech(sr=SR)), listener=None, interrupt=None, behaviours=[],
                   timing=TurnTaking(response_delay=ResponseDelay(), yield_after_ms=None, nudge_after_ms=10_000), real_bed=real_bed)
    env = Env({"user": user}, sp, max_ms=12_000, end_idle_ms=2000, acoustics=acoustics)
    agent = CannedAgent(["You have one alarm today at seven."], sp, reply_after=300)

    async def main():
        obs, mic = await env.reset(Task(id="real-1", scenario={}), seed=0), []
        while not env.done and not env.truncated:
            obs, _, _ = await env.step(agent.act(env.t, obs))
            mic += [f.data for f in obs if f.stream == "user.audio"]
        out = mic[0]
        for m in mic[1:]:
            out = out + m
        return episode(env, "e"), out

    return asyncio.run(main())


def _rms_db(audio: Audio, a_ms: int, b_ms: int) -> float:
    return dbfs(audio[a_ms * SR // 1000:b_ms * SR // 1000])


def test_episode_marks_sources_and_continues_the_real_floor():
    rec = recording()
    ep, mic = _run_episode(rec, real_bed=True)
    users = [t for t in ep["turns"] if t["role"] == "user"]
    assert [t["source"] for t in users] == ["real", "synth"]
    assert ep["meta"]["user"]["real_turn"]["bed"] == "gaps" and ep["meta"]["user"]["real_turn"]["gated"] is False
    (bg,) = ep["meta"]["env"]["background"] if "env" in ep["meta"] and "background" in ep["meta"]["env"] else ep["meta"]["background"]
    assert bg["type"] == "real_turn" and bg["under_real"] == "mute" and abs(bg["level_dbfs"] - -40) < 2.5
    u0 = users[0]
    # under the real turn the microphone is the recording alone (the bed is faded out there): same level as the clip
    assert abs(_rms_db(mic, u0["start_time"] + 200, u0["end_time"] - 200) - dbfs(rec[200 * SR // 1000:-200 * SR // 1000])) < 1.0
    # right after it, in the gap before the agent speaks, the floor continues at the recording's floor
    assert abs(_rms_db(mic, u0["end_time"] + 200, u0["end_time"] + 500) - -40) < 2.5
    # the cloned second turn (silence from FakeSpeech) sits on the same floor, not on digital silence
    u1 = users[1]
    assert abs(_rms_db(mic, u1["start_time"] + 100, u1["end_time"] - 100) - -40) < 2.5


def test_episode_without_the_bed_is_unchanged_but_still_marks_sources():
    rec = recording()
    ep, mic = _run_episode(rec, real_bed=False)
    users = [t for t in ep["turns"] if t["role"] == "user"]
    assert [t["source"] for t in users] == ["real", "synth"]
    assert not any(bg.get("type") == "real_turn" for bg in ep["meta"].get("background", []) + ep["meta"].get("env", {}).get("background", []))
    assert _rms_db(mic, users[0]["end_time"] + 200, users[0]["end_time"] + 500) < -55  # the default quiet floor, not the recording's


def test_real_turn_bypasses_the_room():
    pytest.importorskip("realecho")
    rec = recording()
    ep, mic = _run_episode(rec, real_bed=True, acoustics={"room": "bathroom"})
    u0 = [t for t in ep["turns"] if t["role"] == "user"][0]
    a, b = (u0["start_time"] + 200) * SR // 1000, (u0["end_time"] - 200) * SR // 1000
    x, y = realuser._to_f(mic)[a:b], realuser._to_f(rec)[200 * SR // 1000:-200 * SR // 1000][: b - a]
    corr = float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))
    assert corr > 0.9  # as recorded, not reverberated through the bathroom


# ---------------------------------------------------------------- recordings in the turn-taking


def test_next_pause_finds_the_word_boundary():
    rec = recording()  # words at 0.4-1.2 s and 1.6-2.4 s: the pause between them starts at 1.2 s
    assert 1180 <= realuser.next_pause(rec, 800) <= 1260
    assert realuser.next_pause(rec, 700, max_ahead_ms=200) == 700  # nothing within reach: cut where asked
    assert 1180 <= realuser.next_pause(rec, 1200) <= 1260  # already in a pause


def test_real_turns_source_places_recordings_and_keeps_the_script_in_order():
    import asyncio

    from interaction_gym import Task
    from interaction_gym.user import ScriptSource

    rec = recording()
    src = realuser.RealTurns(ScriptSource(["second", "fourth", "fifth"]), [{"audio": rec, "text": "first"}, {"audio": rec, "text": "third"}])
    assert src.at == (0, 2) and src.first.text == "first" and src.first.audio is rec
    out = [asyncio.run(src.next(i, Task(), [])) for i in range(5)]
    assert [t.text for t in out] == ["first", "second", "third", "fourth", "fifth"]
    assert [t.audio is not None for t in out] == [True, False, True, False, False]
    # a barge-in is a reaction, never a new-topic recording
    assert asyncio.run(src.next(2, Task(), [], barge_in=True)).text == "fourth"
    assert src.profile()["real_turns"] == {"n": 2, "at": [0, 2]}
    assert realuser.recorded_first_turn(Task(), src)[1] == "first"


def test_talked_over_recording_stops_at_a_word_boundary():
    import asyncio

    from interaction_gym import AgentSpec, Env, Task
    from interaction_gym.clients import FakeSpeech
    from interaction_gym.core import Chunk, Frame
    from interaction_gym.traj import episode
    from interaction_gym.user import ScriptSource, TurnTaking, UserSim, Voice

    rec = recording()  # 3 s; the pause between the words is 1.2-1.6 s
    sp = AgentSpec(chunk_ms=100, audio="user.audio", sr=SR)
    user = UserSim(ScriptSource([{"audio": rec, "text": "first words then more"}]), voice=Voice(FakeSpeech(sr=SR)), listener=None,
                   interrupt=None, behaviours=[], timing=TurnTaking(yield_after_ms=300))
    env = Env({"user": user}, sp, max_ms=5000, end_idle_ms=1500)

    async def main():
        obs = await env.reset(Task(id="cut"), seed=0)
        while not env.done and not env.truncated:
            act = []
            if env.t == 500:  # the agent starts talking over the recording at 0.5 s; the user yields 300 ms later (0.8 s)
                act = [Frame(sp.out, env.t, Chunk("a0", env.t, 2000, Audio.silence(2000, SR), "wait wait", first=True, last=True))]
            obs, _, _ = await env.step(act)
        return episode(env, "e")

    ep = asyncio.run(main())
    u0 = [t for t in ep["turns"] if t["role"] == "user"][0]
    assert u0["source"] == "real" and 1180 <= u0["end_time"] <= 1300  # cut in the pause, not mid-word at 800 ms
    assert u0.get("unsaid")  # the rest of its words are known to be unsaid


def test_latest_real_recording_becomes_the_reference_and_the_bed():
    """Two recordings with different floors: clones after the second follow it, and so does the bed under the episode."""
    import asyncio

    from interaction_gym import AgentSpec, Env, Task
    from interaction_gym.agents import CannedAgent
    from interaction_gym.clients import FakeSpeech
    from interaction_gym.core import SwitchingBackground
    from interaction_gym.traj import episode
    from interaction_gym.user import ResponseDelay, ScriptSource, TurnTaking, UserSim, Voice

    quiet, loud = recording(floor_dbfs=-50.0, seed=1), recording(floor_dbfs=-30.0, seed=2)
    sp = AgentSpec(chunk_ms=100, audio="user.audio", sr=SR)
    src = realuser.RealTurns(ScriptSource(["second turn with enough words", "fourth turn with enough words"]),
                             [{"audio": quiet, "text": "first words then more"}, {"audio": loud, "text": "third words then more"}])
    voice = Voice(FakeSpeech(sr=SR), clone=FakeSpeech(sr=SR))
    user = UserSim(src, voice=voice, listener=None, interrupt=None, behaviours=[],
                   timing=TurnTaking(response_delay=ResponseDelay(), yield_after_ms=None, nudge_after_ms=10_000), real_bed=True)
    env = Env({"user": user}, sp, max_ms=25_000, end_idle_ms=2000)
    agent = CannedAgent(["one.", "two.", "three.", "four."], sp, reply_after=300)
    refs = []

    async def main():
        obs, mic = await env.reset(Task(id="two-recs", scenario={}), seed=0), []
        while not env.done and not env.truncated:
            obs, _, _ = await env.step(agent.act(env.t, obs))
            mic += [f.data for f in obs if f.stream == "user.audio"]
            st = env.sim.states["user"] if hasattr(env.sim, "states") else None
            if st is not None and st.get("ref") is not None and (not refs or refs[-1] is not st["ref"]):
                refs.append(st["ref"])
        out = mic[0]
        for m in mic[1:]:
            out = out + m
        return episode(env, "e"), out

    ep, mic = asyncio.run(main())
    users = [t for t in ep["turns"] if t["role"] == "user"]
    assert [t["source"] for t in users] == ["real", "synth", "real", "synth"]
    bg = [b for b in ep["meta"]["env"]["background"] if b.get("type") == "real_turn"]
    assert len(bg) == 1 and len(bg[0]["switches"]) == 1 and bg[0]["switches"][0]["turn"] == users[2]["id"]
    assert bg[0]["switches"][0]["at"] == users[2]["start_time"]
    assert isinstance(env.background[0], SwitchingBackground) and len(env.background[0].pieces) == 1
    # the bed after the second recording sits at its floor, not the first one's
    gap1 = _rms_db(mic, users[0]["end_time"] + 400, users[1]["start_time"] - 100) if users[1]["start_time"] - users[0]["end_time"] > 600 else None
    gap2 = _rms_db(mic, users[2]["end_time"] + 400, users[3]["start_time"] - 100)
    assert abs(gap2 - (-30.0)) < 4.0, gap2
    if gap1 is not None:
        assert abs(gap1 - (-50.0)) < 4.0, gap1
    assert ep["meta"]["user"]["real_turn"]["later"][0]["turn"] == users[2]["id"]


def test_voice_reference_follows_the_latest_real_turn_only_with_words():
    from interaction_gym.clients import FakeSpeech
    from interaction_gym.core import Segment
    from interaction_gym.user import Voice

    a, b = recording(seed=1), recording(floor_dbfs=-30.0, seed=2)
    v = Voice(FakeSpeech(sr=SR), clone=FakeSpeech(sr=SR))
    ref = v.reference(Segment("u0", 0, a.dur_ms, a, text="first words then more", source="real"), None)
    assert ref is not None and ref[2] is not None and abs(ref[2].floor_dbfs - (-40.0)) < 4
    same = v.reference(Segment("u1", 5000, 1000, Audio.silence(1000, SR), text="synth words here", source="synth"), ref)
    assert same is ref
    short = v.reference(Segment("u2", 7000, b.dur_ms, b, text="ok", source="real"), ref)
    assert short is ref  # too few words to be a clone reference
    new = v.reference(Segment("u3", 9000, b.dur_ms, b, text="third words then more", source="real"), ref)
    assert new is not ref and abs(new[2].floor_dbfs - (-30.0)) < 4
    fixed = Voice(FakeSpeech(sr=SR), clone=FakeSpeech(sr=SR), latest_real=False)
    assert fixed.reference(Segment("u3", 9000, b.dur_ms, b, text="third words then more", source="real"), ref) is ref


def test_canned_agent_times_cjk_by_characters_and_can_speak_audio():
    from interaction_gym import AgentSpec
    from interaction_gym.agents import CannedAgent
    from interaction_gym.core import Chunk, Frame

    sp = AgentSpec(chunk_ms=100, audio="user.audio", sr=SR)
    heard = [Frame("user.speech", 0, Chunk("u0", 0, 1000, Audio.silence(1000, SR), "调暗一点", first=True, last=True))]
    text = CannedAgent(["好的，客厅的灯已经调暗了。"], sp, reply_after=0)
    text.act(0, heard)
    seg = text.act(1000, [])[0].data
    assert 1500 <= seg.dur <= 3500, seg.dur  # 11 characters at a few per second, not one "word" of 294 ms
    clip = Audio.silence(2345, SR)
    spoken = CannedAgent(["好的，客厅的灯已经调暗了。"], sp, reply_after=0, audio=[clip])
    spoken.act(0, heard)
    seg = spoken.act(1000, [])[0].data
    assert seg.dur == 2345 and seg.data is clip and seg.text == "好的，客厅的灯已经调暗了。"
    assert spoken.describe()["kind"] == "audio"
    streaming = CannedAgent(["好的，客厅的灯已经调暗了。"], sp, reply_after=0, audio=[clip], streaming=True)
    streaming.act(0, heard)
    c = streaming.act(1000, [])[0].data
    assert isinstance(c, Chunk) and c.first and c.dur == 100 and isinstance(c.data, Audio) and len(c.text) >= 0


def _spaced_words(n_words: int, word_ms: int, gap_ms: int, seed: int = 3) -> Audio:
    """Words (dull noise bursts) separated by gaps of ``gap_ms`` on a faint floor."""
    rng = np.random.default_rng(seed)
    parts = []
    for k in range(n_words):
        w = np.convolve(rng.standard_normal(word_ms * SR // 1000), np.ones(6) / 6, mode="same") * np.hanning(word_ms * SR // 1000) ** 0.3
        parts.append(w * 10 ** (-20 / 20) / (np.sqrt(np.mean(w ** 2)) + 1e-12))
        if k + 1 < n_words:
            parts.append(rng.standard_normal(gap_ms * SR // 1000) * 10 ** (-70 / 20))
    x = np.concatenate([np.zeros(SR // 10)] + parts + [np.zeros(SR // 10)])
    return Audio(array("h", np.clip(np.round(x * 32768), -32768, 32767).astype(np.int16).tobytes()), SR)


def test_pace_counts_in_sentence_pauses_and_the_pace_screen_catches_spaced_out_words():
    text = "one two three four five six"
    dense, spaced = _spaced_words(6, 250, 120), _spaced_words(6, 250, 800)
    pd, ps = realuser.pace(dense, text), realuser.pace(spaced, text)
    assert pd["pauses_ms"] == [] and ps["pauses_ms"] and min(ps["pauses_ms"]) >= 700
    assert pd["units_per_s"] > 2 * ps["units_per_s"]
    assert realuser.paced_like(dense, text, dense, text)
    assert not realuser.paced_like(spaced, text, dense, text)
    # the squeeze leaves pauses of the allowed length and the words themselves
    sq = realuser.squeeze_pauses(spaced, 300, text)
    pq = realuser.pace(sq, text)
    assert max(pq["pauses_ms"]) <= 320 and pq["units_per_s"] > 0.6 * pd["units_per_s"]  # 300 ms gaps against 120 ms
    assert realuser.paced_like(sq, text, dense, text)


def test_voice_resynthesizes_then_squeezes_a_clone_that_spaces_its_words():
    import asyncio

    from interaction_gym import Task
    from interaction_gym.user import UserTurn, Voice

    text = "one two three four five six"
    dense, spaced = _spaced_words(6, 250, 120), _spaced_words(6, 250, 800)

    class Spacer:
        """A cloning TTS whose output spaces the words out; ``good_on`` says which call (1-based) comes out dense."""
        clones = True
        sr = SR

        def __init__(self, good_on: int | None):
            self.calls, self.good_on = 0, good_on

        async def synth(self, text, voice="default", instructions=None, ref_audio=None, ref_text=None, language=None, **kw):
            self.calls += 1
            return dense if self.calls == self.good_on else spaced

    ref = (dense, text, None)
    for good_on, calls, squeezed in ((1, 1, False), (2, 2, False), (None, 2, True)):
        tts = Spacer(good_on)
        voice = Voice(tts, clone=tts, leveling=None, match_real=False)
        seg = asyncio.run(voice.render("u1", 0, UserTurn(text=text), Task(id="t", scenario={}), ref=ref))
        assert tts.calls == calls, (good_on, tts.calls)
        p = realuser.pace(seg.data, text)
        assert max(p["pauses_ms"], default=0) <= 620, (good_on, p)
        assert (seg.dur < spaced.dur_ms - 500) == squeezed or not squeezed
    assert Voice(Spacer(1), clone=Spacer(1)).profile(Task(id="t", scenario={}))["clone"]["pace_check"] is True
    off = Voice(Spacer(None), clone=Spacer(None), leveling=None, match_real=False, pace_check=False)
    seg = asyncio.run(off.render("u1", 0, UserTurn(text=text), Task(id="t", scenario={}), ref=ref))
    assert seg.dur == spaced.dur_ms


def test_trim_to_speech_removes_imitated_room_before_the_first_word():
    """3 s of room 25 dB under the words before the first one: a peak-relative trim keeps it, the speech trim does not."""
    rng = np.random.default_rng(5)
    room = rng.standard_normal(3 * SR) * 10 ** (-45 / 20)
    words = _spaced_words(4, 250, 120)
    x = np.concatenate([room, np.frombuffer(words.samples.tobytes(), dtype=np.int16).astype(np.float64) / 32768, room[: SR // 2]])
    a = Audio(array("h", np.clip(np.round(x * 32768), -32768, 32767).astype(np.int16).tobytes()), SR)
    t = realuser.trim_to_speech(a)
    assert 3000 - 200 <= a.dur_ms - t.dur_ms <= 3000 + 500, (a.dur_ms, t.dur_ms)
    assert abs(realuser.pace(t, "a b c d")["span_ms"] - realuser.pace(a, "a b c d")["span_ms"]) <= 40


def test_tightly_cut_headset_recording_has_a_silent_floor_not_word_decay():
    """Words with digital silence only in the last 150 ms (a headset clip cut tight): the floor is that silence, and
    the continued bed is silence too, not the quietest frames of the words' decay."""
    words = _spaced_words(5, 300, 60)  # 60 ms gaps: no usable pause
    x = np.frombuffer(words.samples.tobytes(), dtype=np.int16).astype(np.float64) / 32768
    x = x[SR // 10 - SR // 50:]  # keep 20 ms of lead
    x[-(SR * 3 // 20):] = 0.0  # 150 ms of digital silence at the end
    a = Audio(array("h", np.clip(np.round(x * 32768), -32768, 32767).astype(np.int16).tobytes()), SR)
    rv = realuser.analyze(a)
    assert rv.bed_kind == "silence" and rv.gated and rv.floor_dbfs < -90, (rv.bed_kind, rv.floor_dbfs)
    bed = realuser.continue_bed(rv, 2000, seed=1)
    assert dbfs(bed) < -80, dbfs(bed)


def test_a_click_before_the_words_is_not_speech():
    """A 20 ms pop at the start of a recording (an 8 kHz phone line opening) must not start the spoken span: the lead
    silence would then be read as a 1.5 s in-sentence pause and the speaker's rate halved; nor is it kept by the trim."""
    rng = np.random.default_rng(5)
    words = _spaced_words(4, 300, 100)
    click = rng.standard_normal(SR // 50) * 10 ** (-20 / 20)  # 20 ms at -20 dBFS
    lead = rng.standard_normal(SR * 3 // 2) * 10 ** (-70 / 20)  # 1.5 s of faint room
    w = np.array(words.samples, np.float32) / 32768
    x = np.concatenate([click, lead, w])
    audio = Audio(array("h", np.clip(np.round(x * 32768), -32768, 32767).astype(np.int16).tobytes()), SR)
    text = "one two three four"
    clean, popped = realuser.pace(words, text), realuser.pace(audio, text)
    assert popped["pauses_ms"] == [] and abs(popped["span_ms"] - clean["span_ms"]) <= 40
    assert abs(popped["units_per_s"] - clean["units_per_s"]) < 0.1 * clean["units_per_s"]
    assert realuser.trim_to_speech(audio).dur_ms <= words.dur_ms + 400 + 40


def test_a_listening_sound_is_kept_short_and_under_the_speech_level():
    """A backchannel token a cloning TTS says as a full word ("okay", 1.06 s at full level in the duplex demo) is
    re-synthesized, then swapped for the language's plainest sound when still long, and sits ``backchannel_db`` under
    the speech level; the segment carries the words actually said."""
    import asyncio

    from interaction_gym.core import Task
    from interaction_gym.user import UserTurn, Voice

    long_word, short = _spaced_words(2, 500, 100), _spaced_words(1, 300, 0)

    class Wordy:
        clones = True
        sr = SR
        calls: list = []

        async def synth(self, text, voice="default", instructions=None, ref_audio=None, ref_text=None, language=None, **kw):
            self.calls.append(text)
            return long_word if text == "okay" else short

    tts = Wordy()
    voice = Voice(tts, clone=tts, leveling=None)
    ref = (short, "mm-hmm mm-hmm mm-hmm", None)
    seg = asyncio.run(voice.render("s1", 0, UserTurn("okay", kind="backchannel", expects="ignore"), Task(id="t"), ref))
    assert tts.calls == ["okay", "okay", "mm-hmm"] and seg.text == "mm-hmm" and seg.kind == "backchannel"
    assert realuser.pace(seg.data, "mm-hmm")["span_ms"] <= 600
    assert abs((active_level(seg.data) - active_level(short)) - voice.backchannel_db) < 0.5
    tts.calls.clear()
    seg = asyncio.run(voice.render("s2", 0, UserTurn("mm-hmm", kind="backchannel", expects="ignore"), Task(id="t"), ref))
    assert tts.calls == ["mm-hmm"] and seg.text == "mm-hmm"  # a short sound is taken as is


def test_the_room_a_clone_imitates_is_judged_by_the_reference_snr():
    """A far-field reference (words 11 dB over its room): the clone's imitated room, 16 dB under its words, is not
    speech, so the trim removes it; with the fixed 22 dB it would pass as words (the raw clip also holds digital
    silence, which makes its 5th-percentile floor useless)."""
    from interaction_gym.user import Voice

    rng = np.random.default_rng(9)
    def noise(ms, db): return rng.standard_normal(ms * SR // 1000) * 10 ** (db / 20)
    def audio(x): return Audio(array("h", np.clip(np.round(x * 32768), -32768, 32767).astype(np.int16).tobytes()), SR)
    words = np.array(_spaced_words(3, 300, 150).samples, np.float32) / 32768
    real = audio(np.concatenate([noise(800, -34), words + noise(len(words) * 1000 // SR, -34)[: len(words)], noise(600, -34)]))
    rv = realuser.analyze(real)
    assert 9 <= rv.speech_dbfs - rv.floor_dbfs <= 14
    ref = (real, "one two three", rv)
    below = Voice._below_db(ref)
    assert 8 <= below < 22 and Voice._below_db((real, "one two three", None)) == 22.0
    clone = audio(np.concatenate([noise(1000, -38), noise(300, -90), words, noise(400, -38), noise(300, -90)]))
    assert realuser.trim_to_speech(clone).dur_ms > len(words) * 1000 // SR + 1200  # the fixed 22 dB keeps the room
    trimmed = realuser.trim_to_speech(clone, below_db=below)
    assert trimmed.dur_ms <= len(words) * 1000 // SR + 150 + 250 + 40


def test_without_numpy_a_recorded_first_turn_still_clones_and_squeeze_still_works(monkeypatch):
    """The realuser extra is optional: without numpy a recorded reference is used unmatched (a warning, not an error),
    the continued floor is off, and the pause squeeze (plain Python) still runs."""
    import warnings

    from interaction_gym.user import Voice

    def no_numpy():
        raise ImportError("interaction_gym.realuser needs numpy (pip install 'interaction-gym[acoustics]')")

    monkeypatch.setattr(realuser, "_np", no_numpy)
    words = _spaced_words(4, 250, 900)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        ref = Voice(clone=False).make_reference(words, "one two three four", real=True)
    assert ref[2] is None and any("numpy" in str(x.message) for x in w)
    squeezed = realuser.squeeze_pauses(words, 300, "one two three four")
    assert squeezed.dur_ms < words.dur_ms - 1500 and max(realuser.pace(squeezed, "one two three four")["pauses_ms"], default=0) <= 320
