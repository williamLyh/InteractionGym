"""``agents.speech.SteadySpeech``: an agent's replies in one preset voice, one seed, levelled and paced like the first."""

import asyncio
from array import array

import pytest

np = pytest.importorskip("numpy")

from interaction_gym.agents.speech import SteadySpeech  # noqa: E402
from interaction_gym.audio import Audio, active_level  # noqa: E402
from interaction_gym import realuser  # noqa: E402

SR = 16000


def words(n: int, word_ms: int, gap_ms: int, level_db: float = -12.0, seed: int = 3) -> Audio:
    rng = np.random.default_rng(seed)
    parts = []
    for k in range(n):
        w = np.convolve(rng.standard_normal(word_ms * SR // 1000), np.ones(6) / 6, mode="same") * np.hanning(word_ms * SR // 1000) ** 0.3
        parts.append(w * 10 ** (level_db / 20) / (np.sqrt(np.mean(w ** 2)) + 1e-12))
        if k + 1 < n:
            parts.append(rng.standard_normal(gap_ms * SR // 1000) * 10 ** (-70 / 20))
    x = np.concatenate([np.zeros(SR // 5)] + parts + [np.zeros(SR // 5)])
    return Audio(array("h", np.clip(np.round(x * 32768), -32768, 32767).astype(np.int16).tobytes()), SR)


class Preset:
    """A preset-voice TTS that records its calls and serves ``outputs`` in order (else a loud dense rendering)."""
    model, sr = "preset", SR

    def __init__(self, outputs=()):
        self.calls, self.outputs = [], list(outputs)

    async def synth(self, text, voice="default", instructions=None, ref_audio=None, ref_text=None, language=None, seed=None):
        self.calls.append({"text": text, "voice": voice, "seed": seed, "ref": ref_audio is not None})
        return self.outputs.pop(0) if self.outputs else words(len(text.split()), 220, 90, level_db=-6.0, seed=len(self.calls))


def test_one_voice_one_seed_every_reply_levelled():
    tts = Preset()
    sp = SteadySpeech(tts, seed=7, level_dbfs=-23.0)
    a = asyncio.run(sp.synth("Sure, I can help with that today.", "aiden", language="English"))
    b = asyncio.run(sp.synth("Thursday works. What time is best for you?", "aiden", language="English"))
    assert [c["voice"] for c in tts.calls] == ["aiden", "aiden"] and [c["seed"] for c in tts.calls] == [7, 7]
    assert not any(c["ref"] for c in tts.calls)  # never cloned: the preset voice itself
    assert abs(active_level(a) + 23) < 1.5 and abs(active_level(b) + 23) < 1.5  # the preset's -6 dBFS brought to the call's level
    assert sp.ref is not None and sp.ref[1] == "Sure, I can help with that today."
    assert sp.log == {"synth": 2, "resynth": 0, "squeezed": 0}
    sp.reset()
    assert sp.ref is None


def test_a_short_first_reply_does_not_set_the_pace():
    tts = Preset()
    sp = SteadySpeech(tts, ref_min_words=3)
    asyncio.run(sp.synth("Okay.", "aiden"))
    assert sp.ref is None
    asyncio.run(sp.synth("Got it, a blood test for Thursday.", "aiden"))
    assert sp.ref is not None and sp.ref[1].startswith("Got it")


def test_a_spaced_out_reply_is_re_synthesized_with_another_seed_then_squeezed():
    text = "one two three four five six"
    dense, spaced = words(6, 220, 90), words(6, 220, 900)
    # the retry comes out dense: taken
    sp = SteadySpeech(Preset([dense, spaced, dense]), seed=1)
    asyncio.run(sp.synth("Sure, I can help with that today.", "aiden"))
    out = asyncio.run(sp.synth(text, "aiden"))
    assert sp.log["resynth"] == 1 and sp.log["squeezed"] == 0 and abs(out.dur_ms - sp._level(dense).dur_ms) <= 40
    assert [c["seed"] for c in sp.tts.calls] == [1, 1, 2]
    # the retry spaced too: pauses squeezed to the first reply's own
    sp2 = SteadySpeech(Preset([dense, spaced, spaced]), seed=1)
    asyncio.run(sp2.synth("Sure, I can help with that today.", "aiden"))
    out2 = asyncio.run(sp2.synth(text, "aiden"))
    assert sp2.log["resynth"] == 1 and sp2.log["squeezed"] == 1
    assert max(realuser.pace(out2, text)["pauses_ms"], default=0) <= 320 and out2.dur_ms < spaced.dur_ms - 2000


def test_pace_check_off_keeps_every_rendering():
    dense, spaced = words(6, 220, 90), words(6, 220, 900)
    sp = SteadySpeech(Preset([dense, spaced]), pace_check=False)
    asyncio.run(sp.synth("Sure, I can help with that today.", "aiden"))
    out = asyncio.run(sp.synth("one two three four five six", "aiden"))
    assert sp.log == {"synth": 2, "resynth": 0, "squeezed": 0} and out.dur_ms >= spaced.dur_ms - 500
