"""Real user audio in a simulated episode: a recorded turn as the user's first (or any new-topic) turn, the later
synthesized turns made to sit in the same recording.

Three things make a cloned turn sound like it was recorded in the same call as the real one (chosen by listening and
by seam metrics on SLURP far-field and MAGICDATA phone recordings, 2026-12-10/11; see docs/notes/REAL_USER_AUDIO.md):

- the **voice**: the clone's reference is the real turn itself (``Voice.reference`` already does that; do not denoise
  it, the clone copies the channel and that is what makes it sound like the same microphone);
- the **colour and level**: ``match`` gives a synthesized turn the real turn's long-term speech spectrum (a smooth
  EQ within ±12 dB) and its speech level, with a short fade at both ends so no edge clicks;
- the **noise floor**: ``continue_bed`` keeps the real turn's own background going under everything that follows,
  looping only speech-free, burst-free grains of its pauses (a breath or a click in the loop sounds like an echo of the
  speaker), at the typical (median) level of those pauses. The bed goes under the whole episode except the real
  turns themselves, which carry it already (``core._mix`` fades it out under them).

``analyze`` reads all of this off the recording with a plain energy VAD (20 ms frames within 30 dB of the loudest are
speech; what is left after 100 ms before / 250 ms after each speech run is pause). Phone recordings with a noise
gate (floor below -60 dBFS) are flagged ``gated``: every clone model copies such a gate into its output, which
clips the ends of words; ``prepare_reference`` fills the gated silence with a faint bed before cloning (off by
default: it helped the one model that over-cloned the gate and cost similarity elsewhere).

Needs numpy (the ``acoustics`` extra has it); everything else in the package stays pure Python.
"""

from __future__ import annotations

import math
import random
from array import array
from dataclasses import dataclass
from pathlib import Path

from .audio import FRAME_MS, Audio, active_level, frame_levels, gain

N_FFT = 512
LO_HZ, HI_HZ = 100.0, 7000.0  # the band the colour match works on
GRAIN_MS, GRAIN_FADE_MS = 500, 50
GRAIN_LO_DB, GRAIN_HI_DB = -8.0, 6.0  # a grain is kept when its level is within this of the pauses' median
GATED_DBFS = -60.0


def _np():
    try:
        import numpy as np
    except ImportError as e:  # pragma: no cover - depends on the extra
        raise ImportError("interaction_gym.realuser needs numpy (pip install 'interaction-gym[acoustics]')") from e
    return np


def _to_f(audio: Audio):
    np = _np()
    return np.frombuffer(audio.samples.tobytes(), dtype=np.int16).astype(np.float64) / 32768.0


def _from_f(x, sr: int) -> Audio:
    np = _np()
    return Audio(array("h", np.clip(np.round(x * 32768.0), -32768, 32767).astype(np.int16).tobytes()), sr)


def _dbfs(x) -> float:
    np = _np()
    return float(10 * math.log10(float(np.mean(np.square(x))) + 1e-12))


def _ltas(x, sr: int) -> tuple:
    """The long-term spectrum of ``x`` in dB per rfft bin (``N_FFT``, hop ``N_FFT // 4``, Hann), mean-removed over
    the working band: a colour, not a level."""
    np = _np()
    if len(x) < N_FFT:
        x = np.pad(x, (0, N_FFT - len(x)))
    hop = N_FFT // 4
    win = np.hanning(N_FFT)
    frames = [x[i:i + N_FFT] * win for i in range(0, len(x) - N_FFT + 1, hop)] or [x[:N_FFT] * win]
    spec = np.mean(np.abs(np.fft.rfft(np.array(frames), axis=1)) ** 2, axis=0) + 1e-12
    db = 10 * np.log10(spec)
    f = np.fft.rfftfreq(N_FFT, 1 / sr)
    band = (f >= LO_HZ) & (f <= HI_HZ)
    db -= db[band].mean() if band.any() else db.mean()
    return tuple(float(v) for v in db)


def _speech_frames(audio: Audio, max_below_db: float = 35.0) -> list[bool]:
    """Energy VAD per ``FRAME_MS`` frame: above the midpoint between the quiet (5th percentile) and loud (95th) frame
    levels — the threshold adapts to the recording's own floor, so a loud floor is not taken for speech — and never
    more than ``max_below_db`` under the loud frames; widened by one frame on each side."""
    lv = frame_levels(audio)
    if not lv:
        return []
    srt = sorted(lv)
    p5, p95 = srt[int(0.05 * (len(srt) - 1))], srt[int(0.95 * (len(srt) - 1))]
    thr = max((p5 + p95) / 2, p95 - max_below_db, -60.0)
    on = [v >= thr for v in lv]
    return [on[i] or (i > 0 and on[i - 1]) or (i + 1 < len(on) and on[i + 1]) for i in range(len(on))]


@dataclass(frozen=True)
class RealVoice:
    """What ``analyze`` reads off a real recording: the speech level, the floor, the pause material to continue, its
    colour. ``bed_kind``: ``gaps`` (the pauses between words, >= 300 ms in all) or ``quietest`` (no usable pauses: the
    quietest 30 % of 50 ms frames, with whatever speech decay they hold) or ``silence`` (no usable pauses but frames of
    digital silence: a tightly cut headset or gated recording — its floor is nothing, and so is the continued bed;
    the quietest-frames fallback would have laid 100 ms of word decay at -45 dBFS under the whole call)."""

    sr: int
    speech_dbfs: float
    floor_dbfs: float
    bed: Audio
    bed_kind: str
    gated: bool
    ltas: tuple

    def describe(self) -> dict:
        return {"speech_dbfs": round(self.speech_dbfs, 1), "floor_dbfs": round(self.floor_dbfs, 1),
                "snr_db": round(self.speech_dbfs - self.floor_dbfs, 1), "bed_ms": self.bed.dur_ms, "bed": self.bed_kind,
                "gated": self.gated}


def analyze(audio: Audio, trim_before_ms: int = 100, trim_after_ms: int = 250, min_gap_ms: int = 150) -> RealVoice:
    """The recording's profile (``RealVoice``)."""
    np = _np()
    x = _to_f(audio)
    sr = audio.sr
    n = max(1, round(sr * FRAME_MS / 1000))
    on = _speech_frames(audio)
    # pauses: runs of non-speech frames, trimmed away from the speech on both sides (word decays and breaths are not bed)
    before, after = max(1, round(trim_before_ms / FRAME_MS)), max(1, round(trim_after_ms / FRAME_MS))
    pause = [not v for v in on]
    for i, v in enumerate(on):
        if v:
            for j in range(max(0, i - before), min(len(on), i + after + 1)):
                pause[j] = False
    runs, start = [], None
    for i, p in enumerate(pause + [False]):
        if p and start is None:
            start = i
        elif not p and start is not None:
            if (i - start) * FRAME_MS >= min_gap_ms:
                runs.append((start * n, min(len(x), i * n)))
            start = None
    speech = np.concatenate([x[i * n:(i + 1) * n] for i, v in enumerate(on) if v]) if any(on) else x
    fr = max(1, sr // 20)
    frames = [x[i:i + fr] for i in range(0, len(x) - fr, fr)] or [x]
    lv = np.array([_dbfs(f) for f in frames])
    dead = [i for i, v in enumerate(lv) if v < GATED_DBFS - 15]
    if runs and sum(b - a for a, b in runs) >= 0.3 * sr:
        bed, kind = np.concatenate([x[a:b] for a, b in runs]), "gaps"
    elif len(dead) >= 2:  # a tightly cut close-talk or gated recording: whatever is not speech is (digital) silence
        bed, kind = np.concatenate([frames[i] for i in dead]), "silence"
    else:  # no pauses: the quietest 30 % of 50 ms frames stand in (they carry some speech decay; the grain filter copes)
        keep = sorted(np.argsort(lv)[: max(3, len(lv) * 3 // 10)])
        bed, kind = np.concatenate([frames[i] for i in keep]), "quietest"
    floor = _median_level(bed, sr)
    lvl = active_level(audio)
    return RealVoice(sr, lvl if lvl is not None else _dbfs(speech), floor, _from_f(bed, sr), kind, floor < GATED_DBFS, _ltas(speech, sr))


def _median_level(x, sr: int, frame_ms: int = 50) -> float:
    np = _np()
    fr = max(1, round(sr * frame_ms / 1000))
    lv = [_dbfs(x[i:i + fr]) for i in range(0, len(x) - fr, fr)]
    return float(np.median(lv)) if lv else _dbfs(x)


def _shaped_noise(ltas_db, n: int, sr: int, rng) -> "object":
    """White noise shaped to a spectrum (stationary texture)."""
    np = _np()
    hop = N_FFT // 4
    frames = n // hop + 4
    mag = np.sqrt(10 ** (np.array(ltas_db) / 10))[:, None] * rng.rayleigh(1 / math.sqrt(2), (len(ltas_db), frames))
    spec = mag * np.exp(2j * np.pi * rng.random((len(ltas_db), frames)))
    win = np.hanning(N_FFT)
    out = np.zeros(frames * hop + N_FFT)
    for k in range(frames):
        out[k * hop:k * hop + N_FFT] += np.fft.irfft(spec[:, k], n=N_FFT) * win
    return out[N_FFT:N_FFT + n]


def continue_bed(rv: RealVoice, ms: int, seed: int = 0) -> Audio:
    """``ms`` of the real turn's background: grains of its pauses, crossfaded, only those whose level is within
    ``GRAIN_LO_DB`` / ``GRAIN_HI_DB`` of the pauses' median (no breath, click or word decay ever repeats), brought to
    the floor level. Pauses shorter than a grain give a stationary noise with their colour instead."""
    np = _np()
    sr = rv.sr
    n = round(ms * sr / 1000)
    sample = _to_f(rv.bed)
    g, f = round(GRAIN_MS * sr / 1000), round(GRAIN_FADE_MS * sr / 1000)
    rng = np.random.default_rng(seed)
    fr = max(1, sr // 20)
    if len(sample) < g + 1 or len(sample) < 2 * fr:
        out = _shaped_noise(_ltas(sample, sr), n, sr, rng) if len(sample) >= fr else np.zeros(n)
    else:
        lv = np.array([_dbfs(sample[i:i + fr]) for i in range(0, len(sample) - fr, fr)])
        med = float(np.median(lv))
        starts = [st for st in range(0, len(sample) - g, fr) if med + GRAIN_LO_DB <= _dbfs(sample[st:st + g]) <= med + GRAIN_HI_DB]
        if len(starts) < 2:
            out = _shaped_noise(_ltas(sample, sr), n, sr, rng)
        else:
            win = np.ones(g)
            win[:f] = np.linspace(0, 1, f)
            win[-f:] = np.linspace(1, 0, f)
            out = np.zeros(n + g)
            pos = 0
            while pos < n:
                st = starts[int(rng.integers(0, len(starts)))]
                out[pos:pos + g] += sample[st:st + g] * win
                pos += g - f
            out = out[:n]
    if len(out) and np.any(out):
        out = out * 10 ** ((rv.floor_dbfs - _dbfs(out)) / 20)
    return _from_f(out, sr)


def match(audio: Audio, rv: RealVoice, max_db: float = 12.0, smooth: int = 9, fade_in_ms: int = 15,
          fade_out_ms: int = 40, peak_dbfs: float = -1.0) -> Audio:
    """A synthesized turn as if said into the real turn's microphone: its speech spectrum pulled toward the real
    turn's (a smoothed EQ, at most ``max_db`` either way), its active-speech level set to the real turn's, and short
    fades at both ends. The audio is resampled to the recording's rate first."""
    np = _np()
    if not len(audio):
        return audio
    if audio.sr != rv.sr:
        audio = audio.resample(rv.sr)
    sr = rv.sr
    x = _to_f(audio)
    on = _speech_frames(audio)
    n = max(1, round(sr * FRAME_MS / 1000))
    speech = np.concatenate([x[i * n:(i + 1) * n] for i, v in enumerate(on) if v]) if any(on) else x
    g_db = np.array(rv.ltas) - np.array(_ltas(speech, sr))
    k = np.ones(smooth) / smooth
    g_db = np.clip(np.convolve(g_db, k, mode="same"), -max_db, max_db)
    f_bins = np.fft.rfftfreq(N_FFT, 1 / sr)
    spec = np.fft.rfft(x, n=len(x) + N_FFT)
    f_out = np.fft.rfftfreq(len(x) + N_FFT, 1 / sr)
    spec *= 10 ** (np.interp(f_out, f_bins, g_db) / 20)
    y = np.fft.irfft(spec)[: len(x)]
    fi, fo = round(fade_in_ms * sr / 1000), round(fade_out_ms * sr / 1000)
    if len(y) > fi + fo:
        y[:fi] *= np.linspace(0, 1, fi)
        y[-fo:] *= np.linspace(1, 0, fo)
    out = _from_f(y * min(1.0, 0.98 / (np.abs(y).max() + 1e-9)), sr)
    lvl = active_level(out)
    return out if lvl is None else gain(out, rv.speech_dbfs - lvl, peak_dbfs)


def prepare_reference(audio: Audio, rv: RealVoice, fill_dbfs: float = -50.0, seed: int = 0) -> Audio:
    """The clone reference for a gated recording: its gated silence filled with a faint stationary bed (the pauses'
    colour at ``fill_dbfs``), so the clone has no gate to imitate. Unchanged when the recording is not gated."""
    if not rv.gated:
        return audio
    np = _np()
    x = _to_f(audio)
    bed = _shaped_noise(_ltas(_to_f(rv.bed), rv.sr), len(x), rv.sr, np.random.default_rng(seed))
    bed = bed * 10 ** ((fill_dbfs - _dbfs(bed)) / 20)
    return _from_f(x + bed, rv.sr)


def pace(audio: Audio, text: str, below_db: float = 22.0, min_pause_ms: int = 250) -> dict:
    """How an utterance is paced: ``units_per_s`` (CJK characters or words per second over the spoken span, leading
    and trailing silence excluded), ``pauses_ms`` (every pause of at least ``min_pause_ms`` *inside* the span: frames
    more than ``below_db`` under the loud-speech level, see ``_speech_on``) and ``span_ms``. A clone that puts a gap after every word
    reads as a low rate with many long pauses while its syllables, taken alone, are at the speaker's speed."""
    from .user import n_words

    units = n_words(text or "")
    on = _speech_on(audio, below_db)
    idx = [i for i, v in enumerate(on) if v]
    if units == 0:
        idx = []
    if not idx:
        return {"units_per_s": 0.0, "pauses_ms": [], "span_ms": 0}
    a, b = idx[0], idx[-1] + 1
    pauses, start = [], None  # runs of non-speech frames strictly inside the span
    for i in range(a, b):
        if not on[i]:
            if start is None:
                start = i
        elif start is not None:
            if (i - start) * FRAME_MS >= min_pause_ms:
                pauses.append((i - start) * FRAME_MS)
            start = None
    span_ms = (b - a) * FRAME_MS
    return {"units_per_s": units / (span_ms / 1000), "pauses_ms": pauses, "span_ms": span_ms}


def _speech_on(audio: Audio, below_db: float = 22.0, min_run_ms: int = 60) -> list[bool]:
    """Frames within ``below_db`` of the loud-speech level (the frames within 20 dB of the loudest: a room imitated
    at -38 dBFS must not pull the level down) and 6 dB over the floor: the words, not the room. A run shorter than
    ``min_run_ms`` is a click or a pop, not a word (the one 20 ms frame at the start of an 8 kHz phone recording made
    its 1.5 s of lead silence an in-sentence pause and halved the speaker's rate)."""
    lv = frame_levels(audio)
    speech = active_level(audio, floor_db=-20.0)
    if not lv or speech is None:
        return [False] * len(lv)
    floor = sorted(lv)[int(0.05 * (len(lv) - 1))]
    thr = max(speech - below_db, floor + 6.0)
    on = [v >= thr for v in lv]
    need = max(1, round(min_run_ms / FRAME_MS))
    i = 0
    while i < len(on):
        if on[i]:
            j = i
            while j < len(on) and on[j]:
                j += 1
            if j - i < need:
                on[i:j] = [False] * (j - i)
            i = j
        else:
            i += 1
    return on


def trim_to_speech(audio: Audio, lead_ms: int = 150, tail_ms: int = 250, below_db: float = 22.0) -> Audio:
    """``audio`` cut to its words plus ``lead_ms`` before and ``tail_ms`` after. A cloning TTS given a noisy reference
    sometimes puts seconds of *room* before the first word (−38 dBFS: not silence to a peak-relative trim), and the
    user would seem to start talking long before saying anything."""
    on = _speech_on(audio, below_db)
    idx = [i for i, v in enumerate(on) if v]
    if not idx:
        return audio
    n = max(1, round(audio.sr * FRAME_MS / 1000))
    a = max(0, idx[0] * n - round(audio.sr * lead_ms / 1000))
    b = min(len(audio.samples), (idx[-1] + 1) * n + round(audio.sr * tail_ms / 1000))
    return audio[a:b]


def paced_like(audio: Audio, text: str, ref_audio: Audio, ref_text: str, min_ratio: float = 0.65,
               pause_slack_ms: int = 250, min_pause_ms: int = 600, min_units: int = 4) -> bool:
    """Whether a clone keeps the reference speaker's pace: at least ``min_ratio`` of the reference's units per second
    (judged only on turns of ``min_units`` or more: one word's rate says nothing), and no in-sentence pause longer than
    the reference's longest plus ``pause_slack_ms`` (never below ``min_pause_ms``: a pause at a comma is not a fault).
    Fun-CosyVoice3 on a short, quiet, gated reference was heard to space the words out (17 characters in 8.6 s, nine
    pauses, one of 1.1 s, where the speaker says 4.6 characters a second)."""
    from .user import n_words

    me, ref = pace(audio, text), pace(ref_audio, ref_text)
    if ref["units_per_s"] <= 0 or me["units_per_s"] <= 0:
        return True
    if n_words(text or "") >= min_units and me["units_per_s"] < min_ratio * ref["units_per_s"]:
        return False
    allow = max(min_pause_ms, max(ref["pauses_ms"], default=0) + pause_slack_ms)
    return max(me["pauses_ms"], default=0) <= allow


def squeeze_pauses(audio: Audio, max_ms: int, text: str = "", below_db: float = 22.0, xfade_ms: int = 10) -> Audio:
    """``audio`` with every in-sentence pause longer than ``max_ms`` shortened to ``max_ms``: the middle of the pause is
    cut out with a short crossfade, the words on either side are untouched. The last resort after re-synthesis when a
    clone still spaces its words out; the pauses it leaves are the reference speaker's own length."""
    on = _speech_on(audio, below_db)
    idx = [i for i, v in enumerate(on) if v]
    if not idx:
        return audio
    x = audio.samples  # int16; the crossfade below is plain Python (a few hundred samples per cut), no numpy needed
    n = max(1, round(audio.sr * FRAME_MS / 1000))
    cuts, start = [], None
    for i in range(idx[0], idx[-1] + 1):
        if not on[i]:
            if start is None:
                start = i
        elif start is not None:
            if (i - start) * FRAME_MS > max_ms:
                keep = round(max_ms / FRAME_MS)
                mid0 = start + keep // 2  # cut [mid0, mid1): what is beyond max_ms frames, from the pause's middle
                mid1 = i - (keep - keep // 2)
                cuts.append((mid0 * n, mid1 * n))
            start = None
    if not cuts:
        return audio
    xf = max(1, round(audio.sr * xfade_ms / 1000))
    out, pos = array("h"), 0
    for c0, c1 in cuts:
        c0, c1 = max(pos + xf, c0), min(len(x) - xf, c1)
        if c1 <= c0:
            continue
        out.extend(x[pos:c0 - xf])
        a, b = x[c0 - xf:c0], x[c1:c1 + xf]
        out.extend(array("h", (max(-32768, min(32767, round(a[k] * (1 - k / xf) + b[k] * (k / xf)))) for k in range(xf))))
        pos = c1 + xf
    out.extend(x[pos:])
    return Audio(out, audio.sr)


def recorded_first_turn(task, source=None) -> tuple[Audio, str] | None:
    """The recorded first turn ``{"audio": wav path | Audio, "text"}``, if the first turn is a recording: the
    ``source``'s own (``LLMSource.first``, ``ScriptSource.turns[0]``) first, else ``task.scenario["first_turn"]`` or
    the first of ``scenario["turns"]``. None otherwise."""
    sc = task.scenario
    first = getattr(source, "first", None)
    if first is None and getattr(source, "turns", None):
        first = source.turns[0]
    if first is None:
        first = sc.get("first_turn")
    if first is None and sc.get("turns"):
        first = sc["turns"][0]
    if first is not None and not isinstance(first, (dict, str)) and hasattr(first, "audio"):  # a UserTurn
        return (first.audio, first.text or "") if first.audio is not None else None
    if not isinstance(first, dict):
        return None
    if first.get("pieces"):
        first = first["pieces"][0]
    a = first.get("audio")
    if a is None:
        return None
    audio = Audio.read_wav(a) if isinstance(a, (str, Path)) else a
    return audio, first.get("text", "")


# ---------------------------------------------------------------- a recording in the turn-taking


def next_pause(audio: Audio, from_ms: int, max_ahead_ms: int = 600, min_pause_ms: int = 60, below_db: float = 20.0) -> int:
    """Where to cut a recording that is talked over: the start of the first pause (``min_pause_ms`` of frames more than
    ``below_db`` under the active-speech level, and at least 6 dB above the recording's floor so a loud floor does not
    hide the pauses) at or after ``from_ms``, within ``max_ahead_ms`` (about a word); else ``from_ms`` itself. A person
    stops at a word boundary, not mid-vowel."""
    lv = frame_levels(audio)
    speech = active_level(audio)
    if not lv or speech is None:
        return from_ms
    floor = sorted(lv)[int(0.05 * (len(lv) - 1))]
    thr = max(speech - below_db, floor + 6.0)
    i0, i1 = from_ms // FRAME_MS, min(len(lv), (from_ms + max_ahead_ms) // FRAME_MS + 1)
    need = max(1, round(min_pause_ms / FRAME_MS))
    run = 0
    for i in range(i0, i1):
        run = run + 1 if lv[i] < thr else 0
        if run >= need:
            return (i - need + 1) * FRAME_MS
    return from_ms


class RealTurns:
    """A content source that places recordings of the user at chosen turn indexes and leaves the rest to ``inner``
    (an ``LLMSource`` or ``ScriptSource``). Each recording is a turn of its own that opens a new topic: it does not
    depend on what was said before, so any index will do; it is never used as a barge-in (a barge-in is a reaction).
    ``clips``: ``[{"audio": wav path | Audio, "text"}]`` in order; ``at``: the user-turn indexes they take (default
    0, 2, 4, ...). Turn ``i`` of ``inner`` is asked for the i-th non-recorded turn, so a script keeps its order.

    The recording's words reach the LLM like any other user turn (``conversation`` reads the segment's text), and
    ``topic_note`` is appended to the LLM's system prompt once so it knows the user may jump topics."""

    def __init__(self, inner, clips: list, at: tuple | None = None):
        self.inner = inner
        self.clips = [c if isinstance(c, dict) else {"audio": c[0], "text": c[1]} for c in clips]
        self.at = tuple(at) if at is not None else tuple(range(0, 2 * len(self.clips), 2))
        self._loaded: dict[int, Audio] = {}

    @property
    def first(self):
        """The recorded first turn, when a recording takes index 0 (``recorded_first_turn`` looks here)."""
        return self._turn(0) if 0 in self.at and self.clips else None

    def _audio(self, k: int) -> Audio:
        if k not in self._loaded:
            a = self.clips[k]["audio"]
            self._loaded[k] = Audio.read_wav(a) if isinstance(a, (str, Path)) else a
        return self._loaded[k]

    def _turn(self, i: int):
        k = self.at.index(i)
        if k >= len(self.clips):
            return None
        from .user import UserTurn

        return UserTurn(self.clips[k].get("text", ""), audio=self._audio(k), final=bool(self.clips[k].get("final")))

    async def next(self, i: int, task, convo, barge_in: bool = False):
        if i in self.at and not barge_in:
            turn = self._turn(i)
            if turn is not None:
                return turn
        j = i - sum(1 for a in self.at if a < i and self.at.index(a) < len(self.clips))
        from .user import _takes

        kw = {"barge_in": barge_in} if _takes(self.inner.next, "barge_in") else {}
        return await self.inner.next(j, task, convo, **kw)

    def profile(self) -> dict:
        inner = self.inner.profile() if hasattr(self.inner, "profile") else {}
        return {**inner, "real_turns": {"n": len(self.clips), "at": list(self.at[: len(self.clips)])}}
