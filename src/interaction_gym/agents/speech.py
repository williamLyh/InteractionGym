"""One steady preset voice for an agent's TTS, by the user simulator's recipe (``user.Voice``) minus the cloning.

A cascaded agent that sends each reply to a preset TTS voice as an independent request gets a slightly different
speaker every time: the sampling draws a new rendering per reply, so pitch, pace and level drift from reply to reply
(demo takes of 2026-12-12: per-reply median F0 128–171 Hz within one call of the "aiden" voice, rate 2.4–4.7 units/s,
level spread 2–5 dB). ``SteadySpeech`` keeps the *same preset voice* and makes it steady, behind the ``Speech``
protocol the agents already take:

- one sampling ``seed`` for the whole call (the TTS servers that take one render the voice the same way each time);
- every reply trimmed of its leading / trailing silence and brought to ``level_dbfs`` (``audio.normalize_level``);
- a pace screen (``pace_check``): the call's first reply with ``ref_min_words`` or more sets the pace; a later reply
  slower than 0.65 × it or pausing longer than it does is synthesized once more (``seed + 1``) and, failing that, has
  its long pauses squeezed to the first reply's own (``realuser.paced_like`` / ``squeeze_pauses``, as ``user.Voice``).

No cloning, no change of voice: the same preset speaker throughout, only rendered consistently. ``reset()`` starts a
new call (a new agent instance does the same); ``log`` counts what happened; ``describe()`` goes into ``meta``.
Request-level sampling settings a server takes (temperature, top_k …) are passed through the TTS client itself
(``clients.OpenAISpeech(extra={...})``)."""

from __future__ import annotations

from ..audio import Audio, normalize_level, trim_silence


class SteadySpeech:
    def __init__(self, tts, *, seed: int | None = 0, level_dbfs: float | None = -23.0, margin_ms: int = 120,
                 ref_min_words: int = 3, pace_check: bool = True, instructions: str | None = None):
        self.tts = tts
        self.seed, self.level_dbfs, self.margin_ms = seed, level_dbfs, margin_ms
        self.ref_min_words, self.pace_check, self.instructions = ref_min_words, pace_check, instructions
        self.model = getattr(tts, "model", type(tts).__name__)
        self.sr = getattr(tts, "sr", 24_000)
        self.ref: tuple[Audio, str] | None = None  # the call's first reply with words enough: the pace to keep
        self.log = {"synth": 0, "resynth": 0, "squeezed": 0}

    def reset(self) -> None:
        """A new call: the next reply with words sets the pace again."""
        self.ref = None

    def describe(self) -> dict:
        return {"steady": True, "tts": self.model, "seed": self.seed, "level_dbfs": self.level_dbfs, "pace_check": self.pace_check, **self.log}

    def _level(self, audio: Audio) -> Audio:
        audio = trim_silence(audio, margin_ms=self.margin_ms)
        return normalize_level(audio, self.level_dbfs) if self.level_dbfs is not None else audio

    async def _once(self, text: str, voice: str, instructions: str | None, ref_audio, ref_text, language: str | None, seed: int | None) -> Audio:
        audio = await self.tts.synth(text, voice, instructions or self.instructions, ref_audio=ref_audio, ref_text=ref_text, language=language, seed=seed)
        self.log["synth"] += 1
        return self._level(audio)

    async def synth(self, text: str, voice: str = "default", instructions: str | None = None, ref_audio: Audio | None = None,
                    ref_text: str | None = None, language: str | None = None, seed: int | None = None) -> Audio:
        from ..realuser import pace, paced_like, squeeze_pauses
        from ..user import n_words

        s = self.seed if seed is None else seed
        audio = await self._once(text, voice, instructions, ref_audio, ref_text, language, s)
        if self.ref is None:
            if n_words(text or "") >= self.ref_min_words:
                self.ref = (audio, text)
            return audio
        if not self.pace_check:
            return audio
        ra, rt = self.ref
        if paced_like(audio, text, ra, rt):
            return audio
        self.log["resynth"] += 1
        again = await self._once(text, voice, instructions, ref_audio, ref_text, language, None if s is None else s + 1)
        if paced_like(again, text, ra, rt):
            return again
        if pace(again, text)["units_per_s"] > pace(audio, text)["units_per_s"]:
            audio = again
        self.log["squeezed"] += 1
        own = max(300, max(pace(ra, rt)["pauses_ms"], default=0))
        return squeeze_pauses(audio, own, text)
