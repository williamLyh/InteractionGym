# InteractionGym — notes for Claude

## Real user audio (branch `real-user-audio`, 2026-12-11)

- A recorded user turn in a simulated episode goes through `interaction_gym.realuser`: the recording is the clone
  reference (never denoise it), cloned turns are matched to its colour and level (`Voice(match_real=True)`), its own
  noise floor is continued under the episode (`UserSim(real_bed=True)`), a recording talked over is cut at the next
  pause (`realuser.next_pause`), later new-topic recordings are placed by `realuser.RealTurns`, and the clone
  reference and the continued floor follow the latest recording (`Voice(latest_real=True)`, `SwitchingBackground`).
  Every clone is screened against its reference's pace (`Voice(pace_check=True)`: re-synthesize once, then squeeze
  long pauses) because Fun-CosyVoice3 spaces words out on short, quiet references.
  Findings and open points: `docs/notes/REAL_USER_AUDIO.md` (incl. the duplex-behaviour cases: a cloned one-word
  backchannel is said as a full word — prefer the speaker's recorded sounds; a `CannedAgent` yields only to turns of
  `min_words`, counted CJK-aware). A demo's assistant must speak inside the episode
  (`CannedAgent(audio=...)`), never be dubbed afterwards; choose its preset voices by the speaking-rate screen in
  REALISM_METRICS.md and keep one male and one female as the defaults (cosyvoice-v3-flash `longanyang` /
  `longxiaochun_v3` passed; the qwen3-tts-flash presets were heard and measured as unsteady). A cascaded agent's TTS goes
  through `agents.speech.SteadySpeech` (one preset voice, one seed per call, levelled, paced like its first reply): the
  assistant must not change voice or pace between replies, and must not clone a real voice.
- **Evaluate with the metrics in `docs/notes/REALISM_METRICS.md`** (voice, noise seams, envelope screens,
  detectability), and treat every one of them as a screen, not a ranking: human ratings decide, only gaps of ≥ 2
  points (1–5) count, and a classifier probe decides what a trained agent could exploit. Never loop unfiltered gap
  audio; never read a noise floor from a fixed window; re-encode served media when the source changes (a stale mp3
  cost a day of listening in December 2026).
- **No processing step is assumed to work on every recording; the trusted metrics decide when to adapt it.**
  Phone µ-law, far-field, headset digital silence and a child's voice each broke a step that was fine on the
  previous recordings (the "quietest frames" floor laid word decay 54 dB above the real floor on a tightly cut
  headset clip, 2026-12-11). So: every new kind of recording goes through the full metric set *and* a listen before
  its result is trusted; a metric outside its natural-variation band is a signal to add a branch or a check to the
  pipeline (as `analyze` gained `bed = "silence"`), not to tune the threshold until it passes; and the metric set
  itself is what we invest in, because it is what lets a method be adapted safely later. Keep the bands in
  REALISM_METRICS.md current when a new recording kind widens them.
- Clone TTS for the pilot: `examples/servers/cosyvoice3_speech.py` (Fun-CosyVoice3, OpenAI-style `/v1/audio/speech`
  with `ref_audio` / `ref_text`), run on a GPU node and pointed at via `IG_CLONE_URL`. Qwen3-TTS Base (the vLLM-Omni
  default) rated lowest of the open models by ear; Fun-CosyVoice3 and VoxCPM2 rated at the real-same-speaker level.

## CUA benchmarks as duplex calls (`interaction_gym.cua`, 2026-12-17)

- A CUA environment plugs in through one adapter (`cua.adapter.CUAEnv`); the caller, its eyes, the spoken variants
  (misspoke / withheld / staged) and the scoring are shared. The one requirement: `check(handle, spec)` judges the
  current state against any config of a task — the caller's eyes are the benchmark's own checker on variants, never
  an LLM. Adapters with clashing stacks run behind `cua.remote` (HTTP). Status, adapters, gotchas:
  `docs/notes/CUA_DUPLEX.md`; candidate benchmarks: `docs/notes/CUA_SURVEY.md`.
