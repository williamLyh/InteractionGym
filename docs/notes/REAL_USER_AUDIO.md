# Real user audio in simulated episodes

Status: pilot on branch `real-user-audio` (2026-12-11). What was measured, what was decided, what is still open.

## The idea

InteractionGym's users are simulated end to end. Real recordings of people talking to assistants exist in quantity,
turn by turn. A recorded turn can seed an online episode — the first turn, or any later turn that opens a new topic —
with the user simulator taking over from there in the same voice and the same room. Two things have to hold for the
agent not to hear a cut: the cloned turns must sound like the same speaker through the same microphone, and the noise
floor must not step at the splice.

## What was tried (2026-12-10/11)

Data: 6 SLURP speakers (English, far-field array in a home, floors −30 to −47 dBFS, SNR 10–30 dB) and 6 MAGICDATA
speakers (Mandarin, phone, noise-gated: floors −64 to −92 dBFS). Per speaker one real turn, two or three cloned turns
with a scripted follow-up, assistant lines by a preset TTS voice, and as an anchor two *other real clips of the same
speaker* spliced in the same way. Clone models: CosyVoice v3 and Qwen-Audio-TTS 3.1 (Aliyun DashScope, closed),
Fun-CosyVoice3-0.5B, VoxCPM2 and Qwen3-TTS-12Hz-1.7B-Base (open, run on Isambard). Listening by one rater on a blind
page; metrics below. Code: the session scratchpad `realuser/` (compose.py, fit.py, smooth.py, gate.py, detect.py).

### Voice

- The real turn alone is a sufficient reference: a 12–17 s concatenation of more turns did not help. Pad a turn
  shorter than ~5 s with the speaker's next real turn (DashScope's minimum; open models take 3 s).
- Do **not** denoise the reference: every model then matched worse. The clone copies the channel, and that is what
  makes it sound like the same microphone.
- ECAPA cosine (speechbrain) against *another* real clip of the speaker: real-vs-real 0.36 (en) / 0.54 (zh);
  CosyVoice v3 API 0.39 / 0.53; VoxCPM2 0.39 / 0.53; Fun-CosyVoice3 0.39 / 0.53; Qwen-Audio-TTS 0.35 / 0.48;
  Qwen3-TTS Base 0.33 / 0.50. Against the first turn itself the numbers are inflated (0.5–0.8): it is the reference.
- Human ratings (1–5, only gaps ≥ 2 points trusted): CosyVoice v3 API and Fun-CosyVoice3 4–5 on every rated speaker;
  VoxCPM2 4–5 on English, 1 on one gated Mandarin speaker; the two Qwen models 2–4. ECAPA did not predict any of
  this (Spearman ≈ 0 over 14 speaker × model points): it is a floor, not a ranking.
- The VoxCPM2 failure: "every word's ending cut off, staccato". The phone recording has a noise gate; all models
  copy it (near-silent frames inside the utterance 14–51 % vs 11–26 % in the real clips, 0 on English), VoxCPM2 most
  on that speaker. Filling the reference's gated silence with a −50 dBFS bed before cloning removed it there
  (silent fraction 0.20 / 0.42 → 0 / 0, ECAPA unchanged) but hurt other speakers; an explicit gate put back on the
  clones (fitted to the real turn) rated slightly worse than doing nothing. Decision: no gate handling by default;
  `realuser.prepare_reference` is available for models that over-clone gates.

### Noise floor

- A dry clone after a real turn: the floor drops 45–100 dB at the splice. Audible every time.
- Continue the real turn's own pauses: strict VAD, 100 ms trimmed before and 250 ms after every word, granular loop
  (500 ms grains, 50 ms crossfades) of only those grains whose level is within −8 / +6 dB of the pauses' median
  (`realuser.continue_bed`). Three bugs on the way, each audible: (1) the DeepFilterNet residual used as a fallback
  bed was 65 % speech and looped the user's own words ("echo of the query"); (2) the floor read from a fixed first
  600 ms was speech on short turns and set the bed 10–17 dB too loud; (3) a breath inside a pause, looped, sounded
  like reverb added to one model and not another. Never loop unfiltered gap audio; never read a floor from a fixed
  window; the level of a bursty sample is its median frame level, not its RMS.
- After the fixes, on the English speakers: continuation vs first-turn bed level 0 ± 0.5 dB, colour (LTAS, 100–7000
  Hz) < 1 dB, boundary step < 1 dB, no speech frames, all equal to the real-anchor splice. The same-speaker
  other-take baseline is 1–11 dB level and 2–10 dB colour, so the continuation is inside natural variation.
- A global bed from the sound bank (DEMAND) at the measured floor: level ±2 dB, colour 3–8 dB. A fallback only.
- Every inserted turn (assistant or user) gets 15 / 40 ms fades and the bed hands over with 120 ms equal-power
  crossfades; a hard edge at any splice was audible even between two real clips.
- Blind-estimated RT60 (1–2 s on 3 s clips) is not credible: tails are clamped to 0.15–0.5 s and dropped for
  close-mic / gated recordings. In the gym the room is `acoustics`' business: a real recording bypasses it
  (`core._room_mix` adds it as it is).

### Detectability

Could a trained agent tell real turns from clones? Matched text, same speaker (6 speakers × 3 sentences, Fun-
CosyVoice3, leave-one-speaker-out): a weak probe (log-mel mean / std + logistic regression) is at chance (0.36–0.56),
so the bed and the rendering leave no simple fingerprint; a WavLM-embedding probe is at 0.78–0.81 and a common channel
(7 kHz low-pass, Opus 16 kbps, shared bed) does not lower it: the residual fingerprint is in the speech itself.
Indistinguishability to a WavLM-class encoder is not a reachable target. What is: make the label *unexploitable*
(real and synthetic turns in randomised roles and positions; a recorded clip can open any new topic, not only the
first turn) and check after training that the agent's behaviour (barge-in rate, latency, refusals) does not differ
between real and synthetic turns.

## What the pilot implements

- `Segment.source` / trajectory `turns[].source`: `"real"` (a recording) or `"synth"`.
- `Voice(match_real=True)`: the recorded first turn (or voice-pack reference) is the clone reference from the start;
  every cloned turn goes through `realuser.match` (colour within ±12 dB, level, edge fades).
- `UserSim(real_bed=True)` / role config `user.real_bed`: `realuser.continue_bed` under the episode, faded out under
  real turns (`Background.spec.under_real = "mute"`); reported as `meta.env.background[].type = "real_turn"` and
  `meta.user.real_turn` (floor, speech level, SNR, gated).
- In a room, segments with `source == "real"` are added to the microphone as they are.

## Open

- Interruptions: a recording cannot react to a barge-in. Policy to implement: cut it at the next word boundary (ASR
  word timestamps) and let the simulator continue in the cloned voice with the prefix text in its context; keep a
  share of users who talk through. The rest of the recording is discarded; its text is known to the LLM.
- Later real turns: any new-topic user turn can be another recording of the same speaker (SLURP / MAGICDATA have
  dozens per speaker); needs a source that places them and tells the LLM the topic changed.
- Leveling: recorded turns are not levelled; cloned turns are matched to them, so an episode's level follows the
  recording, not `SPEECH_DBFS`. Fine for the pilot; the SNR regime is off for such tasks anyway (the recording's own
  floor is the background).
- Human ratings so far: one rater, 12 speakers, two languages. Model choice for IG's default clone should rest on a
  small A/B with more raters; Fun-CosyVoice3-0.5B is the current open candidate.
