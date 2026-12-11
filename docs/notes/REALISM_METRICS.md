# Realism metrics for user audio

The automatic checks used to judge synthesized user turns against real recordings (voice, noise floor, naturalness),
what each one can and cannot see, and the thresholds that came out of the 2026-12 listening rounds
(REAL_USER_AUDIO.md). Rule of thumb from those rounds: a metric is a **screen**, not a ranking. Human ratings settle
what is audible, with only gaps of two or more points (on 1–5) trusted; a metric that disagrees with a large gap is
wrong, a metric that disagrees with a one-point gap is not informative either way.

Second rule: **no processing step is universal; the metrics are what tell us when to adapt it.** Every new kind of
recording (8 kHz phone, far-field, headset digital silence, a child) broke a step that was fine on the recordings
before it. A metric outside its natural-variation band on a new recording is a signal to add a branch or a check to
the pipeline, never to move the threshold until it passes; and the metric set, not any one processing method, is the
thing to keep trustworthy, because it is what lets a method be changed safely.

## Voice (timbre)

| Metric | How | Reads | Blind to |
|---|---|---|---|
| ECAPA cosine vs **another real clip** of the speaker | speechbrain `spkrec-ecapa-voxceleb`, 16 kHz, cosine of embeddings; the comparison clip must not be the clone reference | wrong speaker, wrong gender, a clone that drifted (below the other-speaker floor ≈ 0.1); real-vs-real sits at 0.36 (en far-field) / 0.54 (zh phone) | everything above that: four models at 0.33–0.39 were rated 1 to 5 by ear with zero rank correlation |
| ECAPA cosine vs the **first turn** | same | nothing extra: the first turn is the reference, so clones score 0.5–0.8 (channel copied) | — |
| WavLM-base-plus-sv cosine | transformers x-vector | — | saturates on far-field audio (other-speaker floor 0.58, same-speaker 0.84, clones 0.91): do not use for channel-mismatched pairs |

Use: reject a clone below the other-speaker floor; otherwise rank by listening.

## Noise floor and seams

Reference bed = the real turn's speech-free material (strict energy VAD, 100 ms trimmed before and 250 ms after
every word; `realuser.analyze`). Continuation bed = the audio in the gaps between turns after the real turn.

| Metric | Definition | Natural variation (same speaker, another take) | Target |
|---|---|---|---|
| level difference | median 50 ms frame level of the continuation − that of the reference bed, dB (never RMS: a gated or bursty bed's RMS is 15–20 dB above its typical level) | en 0.3–11, zh 1–17 | within ±2 dB |
| colour difference | RMS over 100–7000 Hz of the two long-term spectra in dB after removing the mean level, `tools.ltas_distance_db` | en 2–6, zh 3–10 | < 2 dB (own pauses looped), < 5 dB acceptable |
| flutter difference | std of 50 ms frame levels, continuation − reference, dB | ≤ 2 (en), up to 7 on gated phone audio | within ±2 dB |
| boundary step | RMS of the first 0.5 s after the real turn − RMS of its non-speech tail (or its bed), dB | 0–2 | within ±2 dB |
| per-edge step | bed 100 ms after a turn − bed 100 ms before it, for every inserted turn (user and assistant) | — | within ±2.5 dB (values of +2…+4 right after a turn are the word's own decay) |
| speech leakage | fraction of continuation-gap frames Silero VAD calls speech, computed per gap and taking the worst gap (on a concatenation of gaps Silero fires at the splices of gated near-silence) | 0 | 0 — anything else is the user's words looping ("echo of the query") |
| burst fraction | fraction of 20 ms gap frames more than 10 dB above the gap median; max rise above the median | 0–2 %, ≤ 8 dB | ≤ 2 %, ≤ 12 dB — a breath or click in the loop is heard as reverb |
| global-bed SNR sanity | a bank bed laid under everything at the measured floor | — | level ±2 dB, colour 3–8 dB: fallback only |

What the floor estimate must never be: the quietest 300 ms of a fixed first window (speech on short turns, +10–17 dB
errors) or the RMS of a bursty sample (burst-inflated). Use the median 50 ms frame level of the speech-free material.

## Naturalness / articulation (envelope screens)

| Metric | Definition | Reads |
|---|---|---|
| intra-utterance silent fraction | share of 10 ms frames inside the utterance below the 80th-percentile level − 30 dB | a cloned noise gate (phone recordings under −60 dBFS): real zh clips 11–26 %, en 0; clones 14–51 %, the one rated "every word cut off" was at 42 % |
| fast-offset rate | per second of speech: level falls ≥ 18 dB within 40 ms to below speech − 25 dB, followed by a 20–200 ms dip | staccato / gated output; Qwen-Audio-TTS API 0.4–2.2/s on en where real = 0 |
| runaway duration | turn longer than `Voice.max_ms(text)` | TTS that did not stop (already handled in `Voice.render`) |

Pitch (median F0), bandwidth (HF/LF energy ratio) and both speaker-embedding metrics did **not** catch the
cut-word-endings failure; the two envelope screens did.

## Speaking rate (assistant and user TTS)

Syllable onsets from the spectral-flux onset envelope (librosa `onset_strength`, 64 mels to 4 kHz, peaks with a
0.08 s wait), on the trimmed utterance.

| Metric | Definition | Real speakers (demo recordings) | Reads |
|---|---|---|---|
| rate | characters (zh) or words (en) per second | en 1.2–2.3 words/s (far-field, slow), zh 2.9–4.8 chars/s | too fast / too slow for the persona |
| inter-onset CV | std / mean of onset intervals under 0.6 s | 0.27–0.57 | rhythm; natural speech is itself irregular, so only extremes matter |
| local-rate CV | std / mean of onsets per 1 s window, 0.5 s hop | median 0.13 (en) / 0.18 (zh), 90th pct 0.26 / 0.33 | the "unsteady tempo" a listener hears: a sentence that rushes, then drags |
| in-sentence pauses | pauses ≥ 0.25 s inside the utterance (30 dB under the 90th-percentile level) | en 0; zh 0.8 per clip, up to 1.1 s | TTS inserting a breath after every clause |

Use: compare a candidate voice's local-rate CV maximum and pause count with the real speakers' 90th percentile; a voice
above both on the same lines is the one heard as unsteady. On the demo lines (2026-12-11) qwen3-tts-flash Cherry /
Serena / Ethan reached 0.32 / 0.51 / 0.29 with pauses to 0.8–1.0 s; cosyvoice-v3-flash `longanyang` (male) 0.21 and
0.46 s, `longxiaochun_v3` (female) 0.24 and 0.49 s, `longanhuan` 0.30 and 0.42 s; `longanwen_v3` / `longanli_v3`
0.31 / 0.31 with pauses to 0.84 s. Keep one passing voice of each gender as the defaults.

### Pace of a clone against its reference (`realuser.pace`, `paced_like`)

| Metric | Definition | Reads |
|---|---|---|
| units per second | CJK characters or words over the spoken span (first to last speech frame) | a clone slower than 0.65 × its reference speaker |
| in-sentence pauses | runs ≥ 0.25 s of non-speech frames inside the span | word-spacing: the two clones heard as "一字一顿" had 9 pauses (max 1.1 s) and 3 (max 1.4 s) where their speakers had none / 0.36 s |

Speech frame = within 22 dB of the *loud*-speech level (the frames within 20 dB of the loudest) and 6 dB over the
5th-percentile floor; the level must not be pulled down by a room the model imitated (−38 dBFS for 3.6 s before the
first word, in one clone). Allowed pause = max(0.6 s, reference's longest + 0.25 s). A failing clone is re-synthesized
once, then its pauses are squeezed to the speaker's own longest (≥ 0.3 s); every clone is cut to its words first
(`realuser.trim_to_speech`). This is numpy-light and runs online (`Voice.pace_check`). Measured in the mixed
microphone track the same numbers shift by a frame or two (the bed sits in the pauses), so a 0.62 s pause there
against a 0.6 s limit is not a failure.

## Listening sounds (backchannels)

A backchannel is not a word said in full: the corpus studies agree it is short, lower in pitch and intensity than the
same word used as an agreement, and it follows the speaker's phrase end by a reaction time. Proposed screens (bands
provisional, from the literature cited in REAL_USER_AUDIO.md and from the 2026-12-11 duplex demos; to be replaced by
measurements on recorded backchannels of the same speaker when we have them):

| Metric | Definition | Band | Demo (Fun-CosyVoice3 clones) |
|---|---|---|---|
| duration | spoken span of the sound (`realuser.pace` span, threshold from the reference SNR) | 0.2–0.6 s (means 329–475 ms, "yes" 248–534 ms) | "mm-hmm" 0.16, "okay" 0.18, "嗯" 0.32, "哦" 0.30 (the first reading of "okay" as 1.06 s was the clone's imitated room, 16 dB under the words, counted as speech) |
| level vs own speech | active level − the speaker's active level in the recording | −8 … 0 dB (lower, never louder) | before the cap −3.0, +0.8, +0.5, **+1.4**; with `backchannel_db` −4: −6.6, −4.5, −4.9, −4.6 ✓ |
| pitch vs own speech | median F0 of the sound against the recording's 10th–90th percentile | inside the range, at or below the median | "嗯" 198 Hz, "哦" 204 Hz in 190–297 (below the 254 median ✓); en sounds too short for pyin |
| onset after the phrase end | start − the agent's phrase boundary it answers | 0.1–0.7 s (a reaction, not a reflex) | **all four at 0–30 ms** (the gym emitted at the decision point itself) ✗ → `TurnTaking.backchannel_delay_ms` (150, 500) drawn per sound; replay 0.28–0.47 s ✓ |
| wordness | onsets (syllables) in the sound vs the written token; a sound said as a full word has every syllable stressed | ≤ the token's syllables, no in-sound pause | not needed once the span is read right; kept as a screen for a TTS that stretches the token |

The clone's *timbre* on a sub-second sound cannot be read by ECAPA (0.5 s is below its reliable length); pitch range and
level against the speaker's own recording are the usable proxies, and listening decides. What the demo showed was one
timing defect in the gym (every backchannel at the decision point itself, 0–30 ms after the phrase end) and one
synthesis defect (the one-word token said as a word). Both are now screened online: the sound starts
`TurnTaking.backchannel_delay_ms` (150–500 ms, drawn per sound) after the point, and `Voice` keeps a `kind="backchannel"`
turn a listening sound (`backchannel_max_ms` 600: re-synthesize once, then the language's plainest sound
`LISTENING_FALLBACK` — "mm-hmm" / "嗯" — keeping the shortest; then `backchannel_db` −4 dB under the speech level).
Recorded sounds of the speaker (`VoicePack`) are still preferred when they exist, which is rare.

The reading itself needed a fix: a clone imitates its reference's room, and on a far-field reference (SNR 10.7 dB) that
room sits only ~16 dB under the words, so the fixed "22 dB under the loud level" counted it as speech (the raw clip's
5th-percentile floor is its digital silence, so the floor rule did not help either). `Voice._below_db` now takes the
threshold from the reference: min(22, SNR − 3) dB, never under 8, for the trim and for the listening-sound span. The
pace screen (`_paced`) still uses 22 dB on both sides, which is consistent for rate but may count imitated room as a
pause on far-field speakers; to revisit with more far-field references.

## Noise floor with several recordings

With more than one real turn, each continuation is scored against the recording it continues: the gaps after real
turn *k* up to real turn *k+1* against turn *k*'s own speech-free material (`beds[]` in the demo metrics). Scoring the
gaps after a second recording against the first recording's floor measures the two recordings' difference, not the
seam.

## Detectability

Leave-one-speaker-out logistic regression, real vs synthetic turns of the *same speaker saying the same sentence*:
a weak probe (log-mel mean / std) at chance (0.36–0.56) means the bed and the rendering leave no simple fingerprint;
a WavLM mid-layer embedding probe at 0.78–0.81 is the model's own fingerprint and a common channel (7 kHz low-pass,
Opus 16 kbps, shared bed) does not remove it. Do not aim for 0.5 against the strong probe; aim for the label being
unexploitable (real and synthetic turns in randomised roles and positions) and check after training that the agent's
behaviour does not differ between real and synthetic turns. Unmatched text inflates the weak probe (0.75): always
match content before reading it.

## Where the code is

The gym ships the parts that run online (`interaction_gym.realuser`: analyze / continue_bed / match / next_pause). The
offline metric scripts (ECAPA, Silero VAD, LTAS fits, choppiness, detectability probes) live in the experiment
scratchpad of the 2026-12-10 session (`realuser/{tools,fit,smooth,gate,detect}.py`) and are to be moved under
`scripts/realism_metrics/` when the pilot stabilises.
