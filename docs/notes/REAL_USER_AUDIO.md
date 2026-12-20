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
- Several recordings in one episode (`realuser.RealTurns`): the clone reference is always the **latest** real turn with
  enough words (`Voice(latest_real=True)`, default; `meta.user.voice.clone.reference = "latest real turn"`), so the
  clones after a new-topic recording follow its voice, microphone and room, and the continued bed switches to that
  recording's own floor from its start (`core.SwitchingBackground`; `meta.env.background[].switches`,
  `meta.user.real_turn.later`). Before this the second recording's own floor sat 3–8 dB from the first one's and every
  seam around it stepped by that much; with the switch each seam is again within ±2 dB of the floor it continues.
- A recording talked over stops at the next pause (`realuser.next_pause`), the user then goes on in the cloned voice
  or with a new recording, never with the rest of the cut one.
- The demo's canned agent speaks (`CannedAgent(audio=[...])`): its turn lasts as long as its clip, so the user answers
  after it has finished; a text-only canned agent now times CJK replies by characters (`user.n_words`) — before,
  a Chinese sentence counted as one "word" of 0.3 s and the dubbed assistant overlapped the user's next turn.

### The assistant's voice (demo listening versions)

The user's clones were rated fine; the assistant's preset voice was heard as "unsteady in tempo". Measured on the
demo's 30 assistant lines (`REALISM_METRICS.md`, speaking rate): the qwen3-tts-flash presets insert 0.6–0.9 s pauses
inside long English sentences and their local rate varies more than the real speakers' (local-rate CV up to 0.32–0.51
against a real 90th percentile of 0.26); the cosyvoice-v3-flash presets `longanyang` (male, max 0.21, pauses
≤ 0.46 s) and `longxiaochun_v3` (female, max 0.24, pauses ≤ 0.49 s) stay within the real range and are the demo
defaults (`ASST_VOICE`, one male and one female, alternating over the speakers of a language); of the other female
presets screened, `longanhuan` also passed (0.19 / 0.30), `longanwen_v3` and `longanli_v3` did not (English 0.31 /
0.29 with 0.7–0.8 s pauses). A self-hosted Fun-CosyVoice3 cloning a clean preset clip is the no-API alternative,
measured in the same table.

### Pace of the clones

Two Chinese clones were heard as "one character at a time, slow overall": 17 characters in 8.6 s with nine in-sentence
pauses (one of 1.1 s) where the speaker says 4.6 characters a second, and 16 in 8.9 s with pauses of 1.4 / 0.7 / 0.7 s.
The syllables themselves were at the speaker's speed; Fun-CosyVoice3 spaces the words out when the reference is a
short (1.5–2.9 s), quiet, gated phone recording — the clones from a 6 s reference were fine. `Voice(pace_check=True)`
(default) screens every clone against its reference with `realuser.paced_like` (units per second at least 0.65 of the
reference's, no in-sentence pause longer than the reference's longest + 0.25 s, never under 0.6 s), synthesizes once
more when it fails, and if that fails too cuts the better sample's pauses down to the speaker's own longest pause
(`realuser.squeeze_pauses`, never under 0.3 s, 10 ms crossfades in the middle of the pause; the words are untouched).
Every clone is also cut to its words (`realuser.trim_to_speech`): one re-synthesized clone opened with 3.6 s of
imitated room at −38 dBFS, which a peak-relative trim keeps and which made the user "start" 3.6 s before speaking.
On the six demos the screen fired on six of 18 clones; after it the two complaints read 2.5 and 2.1 characters a
second with pauses ≤ 0.38 s (were 1.3 / 1.2 with 1.1–1.4 s pauses). One English clone stays under 0.65 × a fast
reference (2.1 against 4.0 words/s) with its pauses already at 0.3 s: the model's own pace on that speaker, not
word-spacing, and the screen leaves it. The screen's numbers are in REALISM_METRICS.md.

### Other kinds of recording (2026-12-11, four new cases)

Run through the same pipeline (`demo_cases.py` in the scratchpad), one GPU job of 8 minutes:

- **Phone banking, 8 kHz µ-law, spontaneous** (MInDS-14 zh-CN and en-GB, one recording each, no speaker ids): clones
  at ECAPA 0.57–0.82 against the reference, bed level within 1.2 dB, no leakage. The zh clones copy the handset's
  noise gate again (fast offsets 0.6–1.6/s); the en-GB clone keeps the British vowels by ear of the metric only (no
  second recording to compare with).
- **A six-year-old, non-native English, close mic** (speechocean762 speaker 0094, two recordings): the child's voice
  survives cloning (0.50–0.52 against his other recording, where real-vs-real is 0.63); bed within 0.8 dB, colour
  1–5 dB.
- **Headset close-talk with digital silence between words** (SLURP FO-488): found a bug — a tightly cut clip has no
  pause ≥ 300 ms, so `analyze` fell back to the quietest 30 % of frames, which were word decay at −45 dBFS, and laid
  that under the whole call (+54 dB over the recording's floor). Now a recording whose only non-speech frames are
  digital silence (< −75 dBFS) gets `bed = "silence"`: nothing is continued, steps +1.3 dB (dB noise at −96 dBFS).
- Pace: clones of fast, short English commands (4.4 words/s) come out at 2.5–2.8 words/s whatever the reference; the
  screen re-synthesizes and squeezes, the rate stays the model's. Chinese banking clones 1.6–3.4 characters/s against
  a 2.3 reference, no pause over 0.64 s.

### Duplex behaviour with real audio (2026-12-11, four cases)

Four episodes exercised the turn-taking machinery with a recorded user and clones of it (scratchpad `demo_duplex.py`
/ `duplex.json`; assistant spoken by the preset voices inside the episode, `CannedAgent(audio=..., yield_after=300,
min_words=2)`; listening sounds and barge-ins placed by a scripted listener and `KeywordInterrupt`, not a model):

| Case | What happens | Measured |
|---|---|---|
| news_en (SLURP ME-144, far-field) | "mm-hmm" and "okay" at two phrase ends of a long reply, then a barge-in | sounds 0.28 s at −3.3 dB and 1.08 s at +1.4 dB against the user's own speech level (the "okay" is a slow, full word, not a listening sound); assistant stops 0.42 s after the barge-in, mid-word (+0.6 dB at the cut) |
| drama_zh (MAGICDATA 5_2197, phone, gated) | "嗯", "哦" at two phrase ends, then "行了行了…" | sounds 0.56 / 0.54 s at −0.9 / −0.6 dB; assistant stops after 0.71 s, in a pause (−19.8 dB at the cut); clones vs the other real clip 0.69 / 0.53 (real vs real 0.70) |
| bank_zh_eager (MInDS-14, 8 kHz) | the recording in two pieces around its real 0.66 s pause after "你好，"; the assistant answers the greeting 0.38 s into the pause; the user's second piece comes 0.16 s later as a barge-in | the assistant stops after 0.44 s (−17.6 dB at the cut); the later clones follow the second piece as reference (0.55 / 0.41 vs the other real clip, real vs real 0.65); bed −1.9 dB after piece 1, +0.3 after piece 2 |
| bank_en_talkover (MInDS-14 en-GB, 8 kHz) | the assistant starts 2.6 s into the recording; the user yields | the recording stops 1.18 s later at the 80 ms gap after "like" (−4.7 dB at the cut: the speaker has no pause ≥ 60 ms, so `next_pause` finds a word edge, not silence); unsaid "ke to make a payment." is proportional text, not the words; the user restates in the cloned voice |

Findings: the seams hold under overlap (bed level −0.3 … −1.9 dB, leakage 0, bursts 0 in every case; edges around
overlapped turns are not measurable and the page leaves them out); a one-word backchannel cloned by Fun-CosyVoice3 is
said as a word, not a listening sound ("okay" 1.08 s at the full speech level, where a real "okay" backchannel is short
and 3–6 dB down) — recorded backchannels of the speaker (`VoicePack`) or a level/duration cap for `kind="backchannel"`
are the fix; the assistant's stop is a hard cut of its clip (20 ms fade in the demo mix), which on a word reads as
"+0.6 dB at the cut" and is heard as a chopped word; two bugs surfaced and were fixed: `_speech_on` took a 20 ms pop at
the start of the 8 kHz recording as speech (the lead became a 1.5 s "pause" and the rate halved; runs < 60 ms are now
ignored), and `CannedAgent.min_words` counted words by spaces, so a Chinese barge-in could never make it yield (now
`user.n_words`). GPU: 8 min 44 s (job 9275186). Backchannel norms used in REALISM_METRICS.md: mean 329 ms (L1 German) / 475 ms (L1
Italian) (Sbranna et al., *Linguistic Approaches to Bilingualism*), "yes" backchannels 349 ms, 248–534 ms (Krepsz 2022,
Linguistica Silesiana 43); backchannels shorter, lower in pitch and intensity than agreements (Gravano & Hirschberg
2011, *Computer Speech & Language*; Kholiavin & Mamushina on Russian); whisper-small transcribes the demo sounds as
"You" (mm-hmm, 0.26 s), "Okay.", "嗯", "嗯". Follow-up the same day: the user accepted the clone route for listening sounds
(recorded backchannels of the speaker are rarely available) with metrics watching them, so the gym now delays each
sound by a drawn reaction time and caps its span and level (`Voice.backchannel_max_ms` / `backchannel_db`,
`TurnTaking.backchannel_delay_ms`); the assistant's hard cut on a barge-in stays (OpenAI Realtime clears the output
buffer at `speech_started`; Alexa stops its TTS at once), with a 20 ms fade in the demo mix.

## Open

- Interruptions: the cut is at an energy pause, not an ASR word boundary; the LLM is not told which words were heard
  (`heard_text` is proportional). A share of users who talk through a barge-in is not modelled for recordings.
- Later real turns: `RealTurns` places them at fixed indexes; an `LLMSource` is not told the topic changed beyond the
  recording's text appearing as the user's turn.
- Leveling: recorded turns are not levelled; cloned turns are matched to them, so an episode's level follows the
  recording, not `SPEECH_DBFS`. Fine for the pilot; the SNR regime is off for such tasks anyway (the recording's own
  floor is the background).
- Human ratings so far: one rater, 12 speakers, two languages. Model choice for IG's default clone should rest on a
  small A/B with more raters; Fun-CosyVoice3-0.5B is the current open candidate.
