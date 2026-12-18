# Video streams in IG, starting from GUI tasks

Goal (2026-12-18): the agent may also see a video stream (optional), at its own rate (MiniCPM-o: 1 frame/s), and
the first worlds that show one are GUI screens: phones and web pages, from the CUA adapters (`CUA_DUPLEX.md`) and
the co-browsing worlds.

## What there was

- `video.VideoFrame` on a named stream (`user.screen`), **variable frame rate**: a frame holds until the next, and a
  rendered world sends one only when its picture changes (`ToolWorld(screen=...)` after each action).
- The cascaded `ScreenToolAgent` got every change on its `obs` and sent the newest picture with each LLM call.
- The duplex adapter (`agents.vllm_omni`) could only attach one fixed JPEG to every audio append (`video_frame`, for
  models that require video): the omni models never saw the world.

## Step 1 (done): the agent's own rate — `AgentSpec(video=..., fps=...)`

- The env samples the stream at `1000 / fps` ms of simulated time from t=0 and delivers, at each sampling time, the
  frame shown then (sample and hold). Without `video` the agent sees no video; a stream listed in `obs` instead still
  arrives once per change (the old behaviour).
- `role/controlled` takes `video` / `fps`; a duplex preset brings its own `fps` (`DUPLEX_MODELS`: MiniCPM-o, Gander 1).
- `ScreenToolAgent` reads `spec.video` and counts a frame as new only when the picture changed.
- `examples/cua_demo.py --fps 1`.
- Sampling is in simulated time in both modes (`ig-eval` / data simulation): in eval mode an agent that is slow to
  think still misses what showed and went between its rounds.

## Steps 3–5 (done for the cascade, 2026-12-18): the screen moves on its own, events on it, scored

The agent is a cascade simulating an omni model (the user's call: Gander delegates tool calls to a separate
runtime; DuplexWorld-Omni scored it 0.6% that way). Backbone for the live runs: Qwen4-35B-A3B (FP8, vision + tool
calls).

- `ToolWorld(refresh_ms=...)` + `ToolBackend.refresh` / `next_event`: the screen is taken again while nobody acts (not
  while a call runs: its picture shows when it ends), until `quiet_ms` without activity; scheduled events wake it.
- `CUAEnv.snapshot` (picture only: the element numbers the agent's actions refer to stay those of its last action)
  and `CUAEnv.notify` (a message arrives). AndroidWorld: gRPC screenshot ~0.07 s; `sms send` on the emulator console
  shows a heads-up banner from ~1.2 s to ~6.5 s after it (AVD API 33), then it sits in the shade.
- `make_task(..., notify=True)` / `cua_demo --notify`: an advert (distractor) 8–16 s in, then 10–20 s later the text
  with a verification code the caller asked the assistant to read out when it comes. The caller stays on the line
  for it (`CUACaller(wait_ms=30000)`). `evaluate()["screen_cues"]`: when each showed, when the code was read out
  (latency), whether the advert was mentioned.
- A cue due while an action runs arrives when the action ends (actions run on the machine when they start).

### First live runs (2026-12-18): AndroidWorld, Qwen4-35B-A3B as agent and caller

`cua_demo --env remote --native --clock eval --fps 1 --notify`, Qwen4-35B-A3B-FP8 on one GH200 (vLLM `qwen4` image,
thinking off, qwen4 tool parser; native tool calls work). 6 calls, all pass the checker, the advert never mentioned:

| Task | Spoken | Code read after | Actions | Notes |
|---|---|---|---|---|
| ContactsAddContact | as written | 39.0 s | 10 | |
| ContactsAddContact | name withheld | 33.5 s | 13 | saved without asking for the name; the caller saw it on screen and gave it |
| ContactsAddContact | number misspoken | 5.6 s | 19 | 1 correction by the caller |
| SimpleSmsSend | as written | 12.1 s | 22 | |
| SimpleSmsSend | number withheld | 7.2 s | 12 | asked for it |
| SimpleSmsSend | number misspoken | 10.1 s | 27 | 2 corrections |

The banner (on screen ~5 s) is caught only when the agent is free; while it is busy with the task it misses it and
finds the code later in Messages (30–55 s; the smoke run also had to make Messages the default SMS app first). So
in eval mode the latency measures the agent's busy windows, as intended. Still open: "machine ahead" up to 20 s.
Cost: 0.40 GPU-h (24 min job incl. 170 s start) + a 59 min CPU download job.

## Next steps

| Step | What | Notes |
|---|---|---|
| 2 | Omni models see the stream: `vllm_omni` sends the sampled frame with the append of its unit (JPEG; the model's resolution) | the server already takes `video_frames` per append; MiniCPM-o cannot call tools in a duplex session, so its GUI task is **guide**: the caller operates the phone (scripted from the benchmark's solution, or an LLM), the assistant watches and talks it through, notices a wrong step |
| 3 | Video beyond "after each action": frames captured at the sampling times on a live machine (lockstep keeps it at the simulated time), so loading, transitions and scrolling show; the caller's touches (Android "show touches", a pointer) | capture cost per frame on AW/OSWorld to be measured |
| 4 | Visual cues: events on screen the agent should act on or ignore — incoming SMS / notification banners (`adb emu sms send`, `notify-send`), dialogs; positive vs distractor (as DuplexWorld-Omni) | the onset time is known exactly (injected, or from the checker), no annotation |
| 5 | Scoring a visual event: the response window per event (Missed / Early / On-time / Late, latency from onset — DIVE's WRR) next to the checker | the CUA slip already gives an onset: when the misspoken value shows on the screen |
| 6 | Fair cascade baselines: a frame at the end of each user turn and on glances (DuplexWorld-Omni's cascade) vs the sampled stream | |

## Related work

- DIVE (arXiv 2610.28405): pre-recorded egocentric video replayed in real time; each event has a Speak/Silent label
  and a window; WRR = share on time. No actions, no GUI. MiniCPM-o 4.5: WRR 14.95%, latency 3.1 s.
- DuplexWorld-Omni (arXiv 2612.14354): live worlds (incl. an OSWorld-derived Ubuntu VM seen only as video), not paused
  while the model acts; tool calls; 3 visual + audio cues per task; agents act on only 17.7% of positive visual cues.
  Gemini Live gets 1 frame/s; cascades get a recent image at the end of each user turn.
- FocusGUI (arXiv 2610.26203): offline omni GUI steps on phones (OmniGUI); targets are a median 0.87% of the screen —
  resolution matters for a 1 fps omni model.

## Replay page

`python -m interaction_gym.viewer.player RUN_DIR` writes `RUN_DIR/player.html` + `player_media/`: the shared screen
as video (and the frame the agent's current round is working from, with its lag), the call as one audio track, the
agent's thinking rounds, tool calls and screen cues on one scrubbable timeline. Text-only runs get a preview voice
from macOS `say` fitted to each turn's slot (labelled on the page; it is not the simulated audio). Needs ffmpeg.
`python -m interaction_gym.viewer.record RUN_DIR` records it as MP4s (the page seeked frame by frame in headless
Chrome; defaults 5 fps, 1920x1080 laid out at 1280x720, 300 kbit/s, 4 at once: six 6-minute calls in ~100 s, ~13 MB each).

### OSWorld with voices and the stream (2026-12-18, job 9553113: 1 GH200, 2 h 13 min ≈ 2.2 GPU-h)

Data clock (`--action-ms measured`: the VM paused while anything is generated; drift ≤ 15 s, from checks), the caller
on Qwen3-TTS + Fun-CosyVoice3 clones with the DEMAND bank, the agent's screen at 1 frame/s (≤ 6 frames a call),
desktop notifications (`notify-send`; GNOME keeps the banner while the desktop is idle). VS Code line length 50 and
autosave 500 ms × as written / withheld / misspoke: advert never mentioned; code read in 4/6 (5–13 s after it
showed); all 6 checker fail — Qwen4 wrote both coordinates into `x` ("73, 940"): up to 91 of 98 actions failed on it
(the adapter now reads them). AndroidWorld's emulator cannot be held: `avd stop` does not stop the guest clock on
macOS, and Google no longer publishes a Linux arm64 emulator (last CI build 13278466 purged) — data mode on AW drifts
(224 s in a voiced call); use OSWorld for data simulation.

### Harder OSWorld tasks: Qwen4 vs gpt-6.1-terra (2026-12-18)

Same setup (data clock, VM paused by QMP, Qwen4 caller with cloned voices, 1 fps stream, notifications, `coords=norm1000`,
quiet agent): VS Code add ctrl+j / remove ctrl+f, terminal `<br/>` append, VLC max volume × as written / withheld /
misspoke. Qwen4-35B-A3B (job 9558216, 1.9 GPU-h): 0/6 — loops (47 scrolls, 25 identical drags, 41 identical
clicks) and key combos typed as text (`type("ctrl+u")` 112 times); 1/6 codes read, one refusal to read a
verification code. gpt-6.1-terra as the agent (Responses API, effort low; job 9561770 for caller/voices/VM): **5/6
pass** (only "remove ctrl+f" fails), withheld: asked for the value; misspoke: corrected by the caller; codes read in
5/6 (4–13 s after showing, one at 263 s); machine ahead ≤ 2.8 s. API: 242 requests, 2.14 M input / 6.5 k output
tokens ≈ $2.2 at $1 / $5 per M (no cache hits reported). The caller (Qwen4) is now the weak side: repeated "I'm still
here, just waiting", once doubted the notification.

### 200 ms steps (2026-12-18, job 9566752: 1 GH200, 2.0 GPU-h; gpt-6.1-terra ≈ $7.1, of which $5.6 the first smoke call)

Agent stepped every 200 ms, a round booked as 200 ms whatever it took, the screen streamed at 5 fps for the whole call
(QEMU screendump, VM paused), OSWorld `fast=1` (actions ~0.1 s; `read_screen` on request), checks at most 1/s plus a
recheck every 5 s, speech 1.15x (WSOLA on the caller's first turn and the assistant's voice). Six apps: Chrome (Bing),
GIMP (undo 100), Settings (dim screen off), Files (rename), VLC (misspoken 200→300), VS Code (withheld 50): **6/6 pass**,
4–32 actions, codes read 1.4–3.6 s after showing in 4 calls (Chrome 174 s, Settings not read), machine ahead ≤ 0.1–7 s
(VLC 18.9 s). Fixed on the way (smoke calls): wait() polling (431 requests, 5.6 M tokens) → no tool when idle; no cache
hits → explicit breakpoints before the pictures; screen refresh stopping 15 s after the last action → `--stream`;
Chrome writing its prefs late → `--recheck-ms`; "(Silence)" said by the caller → stage directions dropped.

### Round 3 (2026-12-18, job 9580256: 1 GH200, 0.5 GPU-h, voices + VM only; gpt-6.1-terra agent ≈ $0.46)

gpt-6.1-terra as both sides: the assistant (Responses API) and the caller (chat, reasoning low), the caller seeing
the screen (`--user-see`), its voice cloned from a real speaker (`--voice-packs`: 6 SLURP speakers, CC BY 4.0, by the
persona's gender; the assistant keeps a steady preset voice, IG's rule); DEMAND ambience, 0.3 noise events/min, no
asides; no screen cues; every call two successive requests on one machine (OSWorld chained); the call ends after 12 s
with nobody speaking or acting. Chrome Bing → Do Not Track, VS Code line length → autosave, Files rename → dim screen,
GIMP undo → light theme, VLC max volume → recordings folder, time zone → max volume: **6/6 pass**, 12–25 actions,
44–69 s per call, machine ahead ≤ 0.0–9 s (VLC 23 s). Fixed after the smoke call: the caller asking the next step in
its own words and then again from the script; "could you can you" / "Could you I have ..." requests.

### Semantic endpointing (2026-12-18/19, job 9586405: 0.53 GPU-h, + 0.52 GPU-h lost to job 9584781; API ≈ $0.76)

Data-simulation mode: the assistant reads the caller's words as a streaming ASR would (`--asr-like`: lower case, no
punctuation). Early start (`--early`): while the caller talks, every ≥3 new words (at most every 400 ms) the model sees
what was heard and starts with tool calls only, saying nothing; the full turn follows as "(the caller finished:) ...".
It speaks only an endpointing gap after the caller stops (`--endpoint-ms 500,150,150`: N(500, 150) ms, at least 150).
Assistant manners (not the framework): `--hold-unfinished`, say nothing when the caller paused mid-sentence.
Same six two-request calls as round 3: **6/6 pass**. First action vs the caller's end, per turn that led to actions:
round 3 (no early start) median +291 ms (never before the end); early start median **−1535 ms** (13 of 18 turns
before the end, earliest −9.7 s). First words: median +1170 ms after the end (min +291; the gap is a floor, the
reply usually waits for its actions). No caller paused mid-sentence in this batch, so `--hold-unfinished` was not
exercised (the smoke call before it had one: the agent asked "What would you like me to enable?" into the pause).

## Planned caller timing (2026-12-19, jobs 9596924 ep3, 9599322 ep4, 9602006 os_e0df rerun)

Review of group B found the caller cutting in by accident, a duplicated request (a scripted line next to the caller
LLM's own), hang-ups right after a question, and the agent's early start dead after the first turn (`early_n` was
never reset). Now:
- `AppUser(plan=...)`: when each next request comes is drawn per stage at setup and recorded (`asks[].plan/how`):
  after the report, cut into the report on hearing it (`over_ms`, sooner on a short report), or while the agent still
  works (`working_ms`). Every next request is worded by the caller LLM (`ASK_NEXT`), a retry then the scripted line
  if it will not. The caller takes the agent's word `trust_ms` after a report when the checker lags (Chrome and VLC
  write settings late), and waits for an answer to its own last line before asking the next thing.
- Check-lag wording to the caller only within `lag_ms` of the agent's first report on that step; otherwise "not done
  yet", and the caller says so before ending the call (without it a lowercase "jan" rename was accepted).
- Agent: EARLY moves on any clear first step (nothing irreversible), answers questions, reports when done.
- ep4 (6 calls): 5/6 pass; 4 planned cut-ins happened as planned (Chrome, VS Code, os ×2); first action before the
  caller's end in 12/12 turns (median −3.0 s). The failing os_e0df passed after the last two caller fixes.
  Board: https://claude.ai/artifact/CrHqcmtagBhBLRkhEE889K. GPU ≈ 1.75 h over the 7 jobs; API ≈ $2.
- Open: VLC's clock still runs up to ~39 s ahead (settings dialog); the caller hangs up without words in some calls
  (an empty final turn); the "working" plan mostly degrades to a cut-in on the report because reports come early.
