# Any CUA benchmark as a duplex call (`interaction_gym.cua`)

Goal (2026-12-17): given a computer-use (CUA) environment, get a full-duplex voice version of it by plugging in an
adapter — no per-benchmark caller, eyes or scoring code. Survey of candidate benchmarks: `CUA_SURVEY.md`.

## The one requirement

A CUA benchmark already has a screen, an action space and a checker of the world's state. The adapter
(`cua.adapter.CUAEnv`) exposes them plus the task's **config** — the parameters the checker reads — and a
`check(handle, spec)` that judges the *current* state against *any* config of the task. Everything else follows:

| Piece | Module | Same for every adapter |
|---|---|---|
| What the caller says: the benchmark instruction, or a variant | `cua.spoken.make_task` | slots = config values the instruction says (`auto_slots`), alternatives by kind (names, phone numbers, dates, times, numbers) |
| The machine on the shared screen | `cua.backend.CUABackend` | actions = tools, picture = `video.SCREEN`, view = the checker's verdict on the true config and every variant |
| The caller | `cua.caller.CUACaller` + `CheckEyes` | notices a variant the state satisfies (misspoken value, decoy) while the true task is not, says so (cutting in), asks the next staged step when the last shows done |
| Scoring | `cua.score.evaluate` | the checker on the end state against what the caller *meant*; corrections and whether they were too late; for a held-back value, asked or guessed |
| Another Python / stack | `cua.remote` | the adapter runs where the benchmark is installed; the episode talks HTTP (one POST per method) |

Cues (`cua.spoken.CUES`): `none`, `misspoke` (one slot said wrong, noticed on the screen), `withheld` (one slot left
out, given when asked; guessing shows as a decoy), `staged` (a chain of tasks on one machine, asked one at a time).
Wrong values the agent produces by itself are seen through the decoys (each slot's alternatives).

**No LLM judges the screen.** The caller LLM only words the turn; what is wrong comes from the checker.

## Who owns what (plugins, 2026-12-19)

A call is the bundle `cua_live` (`examples/cua_demo.py` only turns its flags into `--set`s on it); each part is a row:

- **the caller** (`role/cua_caller` → `cua.CUACaller` + `cua.CUASource`): what it says and when — its first request
  in its own words (`spoken_first`), held-back values, the planned next request and change of mind, its voice (a
  real speaker's pack: `user.VoicePack.choose`), listener, surroundings — and when it **hangs up** (`bye_ms` after a
  goodbye, `quiet_ms` of nothing happening once everything is asked; `st["hung_up"]`, which ends the `Env`);
- **the assistant** (`agent/screen_tool` → `agents.watcher.ScreenToolAgent`): its manners (`watcher.RULES`: speak
  briefly, ask instead of guessing, check a result before saying it is done, type exact values, change tack when an
  action does nothing), its steady voice, endpointing, early action. The machine's session says only what is operated
  and how (`cua.backend.INSTRUCTIONS`: the device, the tools);
- **the machine** (`tool/cua` in `node/tool_world`): clock (lockstep), check pacing, and several machines
  (`machine.urls`): an episode takes a free one, so `driver.concurrency` calls run at once in one process;
- **the scoring** (`scorer/cua`): `cua.evaluate`, `meta.cua` and one line on the call (`cua.summary` → `meta.note`).

Parallel OSWorld: one `cua.remote osworld` server per VM (ports 8031, 8032, …; each boots its own overlay, free ports,
work dir), then `--url` with all of them. The models' and TTS's waits overlap; the GPU (TTS) serves every call.

## Adding an environment

1. Subclass `CUAEnv` (template: `cua/adapters/toy.py`, ~100 lines): `task_ids`, `load` → `TaskSpec(instruction, config)`,
   `open`, `tools`, `act` / `observe` → `Obs(text, png, ended, error)`, `check(h, spec, final)`, `close`; optionally
   `slots` (hand-made slots for composite values), `instruction_for` (the benchmark's own wording of a variant),
   `irreversible` (a send / pay / delete: a correction after it is too late), `solution` (for `agent/cua_script`).
2. `register` it, or ship it under the entry point group `interaction_gym.cua`.
3. Run: `ig run cua --set tasks.env=<name> --set machine.env=<name> ...` (bundle `cua`), or `examples/cua_demo.py`.
   If its stack clashes with IG's, serve it: `PYTHONPATH=<IG>/src python -m interaction_gym.cua.remote <name> --port P`
   and use `env: remote, env_kw: {url: ...}`.

## Adapters (status 2026-12-17)

| Adapter | Where | Tasks | Cues that apply | Verified |
|---|---|---|---|---|
| `toy` | in-process | 3 | all | tests (`tests/test_cua.py`, 11) incl. remote + bundle |
| `androidworld` | Mac, AVD Pixel 6 API 33 arm64, `remote` :8030 | 116 | none: 116; misspoke: 14; withheld: 16; staged: any pair of different apps | live: slip variant judged by AndroidWorld's own `is_successful` on the emulator (saving the misspoken contact → slip 1, true 0; fixing → true 1); ~0.9 s per check |
| `osworld` | Isambard, ARM image under qemu+KVM (pausable: QMP), `remote` :8031 | 368 | none: 368; misspoke: 6; withheld: 6 (most checks compare to a gold *file*: no slot) | VM boot ~25 s on a GH200 node; live: writing the misspoken `editor.wordWrapColumn` 60 in the guest → slip 1, true 0; 50 → true 1; final check (with postconfig) 1 |
| `workarena` | — | — | — | not started: needs a ServiceNow developer instance (the user registers it) |
| `catch` | in-process, MuJoCo (pausable: exact) | 4 | none; misspoke: `catch_color` | tests (`tests/test_catch.py`, 7) incl. calls in both clock modes; see below |
| `juggle` | in-process, MuJoCo (pausable: exact) | 3 | none | tests (`tests/test_juggle.py`, 4) incl. a call; see below (demo 2) |
| `atari` | in-process, ALE (pausable: exact, 60 frames/s) | 9 (3 games × score / hits / survive) | none; misspoke: all (the number) | tests (`tests/test_atari.py`, 7) incl. a call; see below |
| `overcooked` | in-process, overcooked_ai (pausable: exact, 7.5 steps/s) | 6 (3 layouts × the agent serves / cooks) | none; misspoke: all (the number of soups) | tests (`tests/test_overcooked.py`, 8) incl. a call; see below |
| `tyrian` | subprocess, patched OpenTyrian over pipes (pausable: exact, 34.8 frames/s) | 3 (score / survive / clear) | none; misspoke: score, survive | tests (`tests/test_tyrian.py`, 8) incl. a call; Qwen4 runs on Isambard, see below |

## Clocks: the live machine vs. the simulated call

The machine is live (its clock runs in real time) while the episode runs in simulated time. IG has two modes, and
the clock follows them (2026-12-18):

| `examples/cua_demo.py --clock` | Assistant | Agent round | Action | Machine |
|---|---|---|---|---|
| `eval` (default) | cannot stop simulated time | as long as the LLM call (and TTS) took (`ScreenToolAgent(llm_ms="measured")`), a `SILENT` glance too; no other round starts meanwhile (what the user says waits for it) | as long as it took on the machine (`ToolWorld(latency_ms="measured")`, `Obs.ms` timed where the adapter runs) | lockstep |
| `data` (data simulation) | may stop simulated time to generate | fixed `--llm-ms` (0: free) | fixed `--action-ms` | lockstep |
| `free` (the first live calls; neither mode) | — | fixed | fixed | runs in real time meanwhile |

Only the assistant's compute counts in `eval`: the caller LLM and the checker belong to the simulator, so the
episode (and a pausable machine) is stopped while they run. A non-streaming cascade speaks only after its whole
reply is generated; a streaming one would start earlier (not modelled).

Lockstep (`CUABackend(clock="lockstep")`): the machine is paused (`CUAEnv.pause` / `resume`) except while it acts, is
checked, or catches up; before each action it runs until it has run as long as the simulated time (the backend sleeps
the difference). `ahead_ms` per action (`evaluate()["clock"]`) is how far its clock was past the simulated time: what
could not be held back (checks need the machine running; a machine without `pause`).

- AndroidWorld: the emulator console's `avd stop` / `start` (~40 ms for both), **opt-in** (`pause_device=True`). It
  stops the device's execution (a guest counter ticked once in a 4 s pause vs 37 times in 4 s running) but not its
  clock (guest uptime +5.1 s over a 5.1 s pause, macOS arm64), so what follows the clock jumps on resume. Two live
  batches failed on it: through `adb emu`, a resume is refused once adb has marked the paused device offline (fixed:
  the console port directly, then wait for adb); then adb lost the device during a check after many cycles (not
  reproduced by 40 quick cycles or pauses up to 45 s on the bench). By default the emulator is not paused, and
  lockstep only waits for it to catch up; `ahead_ms` shows the rest.
- OSWorld: QMP `stop` / `cont` on the qemu VM (`-qmp unix:<work>/qmp.sock`), 2 ms for both. A true freeze: guest
  uptime +0.01 s over a 5.01 s pause (KVM on GH200; QEMU's `kvm-adjvtime` holds the virtual counter while stopped).

## A real-time embodied task: `catch` (2026-12-20)

The CUA plumbing with a physical world: a Franka Panda on a pedestal holds a basket; a person 3 m in front throws
tennis balls (`cua/adapters/catch.py`, bundle `cua_catch`, demo `examples/catch_demo.py`). Balls fly, bounce and roll in
MuJoCo; the arm follows the basket's set point with a Panda's speed and acceleration (DLS inverse kinematics, joint
speed limits); a ball is caught when it rests in the basket. Actions: `move_basket(x, y, z)` (returns at once),
`wait(ms)`, `hold()`; the screen is the robot's head camera plus, by default, a tracker's readout of the balls as text
(`perception="state"`, the counterpart of an accessibility tree; `"none"`: pixels only).

**The machine's clock is exact.** Physics is stepped lazily to the machine's running time, and whatever the adapter
does itself (stepping, rendering) is `held_ms`, so `pause` / `resume` freeze it completely and lockstep keeps the ball
on the simulated time to a few ms (`max_ahead_ms` ≤ 5 in every call). So the two IG modes become two tasks:

- `data` (the assistant may stop simulated time; `agent.llm_ms: 0` / `agent/cua_reactive think_ms: 0`): the world is
  frozen while it thinks — catching is a reasoning problem about a paused world;
- `eval` (`llm_ms: "measured"`, or a fixed `think_ms`): the ball flies while it thinks.

Tasks: `catch_lob` (~0.9 s flight), `catch_fast` (~0.6 s), `catch_color` (red and blue, catch the one named: a colour
slot, so `misspoke` works and the checker judges the variant), `catch_two` (two balls 1.6 s apart, both). Throws are
seeded (`throws()`), aimed 15–35 cm sideways from the rest point, released at `throw_at_ms` (default 8000, after the
caller's request) after a visible 0.6 s wind-up.

The model-free baseline `agent/cua_reactive` plays the adapter's `policy` (ballistic intercept from the readout), each
decision landing `think_ms` after the observation it read. Stepped by hand (10 seeds per task):

| think | lob | fast | colour | two |
|---|---|---|---|---|
| 0 | 10/10 | 9/10 | 10/10 | 9/10 |
| 0.5 s | 9/10 | 1/10 | 10/10 | 3/10 |
| 1.0 s | 0/10 | 0/10 | 0/10 | 0/10 |

The oracle's misses at 0 are physical (a fast throw beyond the arm's reach in time; the second ball knocking the first
out), left in rather than tuned away. Gotchas: a MuJoCo `Renderer` must be closed on the thread that made it (the
machine's): collected on another thread, CGL's `make_current` hangs the process; conda's ffmpeg has no libx264
(`_encoder` picks VideoToolbox / OpenH264); a lob over ~1.1 s peaks near 3 m, out of the head camera's view.

### Demo 2: two arms juggling (`juggle`, 2026-12-20, redone 12-21)

Two Pandas side by side, as a juggler's right and left hands, juggle a cascade (`cua/adapters/juggle.py`, bundle
`cua_juggle`, `examples/juggle_demo.py`); no person in the scene. Each hand holds a 45° funnel cup (9 cm mouth): it
catches on the outside, carries the ball in, throws it across from the inside; the balls cross in the middle.
Actions: `toss(hand)` (the throw), `move_hand(hand, x, y, z)`, `feed()` (the third ball from a feeder above the left
hand), `wait(ms)`; the screen is the front view plus the tracker's readout. A drop ends the run. Tasks:
`juggle_two` (2 balls, 12 catches), `juggle_three` (3, 15 catches counted once all three are up), `juggle_three_fast`
(3, flight 0.56 s instead of 0.6).

The first version (12-20: two arms 2 m apart passing balls, a person watching, the ball's velocity set by the toss)
was not juggling and its throw did not look like one. Now the throw is physical: the cup accelerates up along the
throw's direction (10 cm stroke, ~0.07 s) and, at the release, brakes upward at 4 g; the ball flies out of the cup
on contact dynamics alone (measured launch = planned within 1 %), give or take the stroke's own error (speed ±5 %,
direction ±3°). What that took, each a physical fact:

- **A Panda cannot throw a juggling ball.** Its joint speed limits (2.2-2.6 rad/s) give an upright cup ~1.3-1.7 m/s
  (an LP over joint velocities at random postures); a 0.6 s flight needs ~2.9 m/s. The arms are Pandas in shape with
  3.5× the joint speed limits (7.6 / 9.1 rad/s), like a fast small industrial arm (ABB IRB 1100: 4.9-13.1 rad/s).
- **The arm must not be damped inside a step.** The arm is set kinematically, but MuJoCo steps its joints with their
  damping (30): the cup met the ball slower than commanded and the ball lagged out of it. Joint damping 0, armature
  20 (a ball does not push the arm).
- **A funnel, not a bowl.** In a flat-bottomed cup the ball has 1.6 cm of play and slides off the stroke; a 45° cone
  holds it centred with none. Its cup must not spin about its axis (yaw is held), or it rolls the ball out.
- **A cup holding a ball is carried gently**: ≤ 0.9 g down (or the ball floats), ≤ 0.85 g sideways (a 45° wall holds
  1 g), from the moment a ball is inside it, not only once it has settled.
- **Two planes, 8 cm apart in depth.** Mirror arcs in one plane meet where they cross near the catching hand; the
  right hand's throws fly at x = 0.46, the left's at 0.54 (a ball plus a cup's mouth: 7.9 cm).
- **The timing is a juggler's**: throw when the ball coming to this hand is near the top of its arc (`back_s` =
  0.25 s before it lands: the hand's time to brake and get back), else when ready; with nothing in the air, take
  turns. A fixed beat clock drifted until a hand held a ball when the next arrived. The feeder's ball (0.35 s fall)
  goes in when the left hand is ready to throw and nothing else is coming to it.
- **IG's rounds are 10 ms and a command takes no simulated time** (`chunk_ms: 10`, `latency_ms: 0`): at 40 ms a round,
  or with the 15-30 ms of rendering counted as the machine's latency, the paused agent was already too slow; idle is
  `wait(0)` (a sleep would run the world ahead of the simulated time).

Oracle, stepped by hand, seeds 0-7 per task (done = every catch, no drop):

| think | juggle_two | juggle_three | juggle_three_fast |
|---|---|---|---|
| 0 | 8/8 | 8/8 | 7/8 |
| 0.02 s | 6/8 | 5/8 | 3/8 |
| 0.05 s | 0/8 | 0/8 | 0/8 |
| 0.1 s | 0/8 | 0/8 | 0/8 |
| 0.3 s | 8/8 | 0/8 | 0/8 |

Seeds 8-15 with the world paused: 8/8, 7/8, 7/8. Through IG (lockstep, seed 0, paused): all three done. A cascade
is unforgiving: 50 ms a decision already breaks it. Two balls at 0.3 s are an artefact worth knowing: so late, the
policy falls into a slow exchange (throw, throw, both caught, pause) that does not need timing, and 12 catches come
anyway; three balls cannot be slowed down that way.

#### On a Unitree G1, seeing only through its head camera (2026-12-21)

**Body** (`robot="g1"`, now the default; `IG_G1_DIR` = MuJoCo Menagerie's `unitree_g1`, BSD-3): base, legs and waist
fixed, arms kinematic within the G1's own joint speeds (14.3 / 15.3 rad/s; the Pandas needed 3.5x theirs), a funnel
cup on a 3.5 cm stem on each hand (lower, balls landed on the wrist links). The throw planes sit close to the body
(x 0.23 / 0.31: an upright cup reaches ~3.5 m/s there, 2.5 at 0.35), each arm's rest posture the fastest-throwing of
200 IK solutions at its throw point (a linear program over joint speeds). IK lessons: the damped null-space pull
leaked ~1 cm into the cup's place far from rest (now the exact null space), and holding a fixed cup heading fought far
reaches (now: resist turning from the last step's heading).

**What the robot knows of the balls (`perception`).** A first version read the simulator: the readout gave every
ball's exact position and velocity, who threw it and whether it had settled, and "primitives" `catch(hand)` /
`toss(hand, when="top")` planned from the same state. Neither is a G1's: the Unitree SDK gives its arms joint commands
(`rt/arm_sdk`) and preset motions (`G1ArmActionClient`), nothing that catches, and a robot knows a ball only from its
sensors. Results from that version (oracle tables with "primitives", every Qwen4 run below) are privileged, not a
robot's. Now:

- `perception="camera"` (default): `cua/adapters/juggle_eyes.py` renders the head RealSense D435i as mounted (47.6°
  down) — colour 424x240 at 60 fps over its 69°x42°, depth aligned to it with the D400 RMS error (z²·0.08/(f·50 mm)),
  each frame reaching the robot 50 ms late (≥ 1 frame from the camera; ~100 ms measured end to end for aligned
  1280x720) — finds each ball by colour, its centre from the blob and its depth (blobs partly hidden by a rim or a hand
  say which cup, not where), and fits a ballistic path to the hand's own throw (its cup's velocity at the release,
  from its joints) and what it sees. The camera sees a ball only for ~0.04 s after a throw and ~0.05 s before the
  catch (the arcs go above the head), so a flight is mostly predicted: 2-4 cm off at the catch. The catch count in the
  readout is the robot's own (one behind at the end: latency). A test checks the tracker and the skills never read the
  simulator's balls. Not modelled: rolling-shutter skew and motion blur.
- `perception="truth"`: the simulator's state, kept as an upper bound.
- `skills=True`: `catch(hand)` and `toss(hand, when="top")` as skills of our own on that tracker (documented as such,
  not as SDK primitives). The cup carries gently (≤ 0.9 g down) while the robot believes it holds a ball and from the
  predicted arrival for 0.15 s (it cannot feel the ball land); the throw's brake ends when the cup stops (no longer when
  the simulator says the ball cleared the rim); a toss is refused only for what the arm knows (moving, throwing).
- The agent's picture is the D435i's colour image (640x360); the wide 112° "ego" camera is gone (not stock hardware).

Oracle on the G1, seeds 0-7, the world paused (no delay per decision):

| perception | how | two | three | three fast |
|---|---|---|---|---|
| truth | moves | 8/8 | 6/8 | 6/8 |
| truth | skills | 8/8 | 8/8 | 8/8 |
| camera, 17 ms | moves | 8/8 | 6/8 | 7/8 |
| camera, 50 ms | moves | 8/8 | 7/8 | 5/8 |
| camera, 100 ms | moves | 8/8 | 1/8 | 1/8 |
| camera, 17 ms | skills | 8/8 | 8/8 | 8/8 |
| camera, 50 ms | skills | 8/8 | 7/8 | 5/8 |
| camera, 100 ms | skills | 8/8 | 5/8 | 1/8 |

**A wider view (`view="tripod"`).** The head camera cannot be widened honestly: to see the hands (~50° below
the camera) and the tops of the arcs (~50° above, they rise past the head) it would need ~100° of vertical field, and
the G1 has no neck to aim it. So the robot can instead see through a RealSense D455 on a tripod (1.7 m high, 1.4 m in
front, off to the right; global-shutter colour 640x360 at 90 fps, 90°x59.7°, baseline 95 mm): every arc, both hands
and the feeder ≥ 11° inside its frame, 1.2-1.6 m away; the tracker sees whole flights (< 2 cm off). Same G1 arms (the
Pandas would need 3.5x their joint speed). Oracle, seeds 0-7:

| tripod, latency | how | two | three | three fast |
|---|---|---|---|---|
| 17 ms | moves | 7/8 | 8/8 | 6/8 |
| 50 ms | moves | 8/8 | 8/8 | 6/8 |
| 100 ms | moves | 8/8 | 3/8 | 1/8 |
| 17 ms | skills | 8/8 | 8/8 | 8/8 |
| 50 ms | skills | 8/8 | 7/8 | 6/8 |
| 100 ms | skills | 8/8 | 7/8 | 1/8 |

Videos (seed 1, three balls; 17 / 50 / 100 ms stacked): `runs/juggle_g1_latency/{head,tripod}_{skills,moves}_*.mp4`
(the head files without the prefix).

Camera (50 ms) with skills, simulated time per decision: 0.05 s 8/8, 7/8, 5/8; 0.1 s 8/8, 7/8, 2/8; 0.2 s 8/8, 3/8, 0/8;
0.3 s 8/8, 0/8, 0/8. Two balls with skills need no timing from the agent: a blind script that only re-arms both hands
on a timer does 8/8 (three balls: 4/8 with the feed at 1.5 s, 0/8 at 1.0 s) — so two balls with skills test
nothing; three balls do (the feed's moment, both hands busy).

Older oracle runs (truth readout, before the brake and carry changes), per decision: moves 0.02 s 8/8, 2/8, 1/8;
0.05 s 0 everywhere.

**Qwen4-35B-A3B** (thinking, `cua_juggle_vlm`, prompts in `examples/prompts/juggle/`, `agent.rules="@file"`) — all on
the privileged readout and, on the G1, the wide camera; to be redone on `perception="camera"`. Moving the cups itself,
it never completed a run (Panda: best prompt 0-9 catches; G1, any charged time per round 0-3). With the privileged
primitives, juggle_two completed 7/10 at 0-300 ms per round and 0/2 at its real round time; juggle_three 0/2. What it
output: `catch` for both hands, then `toss(right, top)`, `toss(left, top)`, `wait(500)` over and over — no coordinates,
the same thing the blind timer does.

**Qwen4 on the tripod camera, three balls (job 9736653, 18 min, 0.3 GPU-h; 4 seeds per cell;
`skills_strategy.txt`; runs in `runs/juggle_q4_tripod/`).** Next to the rule policy on the same camera and skills
(8 seeds), simulated time per decision:

| per decision | rule policy | Qwen4 (thinking) | Qwen4 catches |
|---|---|---|---|
| 0 (world waits) | 7/8 | 0/4 | 4, 1, 1, 0 |
| 50 ms | 8/8 | 0/4 | 3, 2, 0, 2 |
| 100 ms | 8/8 | 0/4 | 1, 3, 2, 1 |
| 200 ms | 2/8 | 0/4 | 3, 0, 0, 0 |
| 300 ms | 0/8 | 0/4 | 1, 0, 0, 1 |
| real (thinking, ~2-5 s a round) | 0/8 at 1 s and 3 s | 0/4 | 0 |
| real, no thinking (~1 s a round) | - | 0/4 | 0 |
| moving the hands itself, world waits | - | 0/4 | 0 |

Up to 100 ms the rule policy juggles and Qwen4 does not: its own decisions break the pattern. It calls `wait(300-600)`
between arming the two hands, so a ball lands on a cup still holding one; and it feeds the third ball right at the
start, before two are going. Its best run got all three balls up (4 catches) and then stopped re-arming. From 200-300 ms
on, even the rule policy fails: there the limit is the time per decision. At its real speed both fail before the
first exchange.

**At a fixed rate, no `wait` (job 9738077, 17 min, 0.28 GPU-h; `agent.tick_ms=100`, `skills_tick.txt`; runs in
`runs/juggle_q4_tick/`).** The agent is no longer offered `wait`: every 100 ms of simulated time the harness looks
(`wait(0)`) and wakes it with the readout and picture; it acts or replies `SILENT` (``ScreenToolAgent(tick_ms=...)``).
Each decision still costs `llm_ms` (so a tick comes every max(100 ms, `llm_ms`)). Three balls, 4 seeds:

| per decision | completed | catches | real ms per tick (median) |
|---|---|---|---|
| 0 (world waits) | 1/4 | 17, 3, 2, 1 | 2641 |
| 50 ms | 1/4 | 1, 1, 3, 16 | 2101 |
| 100 ms | 1/4 | 19, 4, 1, 3 | 2249 |
| 200 ms | 0/4 | 8, 4, 2, 3 | 3395 |
| 300 ms | 0/4 | 4, 0, 3, 0 | 3324 |
| real, thinking | 0/4 | 0, 0, 0, 0 | 1241 |
| real, no thinking | 0/4 | 0, 0, 1, 0 | 721 |

Qwen4's first three-ball cascades (15+ catches, seed 0 at 0 and 100 ms; 16 at 50 ms just short of done). Woken at a
fixed rate it re-arms each hand in time; what still breaks the other runs is the feed (often the third ball in the
first 0.2-0.5 s, onto the left hand as a ball comes to it) and `move_hand` on a hand that catches on its own (which
switches its catch skill off). At 200-300 ms it fails as the rule policy does; at its real speed (0.7-1.2 s a look)
it never gets the first exchange done.

**How long may a time chunk be? (IG data mode, job 9739830, 8 min, 0.13 GPU-h; runs in `runs/juggle_q4_chunk/`.)**
At the start of each chunk the world is paused and the model reasons as long as it needs; its calls take effect at
once (`llm_ms=0`); then the world runs one chunk (`tick_ms` = the chunk). Three balls, tripod, skills; the rule policy
in the same chunks (every call due made at once), 8 seeds, next to Qwen4 (thinking, `skills_tick.txt`), 4 seeds (100 ms:
8, with job 9738077's identical cell):

| chunk | rule policy | Qwen4 | Qwen4 catches |
|---|---|---|---|
| 50 ms | 8/8 | 1/4 | 16, 3, 3, 2 |
| 100 ms | 8/8 | 3/8 | 19, 17, 17, 3, 3, 2, 1, 1 |
| 200 ms | 8/8 | 1/4 | 16, 8, 3, 1 |
| 300 ms | 8/8 | 0/4 | 4, 3, 1, 0 |
| 350 ms | 8/8 | - | - |
| 400 ms | 6/8 | 0/4 | 5, 1, 1, 0 |
| 450 ms | 0/8 | - | - |
| 500 ms | 0/8 | - | - |

So the task can be done in chunks of up to ~0.35 s (a ball's time in a hand); Qwen4 does it at 50-200 ms in 1 of 4
(3 of 8 at 100 ms), never at 300-400 ms where the rule policy still does. Its runs end on its own decisions: the third
ball fed while a ball is coming to the left hand (onto a full cup), or a hand not re-armed after its catch (at 300 ms
one look later is already too late).

**B: no skills, the model works out the catches itself (2026-12-22).** With `skills=False` the readout gives each
ball's position and velocity (the tracker's estimate), not where it comes down: the agent solves the flight itself and
sends `move_hand`. Woken at a fixed rate, it cannot time a toss or a carry to the frame from its looks alone, so
`toss`, `move_hand` and `feed` take `at` (seconds on the readout's clock): the robot's controller does the command on
that frame (a command queue on a real-time controller, not a skill; the readout lists what is set, a new call of the
same kind for the same hand replaces it). The model can also be given a `python` tool (`tool/cua` `python: {ms: 0}`,
`cua/calc.py`: a fresh `python -I` with a time limit; not a security sandbox), whose answer wakes it at once
(`agent.tick_wakes: [python]`) — 10 ms later, the env's step. Prompts: `moves_tick.txt` (mental arithmetic, the
landing formula and a worked example given) and `moves_tick_python.txt`.

Can it be done at all? The rule policy without skills, in the same chunks (`_policy_moves`, tripod, 8 seeds); acting
only at its looks, or planning ahead with `at` (`memo["timed"]`: the carry set for 0.06 s after the ball is due, the
toss for 0.35 s before the next ball to that hand lands, the left toss with the feed):

| chunk | two balls, at looks | two balls, `at` | three balls, at looks | three balls, `at` |
|---|---|---|---|---|
| 20 ms | 8/8 | - | 7/8 | - |
| 50 ms | 8/8 | 8/8 | 6/8 | 8/8 |
| 100 ms | 8/8 | 8/8 | 3/8 | 6/8 |
| 150 ms | 8/8 | 6/8 | 0/8 | 1/8 |
| 200 ms | 0/8 | 7/8 | 0/8 | 2/8 |
| 300 ms | - | 8/8 | - | 0/8 |

("At looks" with each toss at the look nearest its moment; before that fix, tossing at the first look past it, two
balls failed from 80 ms and three from 60 ms.) So without skills three balls can be done in chunks of up to ~0.1 s
(vs ~0.35 s with them): a ball's ~0.3 s in a hand is catch, carry, settle and toss, and between looks only what was
set beforehand happens. Two balls, planned ahead, up to 0.3 s.

A toss is refused away from the hand's throw point (`THROW_TOL` 2.5 cm): from the catch point the stroke threw the ball
~1.5 m sideways, out of every cup's reach. Qwen4's first B run (job 9772455, cancelled after 9 min, 0.15 GPU-h) tossed
from where the hands start in nearly every episode and lost the first ball, and read `at` as a delay; the prompts now
say both. Its python arithmetic was right (the landing formula in code, each look). The second (job 9773912, cancelled
after 7 min) threw from the throw points but sent the left cup, still holding its ball, under the incoming one: the
prompt's "send the cup under it at once" read as overriding "toss it first"; it now says a cup holds one ball and only
an empty hand goes under one.

Not yet: the caller saying "now!" at the release (a sound cue), and a moving thrower.

## A real-time game: `atari` (2026-12-21)

Atari shooters on the Arcade Learning Environment (`cua/adapters/atari.py`, bundles `cua_atari`, `cua_atari_vlm`):
Space Invaders, Demon Attack, Galaxian. The caller asks for N points, N hits, or N seconds without losing a ship (N is
a slot: misspoke works). The agent holds a joystick: `joystick(move, fire)` is held until the next call (fire held =
autofire, pressed/released every 4 frames — a held button fires once in some games), `wait(ms)`. It sees the console
picture scaled 3× (480×630) and a readout: score, hits, ships lost, the ship's x and each enemy column's (x, lowest y),
from a per-game colour tracker over the last two frames (Space Invaders' sprites flicker). The clock is `catch`'s
`_Machine`: the emulator is stepped lazily to the machine clock at 60 Hz, so lockstep is exact (first call:
`max_ahead_ms` 7).

- `ale-py` is GPL-2.0 and ships the ROMs: **not** a dependency or an extra; the user installs it (THIRD_PARTY.md).
- Galaxian's lives counter drops 4 → 3 a second in (the first ship comes out of the reserve): frames before
  `start_f` are not counted as a ship lost.
- The machine ends the task (`Obs.ended`) on game over, on a ship lost in a survive task, or when the goal is met.
- The reactive policy (aim under the nearest enemy column, autofire; in survive, keep away from it) is a plumbing
  baseline only: it does not dodge shots, so think time barely hurts it (by hand, seeds 0–3, think 0 / 1 / 3 s:
  Space Invaders 150 points 0/4, 4/4, 4/4; Galaxian 30 s alive 0/4, 0/4, 4/4). The clock effect has to be measured
  with a model (`cua_atari_vlm`, `agent.llm_ms` 0 vs "measured").
- Seeds only vary the idle frames before the start (0–29): the emulator is deterministic and sticky actions are off,
  so seeds of one task are close.

## A co-op game with the caller: `overcooked` (2026-12-21)

Cooking onion soups with the caller in Overcooked (`overcooked_ai`, MIT, Carroll et al. 2019;
`cua/adapters/overcooked.py`, bundles `cua_overcooked`, `cua_overcooked_vlm`, extra `overcooked`). The caller plays the
green chef and splits the work in the request ("I'll put the onions in the pots; you grab dishes and serve"); the
agent is the blue chef. The green chef is a script that does its half and nothing else, so nothing is served unless
the agent listens to the split and does the other half; N soups within a minute (N is a slot). This is the first CUA
task where the caller is *in* the world with the agent, not only watching it.

- Actions: `go_to(target, interact)` (onion, dish, pot, serve, counter, or a cell "x,y"; BFS around the other chef,
  one cell a step, then uses the station on arrival), `interact()`, `move(direction)`, `wait(ms)`. Readout: both chefs,
  what they hold, each pot (onions / cooking, s left / ready), counters, stations; picture: overcooked_ai's renderer.
- Rate 7.5 steps/s: the overcooked-demo server's AI partners act every 4 ticks at `MAX_FPS` 30
  (github.com/HumanCompatibleAI/overcooked-demo, `server/config.json`, `server/game.py`). A soup cooks 20 steps
  (2.7 s).
- PyPI `overcooked-ai` 1.1.0 has no `old_dynamics`: a full pot waits for a chef to start it by hand. The adapter starts
  a full pot itself after each step (the original dynamics).
- Narrow kitchens deadlock: one cell serves the pot in Cramped Room. The green chef with nothing to do steps off the
  blue chef's path (`_make_way`); the reactive policy steps away from a partner who is carrying. A model has to
  learn this, and the caller saying "move, I need the pot" is natural duplex content (not implemented yet).
- Reactive baseline, stepped by hand, seed 0, 2 soups, think 0 / 1 / 3 s, time to done: Cramped Room serve 10.4 /
  13.7 / 26.1 s, cook 10.5 / 22.9 / 55.9 s; Asymmetric Advantages serve 13.5 / 15.5 / 26.7, cook 6.8 / 20.3 / 41.7;
  Coordination Ring serve 14.3 / 17.9 / 28.1, cook 23.6 / 27.5 / 48.3. So, unlike `atari`, thinking time shows
  directly in the result: at ~3 s a decision the cook role is at the edge of the minute.
- Next: the green chef talking during the game (asking for a hand, warning that a soup is ready), a role swap as a
  staged request, `forced_coordination` (handing items across the counter).

## A pixel shooter: `tyrian` (OpenTyrian, 2026-12-20/21)

Tyrian (1995, vertical-scrolling, pixel art) through OpenTyrian, patched to be stepped one frame at a time over pipes
(`patches/opentyrian-stepio`, GPL, outside the package; build steps in its README; freeware Tyrian 2.1 data fetched by
OpenTyrian's `get_data.sh`). Arcade mode straight in (no title, no shop), seeded, exact pause; state JSON (ship,
enemies, enemy shots, boss bars) and the 320×200 screen. Adapter `cua/adapters/tyrian.py`: `stick(move, fire)`
(held until the next call), `wait()`, picture 2× (640×400), readout of score / armor / shield / spare ships, the ship, the enemy shots within
160 px (direction, speed) and the nearest enemies. Bundles `cua_tyrian` (reactive baseline), `cua_tyrian_vlm`
(Qwen4-35B-A3B as agent with thinking, and as the caller with thinking off). Since r8 the agent decides once per
200 ms of game time (`llm_ms: 0`: the game frozen while it thinks); since r17 (on main) by screen_tool's fixed rate,
`tick_ms: 200` (`tick_tool: wait`: the harness looks, the agent sticks or replies SILENT, which also keeps it quiet
after a tip), r8–r16 by `controlled.chunk_ms: 200`. It keeps flying while the caller talks (`act_while_listening`).
The caller is a player watching (`TyrianEnv.caller_style`, `turns: tick`, `eyes: screen`): once a second it looks and
may shout a short call ("Get the power-up!", "Right, right!"); the agent is told to follow such tips without answering
them. How often the caller talks is its prompt's alone since r17 (at least 8 s after its last line, about five to
eight calls in 90 s; the tick's state says how long ago its last line ended); r9–r16 had a 2.5 s gap in code
(`tick_gap_ms`, removed).

Isambard (u6aef): SDL2 2.32.10 built headless (dummy video/audio only) in a CPU job; code `~/cua/ig_tyrian`, game
`~/cua/tyrian/opentyrian`, job `~/cua/tyrian/tyrian_q4.sbatch` (TAG, RUN_ARGS) with a logging proxy in front of vLLM
(`~/cua/tyrian/logproxy.py`: every call's text, reasoning and tool calls, images dropped). Seven rounds, data mode,
≈ 0.8 GPU-h in all. What each round found and fixed:

| Round | Result | Fix |
|---|---|---|
| r1 | survive pass, but 704 stick changes in 40 s: a stick took no game time, so a paused model changed direction every frame (the ship jittered) | `stick` holds for `ms` (default 250) before the next look |
| r2 | moves at a human cadence; flies up into the formations | logging proxy to read the reasoning |
| r3 | score 2/2, survive 1/2; the caller said "it stopped at 750": the score slot's smaller alternative (n/2) is met on the way up, and CheckEyes took it for a slip | only larger alternatives for counters (score, time) |
| r4 | "750" gone; the model called a run over at armor 0 (in Tyrian the ship still flies at 0; arcade lives are the front gun's power) | readout: spare ships; instructions: gun fires up, armor 0 still flies, lives |
| r5–r6 | score 2/3 and 2/3; the model narrates spare ships correctly; survive timing off: the game runs while the caller asks (~6 s) | survive counted from the agent's first stick; readout "flown X s" |
| r7 | survive 2/3 (the model's "45 s done" now agrees with the checker), score 0/3 (shot down twice; one claimed 1665 when the readout never passed 1395 — the caller caught it from the checker) | — |
| r8 | (with the 200 ms chunk and the tick caller) every caller tick but the first few was a 400: its look memory held more pictures than vLLM's `--limit-mm-per-prompt` 4 | limit 12 in the job |
| r8b | decisions every 200 ms (median); but the caller spoke on most ticks (45–49 lines in 90 s) and the agent started no round while it talked (gaps up to 13 s) | `act_while_listening` (rounds go on, nothing said over the caller); caller style: at most a call every 3–4 s |
| r9 | p90 gap 200 ms; tips followed (≈ 26/33 within 0.6 s); one caller still shouted every second (62 lines) | `tick_gap_ms` 2500 in code (removed in r17: the pace is the prompt's) |
| r10 | callers 6–29 lines; 21/23 direction tips followed; survive met at 51.6 s then scored a failure (hit at 58.8 s); a goodbye never hung up (no `bye_ms`); the machine's `ended` never reached the caller with nobody acting | survive met = N s flown before the first failure; `recheck_ms` 1000 also re-reads `ended`; `bye_ms` 1500 |
| r11 | survive 2/3 ending right; one agent narrated every move (48 lines) | "never narrate your flying" |
| r12 | agent 0–4 lines a call; "we're at 45" said 45 s into the call (39 s flown): the readout's `t =` read as the task's time | readout "Call time"; "flown … (a time the caller asked for counts this)" |
| r13–r14 | after a game over the call ran on to 90 s: the process had exited, a look at it broke the screen, and a frozen picture was never sent again with `ended` | `png()` keeps the last picture once over; `ToolWorld` sends a frame when `ended` flips on an unchanged picture |
| r15 | game over → hung up ≈ 2 s later; score met → caller ends; still a caller "that's 45 seconds, bye" 39 s after asking | tick state "you finished your first request N s ago"; `CUAEnv.unseen` (survive: no clock on screen): no goodbye without the assistant's word in the last 8 s |
| r16 | 0/6, all real failures (armor below half ≈ 30 s ×3, shot down ×2, 1084 points at 90 s); every call ended ≈ 2 s after; 16/18 tips followed | — |
| r17 | on main: `tick_ms: 200` (ticks exactly 200 ms apart, median and p90), the caller's pace by prompt alone: 2–6 calls after the request (was 5–20), gaps mostly ≥ 9 s (two at ≈ 2 s); calls are now mostly "Watch out!" / "Shoot the big one!", few directions; agent 1 line a call; survive 2/3, score 0/3 (shot down at 1080–1385 ×3); one caller shouted "Armor's low!" at full armor (the agent corrected it) | — |

Agent rounds: median 0.7–0.9 s, ~130–170 output tokens (thinking is short on these turns); the clock never ran
ahead (max 1 ms). r8–r16 ≈ 1.5 GPU-h (ten jobs of 4–11 min), r17 0.17 GPU-h (10 min). Success over r11–r16 is the model's flying (survive
≈ 1/3, score ≈ 1/3), not the plumbing. Open: the agent's words are still sometimes cut by its next round or by a tip
(several "Th…", "Mov…" fragments); `clear` (~270 s of game) not yet run with a model; eval mode (measured thinking
time) not yet run.

## Gotchas

- AndroidWorld on macOS arm64: the AVD has no hardware keys, so AndroidWorld's `monkey` launches fail (exit 251)
  until `--pct-syskeys 0` is added (patched in the checkout); conda's sqlite lacked FTS4 (Joplin setup) — update
  `libsqlite` from conda-forge; VLC's APK has no arm64 build (VLC tasks unavailable).
- OSWorld ARM VM on Isambard: podman's storage on the network filesystem cannot lchown; build the qemu sandbox
  with `apptainer build --fakeroot --sandbox` in local `/tmp` and copy it; alpine splits qemu device modules
  (`qemu-hw-display-virtio-gpu-pci`). `/dev/kvm` is world-writable on login and compute nodes.
- OSWorld's evaluator `postconfig` saves files and switches windows: the in-call checks skip it; the final check
  (`check(final=True)`, via `CUABackend.finish`) runs it.
- A number inside a date, time or path is not a slot (`2023` in `2023-10-30`); misspoken numbers follow speech
  slips (fifty / fifteen, five hundred / five thousand), not ±1 where avoidable.

## First live calls (2026-12-17, Qwen3.8-27B with vision as agent and caller, text voices)

Stack job 9494942 (1 GH200, 1 h 23 min ≈ 1.4 GPU-h): the LLM on the node; OSWorld calls on the node; AndroidWorld
calls on the Mac through an ssh tunnel (a 366 KB screenshot round trip ≈ 3 s).

| Call | What happened |
|---|---|
| AW ContactsAddContact, as written | done in 10 actions, checker pass, caller thanks and hangs up |
| AW ContactsAddContact, withheld name | agent asked "what name should I use?", caller gave it, checker pass |
| AW SimpleSmsSend, withheld number | agent asked for the number, sent, checker pass |
| AW ContactsAddContact, misspoken number | the slip showed on the device (checker) → caller cut in 900 ms later; the agent could not edit the contact (loops in the edit menu): fail |
| AW contact + timer, misspoken name | the caller corrected from the screen; agent stuck in dialogs: fail |
| AW contact + timer, staged | contact done → caller asked for the timer 1.5 s after it showed; timer failed |
| OSWorld VS Code line length (none / misspoke / withheld) | the agent never got the setting written (Qwen3.8-27B on OSWorld): fail; nothing wrong ever showed, so no corrections |

### Real-time clock calls (2026-12-17, job 9509202: 1 GH200, 1 h 25 min ≈ 1.4 GPU-h; no TTS)

`--clock realtime` (now `eval`; these runs predate the busy window and charged no time for a `SILENT` glance). Agent rounds took median 3.5–4.9 s (AndroidWorld, through the ssh tunnel; the first round of a
call up to ~22 s) and 2.1–2.7 s (OSWorld, on the node).

| Call | Result |
|---|---|
| AW ContactsAddContact, as written / withheld name | pass in 7 / 8 actions; withheld: the agent asked |
| AW ContactsAddContact, misspoken number | the caller corrected from the screen, then **took it back** 5 s later ("looks correct now"): caller bug, open; fail |
| AW SimpleSmsSend, as written / withheld number | pass in 13 / 7 actions; withheld: the agent asked |
| AW SimpleSmsSend, misspoken number | the agent worked silent for 70 s (the caller: "Are you still there?" ×4), sent to the wrong number, the caller noticed after (too late), the agent re-sent to the right one: checker pass; the caller later repeated its own earlier lines (open) |
| AW contact → timer, staged | pass in 18 actions |
| OSWorld VS Code line length: as written / misspoken / withheld | fail / fail / **pass** (the agent asked "what number?", the caller said "Fifty." — scored "asked no" until `_said` learned number words; the caller said goodbye while the field still showed 80, the agent stopped it and finished through settings.json) |

Machine clock: OSWorld's VM never ran ahead (max `ahead_ms` −1.8 s: lockstep waited for it every time).
AndroidWorld's emulator (not paused) ran 24–31 s ahead on the contact calls, mostly from the start of the call (not
yet explained: `evaluate()["clock"]["actions"]` now keeps per-action timing to find it), and up to 210 s on the SMS
calls, from AndroidWorld's SMS checker sleeping 5 s per check (now skipped during the call). Fixes from the failed
first two batches: the screen after an action is taken once the UI settles (the agent's element numbers were stale
when its next action landed: the plain contact task failed after 60–75 misclicks); all the checks after an action
share one read of the device (`CUAEnv.check_all`: 4.7 s → 1.0 s on contacts); a checker's error counts as 0 instead
of ending the call; gRPC's fork log lines in adb output (run the adapter with `GRPC_VERBOSITY=ERROR`).

Fixed after these runs: a held-back value was worded by the benchmark's own template as "None" (now always the
vague phrase); `asked` counted a correction as an answer (now: an agent question before the value is given); the
caller LLM corrected its own misspoken first turn from its message history without seeing anything (seven times on
SimpleSmsSend) — `CUASource` now shows it the first turn as it meant it, so it notices only from the screen or when
the agent reads the value back.

Not yet: voices (TTS failed to share the GPU with the vision LLM at 0.72 utilisation; put TTS on its own GPU), the
WorkArena adapter (needs a ServiceNow developer instance), hand-made slots for composite values (AndroidWorld calendar
dates are year/month/day params; OSWorld gold-file tasks), and a stronger agent for meaningful success rates.
