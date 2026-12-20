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
| `tyrian` | subprocess, patched OpenTyrian over pipes (pausable: exact, 34.8 frames/s) | 3 (score / survive / clear) | none; misspoke: score, survive | tests (`tests/test_tyrian.py`, 5) incl. a call; Qwen4 runs on Isambard, see below |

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

Not yet: a vision LLM in the loop (`agent/screen_tool` on the head camera, `llm_ms` 0 vs measured; text readout and
pixels only), the caller saying "now!" at the release (a sound cue), and a moving thrower.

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
enemies, enemy shots, boss bars) and the 320×200 screen. Adapter `cua/adapters/tyrian.py`: `stick(move, fire, ms)`,
`wait(ms)`, picture 2× (640×400), readout of score / armor / shield / spare ships, the ship, the enemy shots within
160 px (direction, speed) and the nearest enemies. Bundles `cua_tyrian` (reactive baseline), `cua_tyrian_vlm`
(Qwen4-35B-A3B as agent with thinking, and as the caller with thinking off, eyes: check).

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

Agent rounds: median 0.7–0.9 s, ~130–170 output tokens (thinking is short on these turns); the clock never ran
ahead (max 1 ms). Open: after game over the caller keeps talking until `max_ms` (end_on_ended does not hang up while
both are talking); the caller nudges "you there?" because the agent works silently for 20 s (its RULES); `clear`
(~270 s of game) not yet run with a model; eval mode (measured thinking time) not yet run.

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
