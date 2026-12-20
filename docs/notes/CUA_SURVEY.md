# CUA benchmarks as duplex voice benchmarks — survey (2026-12-17)

Question: which computer-use agent (CUA) benchmarks can InteractionGym import so that a caller *speaks* the task on a
full-duplex call while the agent operates a shared screen (`integrations.cobrowse`)? What makes a benchmark convert
well: a **state checker** that can be run mid-episode (the caller's "eyes" must be decided by world state, never by an
LLM), **parameter slots** in the instruction (misspoke / staged / withheld variants), **call-length tasks** (minutes,
not hours), and an environment we can host (Isambard u6aef = aarch64, `/dev/kvm` usable, rootless podman arm64, no
amd64 emulation; Mac M4 = arm64, no docker).

Licences and some counts below are from abstracts/READMEs found by web search; "?" = not checked yet.

## Closest prior work (voice + GUI)

| Work | What it does | Gap left for IG |
|---|---|---|
| **DuplexWorld-Omni** (2612.14354, Dec 2026, code MIT) | 360 three-stage live full-duplex tasks in 5 worlds; **Computer Use world = 134 tasks adapted from OSWorld**, chained into 3 spoken stages, on an OSWorld-style Ubuntu VM; agent sees the screen only as video; cues = notification banners, user pointer, change of mind, side talk; user barges in when an auxiliary **LLM flags a mistake**; checker = end state > tool log > transcript > LLM judge. Best CU p_task@1 46.1 (cascade / text+vision); open duplex models ≈ 0 (DuplexOmni 0.2, Gander 0.0). | Clean ElevenLabs TTS user, English only, single speaker (their stated limitations); mistakes flagged by LLM, not world state; no user hands on screen (handoff); only OSWorld; evaluation harness, not an RL env. |
| Talk2Agent (2609.38867) | Human-spoken OSWorld + WildClawBench tasks through ASR / audio LLM front ends to a fixed text agent | Half-duplex, one instruction, no interaction during execution |
| τ-Voice (2603.13686), FDB-v3 (2604.04847), Duopra (2611.25773), Joi-Bench-Task (2611.12118) | Full-duplex voice + API tools | No GUI |
| UITron-Speech (2506.11127) | GUI agent taking speech instructions | Offline, no duplex |

## Text CUA benchmarks with a user in the loop (closest to duplex already)

| Benchmark | Platform / size | User interaction | Fit |
|---|---|---|---|
| **MobileWorld** (2512.19432) | Android, 201 tasks / 20 apps | 22.4 % tasks need `ask_user` (missing info); 19.9 % MCP | High: withheld slots already annotated |
| **AmbiBench** (2602.11750, EMNLP'26) | Android, 240 tasks / 25 apps | 4 clarity levels (detailed → ambiguous); LLM user simulator keeps the hidden info | High; judge is MLLM (MUSE) → need state checks |
| **KnowU-Bench** (2604.08455) | Android, 42 general + 86 personalised + 64 proactive | User simulator; consent negotiation, post-rejection restraint | Medium-high (proactive offers by voice) |
| **DeskCraft** (2606.03103, EMNLP'26) | Desktop creative/engineering apps, 538 tasks | Deterministic phase triggers: agent clarification, **user interruption**, requirement change, post-completion feedback | High conceptually (interruptions → spoken barge-ins); heavy pro apps, infra ? |
| MemU-Bench (2611.00191) | Mobile, 118 vague tasks | Missing context from user history | Medium |
| AppWorld-UL (2607.20536) | API apps (not GUI), 516 tasks | Diverse agent–user interactions | Tool, not CUA |

## Web (browser only — easiest to host)

| Benchmark | Size | Hosting | Checker | Fit |
|---|---|---|---|---|
| **WorkArena / WorkArena++** (BrowserGym, Apache-2.0) | 33 / 682 | ServiceNow developer instance (cloud) + local Chromium → **Isambard OK** | Programmatic, per task | **High, zero agent-side work** (BrowserGym backend exists) |
| OpenApps (FAIR, CC BY-NC) / AutoWebWorld (MIT) | 105 composite / 29 sites | Already in IG | State | Done (cobrowse); tier-1 AWW uncommitted |
| **WebHarbor** (2611.03634, Nov 2026) | 153 site mirrors, 3,518 tasks | Docker (~20 GB, SQLite-backed, fast reset); arm64 build ? | ? | High if it builds on arm64 |
| **CUA-Gym-Hub** (2605.25624, xlang) | 94 mock web apps + 16 desktop apps; synthesised tasks with reward functions | ? | Generated reward fns | High for training scale |
| REAL (2504.11543, AGI Inc) | 11 deterministic site clones, 112 tasks | Hosted clones (agisdk) | State checks + LLM rubric for info tasks | Medium-high; licence ? |
| WebArena / -Verified (+Hard 137) / VisualWebArena | 812 / 137 / 910 | amd64 docker → **not on Isambard**; needs x86 host | Program + string match | Medium (hosting) |
| AssistantBench, WebVoyager, Odysseys, ClawBench | — | Live internet | LLM / answer match | Low (not reproducible) |
| WebForge (2604.10988), WebRetriever (2607.06118), SkillShift-Bench, StressWeb (2604.16385) | — | Generated / snapshots | — | Check later |

## Desktop

| Benchmark | Size | Hosting | Fit |
|---|---|---|---|
| **OSWorld / OSWorld-Verified** (Apache-2.0) | 369 | Ubuntu VM; **ARM image on HF** (Ubuntu-arm.zip) → qemu+KVM on Isambard, custom provider | High; also lets us compare with DuplexWorld-Omni |
| CUA-Lite (2610.26071, Berkeley) | Lite.OSWorld 369, ScaleCUA 20k, CUAGym 10.9k, CUAWorld 2.5k | VM-free docker desktops (likely amd64) | Medium (arch) |
| OSWorld 2.0 (2606.29537) | 108 tasks, human median 1.6 h | 31 self-hosted web envs + apps | Low (too long for a call); checkpoints useful |
| WindowsAgentArena / V2 | 154 / 141 | Windows VM (x86) | Low on our hosts |
| macOSWorld (2506.04135) | 202 tasks, 30 apps, **5 languages incl. Chinese** | macOS (AWS mac); Mac-local VM possible | Medium (multilingual!) |
| MacArena (2606.06560), WindowsWorld (2604.27776), OS-MAP (2507.19132, 416), OS-Marathon (2601.20650), WeaveBench (2606.09426, 114 hybrid GUI+CLI), OpenComputer (2605.19769, 33 apps), Screen2Bench (2611.39246), OS-Harm (2506.14866, safety) | — | various | Later / specific angles (OS-Harm → confirmation before irreversible acts) |

## Mobile

| Benchmark | Size | Notes |
|---|---|---|
| **AndroidWorld** (Apache-2.0) | 116 parameterised tasks, state checks via adb | Slots built in; emulator on the Mac (arm64 images) now that disk is free; Isambard needs Cuttlefish (root setup) |
| MobileWorld, AmbiBench, KnowU-Bench | above | Built on AndroidWorld-style emulators |
| AndroidDaily (2605.27761) | 350 tasks / 94 closed-source apps | Real commercial apps — licence/hosting hard |
| SimuWoB (2605.25160) | 120 tasks, synthetic mobile apps | Possibly web-rendered → easy hosting ? |
| iOSWorld, ElderBench (2609.04850), ColorBench | — | ElderBench interesting for voice-first users |

## Real-time benchmarks (the world moves while the agent thinks; 2026-12-21)

Read from abstracts unless noted; none has a spoken user.

| Benchmark | What | Clock | Code |
|---|---|---|---|
| **LiveWorldBench** (2612.08593, Dec 2026) | ~17–40 tasks, three arenas: ops software (ZoneMinder, GNU Radio, OBS, QLC+, Node-RED, Grid2Op), games (0 A.D., Scorched3D, Blobby Volley 2, …), MuJoCo robots via operator consoles; screenshots in, mouse/keyboard out | gateway stamps every look and input on one clock; tempo ½×/1×/2× and a paused control; passes 22.9 → 12.2 → 7.6 → 0.3 % | repo 404 on 2026-12-21; most tasks private |
| Gym-Anything-RT (2610.37567) | 100 generated visual minigames, 6 real-time capabilities | real-time / slowed / paused | "released", no link |
| RealtimeBench ("The World Won't Wait", 2610.20665) | 180 tasks, 6 game types | runs during inference | none |
| ROAR (2610.24282, NeurIPS 2026) | multiplayer action shooter, co-op / versus | env and agents on separate threads, fixed steps | none |
| GameDojo (2611.30771) | 120 boss fights / 20 rebuilt games + 600 h trajectories | real-time | github.com/THUSI-Lab/GameDojo (paper CC BY-NC-ND) |
| OmniGameArena (2606.09826) | 12 UE5 games | latency-controlled real time | none |
| VideoGameBench (2505.18134) | 10 commercial 1990s games | real time + paused Lite | ROMs: licence problem |
| RUABench (2612.25287) | 73 dynamic manipulation setups, 4 robots | 4 timing modes, non-blocking | project page |
| RT-Safe (2610.09294) | urban navigation with traffic | real time vs static | none |
| ALE (Atari) | 100+ games, ROMs shipped in `ale-py` (GPL-2.0) | ours: lockstep | **adapter `atari`** |

**LiveWorldBench vs IG.** Theirs: evaluation only, a static `task.md`, screenshots → mouse/keyboard, wall clock with
tempo multipliers, a deterministic verifier on the world's log with invariants held over the whole episode, and a
task QA pipeline (oracle / negatives calibration, a red-team agent, a 1 % lucky-guess rule). Ours: a spoken caller
during the task (misspoke, withheld, staged, cuts in), speech + screen video in, tools + speech out, eval vs data
modes on a simulated clock, the benchmark's own checker against what the caller meant, and RL / data generation.
Overlap: "the world moves while it thinks" and our pause = their paused control — cite them; our claim is the live
spoken human during a live task. Worth borrowing: a tempo multiplier on lockstep (a sweep, not just paused vs live),
per-decision windows (correct / wrong / late / missed), invariants checked throughout, the task QA steps. Wrapping
their tasks waits on the code; their GUI apps would need arm64 builds for Isambard.

## Where IG can stand (vs DuplexWorld-Omni)

1. **Real user audio**: real first turn + cloned continuation, real rooms/noise/acoustics (they: clean TTS, admitted).
2. **Corrections decided by world state** (`cobrowse` eyes / benchmark evaluator on the slipped vs true task), not an LLM flagger.
3. **User hands on the shared screen** (handoff of passwords / 2FA), not just a pointer.
4. **Chinese and multilingual** (they are English only) — macOSWorld, Chinese apps.
5. **Many sources through one converter** (web / desktop / mobile), and an **RL environment** in simulated time, not only an eval harness.

## Suggested order

1. WorkArena(++) via BrowserGym on Isambard (no new backend) — prototype the generic task → spoken-caller converter
   (slots, staged, misspoke via evaluator, withheld + answer).
2. Interactive mobile sets (MobileWorld / AmbiBench / AndroidWorld) on the Mac emulator — they already annotate missing
   information, which maps to spoken clarification.
3. OSWorld ARM on Isambard KVM — comparability with DuplexWorld-Omni's CU world.
4. Scale: WebHarbor / CUA-Gym-Hub if they build on arm64.
