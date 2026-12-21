# World simulation: InteractionGym × Cosmos, voice-commanded robot (setting A)

Plan, 2026-10-27, branch `worldsim`. Status: design only, nothing implemented. It builds on the kernel + plugin
architecture now on `main` ([ARCHITECTURE.md](ARCHITECTURE.md)).

**Goal.** The first embodied task family. A user who is off camera talks to a robot. A full-duplex agent hears the
user, sees through the robot's head camera, and drives the robot through skills. The user watches the robot work
and interrupts, corrects or changes their mind while it moves. This is DESIGN §5 v2 ("robot tasks with 'corrected
mid-execution' are trainable"), with NVIDIA Cosmos as an optional neural renderer.

**In one line.** InteractionGym supplies the world's rules, its participants, the clock and the scoring. Cosmos
supplies what the world looks like and plugs in as one `backend` plugin. Neither our kernel nor their model changes.

Sources on Cosmos:
- the tech report "Interactive World Simulation with Cosmos for Physical AI" (NVIDIA, 2026-10-21, 74 pp,
  research.nvidia.com/labs/cosmos-lab/cosmos-simulation);
- the code in NVIDIA/cosmos-framework (OpenMDW-1.1), NVIDIA/flashdreams (Apache-2.0) and NVIDIA/cosmos;
- the HF collection nvidia/cosmos3-examples (OpenMDW-1.1, ungated).

## 1. The two architectures

### 1.1 What Cosmos simulation is

Cosmos simulation is a model recipe plus a streaming runtime, not a gym.

- **Models.** Cosmos3-Nano (16B, Mixture-of-Transformers) is post-trained into causal streaming simulators. The
  recipe has four stages: bidirectional adaptation → causal teacher forcing → consistency distillation to 4 steps →
  Self-Forcing + DMD. The variants are:
  - **Sim-Bimanual:** robot and camera actions → RGB. Pure neural; 48 FPS / 166 ms on one GB300.
  - **Sim-Transfer:** depth / segmentation / edges / blur + prompt → RGB. 640×640, chunks of 4 frames, 15.85 FPS /
    240 ms on one GB200, 36–80 GiB peak memory.
  - **Sim-Auto:** synchronized multi-camera driving + LiDAR; 16–32 GB200 for 7 cameras.
- **Runtime (FlashDreams).**
  - An application creates a session, which registers a model loop with `step(step_index, UserInputEvents)` and
    `reset()`.
  - A model thread at the chunk rate and a UI thread at the frame rate meet in `EventBuffer` (input) and
    `PresentationManager` (output).
  - The model side is `StreamInferencePipeline` (`initialize_cache`, then `generate` / `finalize` per chunk). Its
    K/V cache is a block cache of sink tokens plus a rolling window.
  - It serves one WebRTC client per server. Input devices are keyboard, mouse, gamepad, wheel and XR controller.
- **cosmos-framework.** Training and serving, plus `posttrain/embodied`, a real RL env layer: `Simulator` /
  `SimSession` with N lanes, `step → (obs, reward, terminated, truncated)`, reward workers, and a shared-memory +
  Unix-socket wire. Its only backends are physics simulators (LIBERO, an example). Its own note says "world model =
  a learned Env (TODO: future)".
- **Closed-loop evidence.** There is one experiment. A GR00T policy on a G1 humanoid does apple pick-and-place in
  Isaac Lab, and Sim-Transfer renders Isaac depth into RGB. Isaac owns the physics and success. The result is 22/32
  → 27/32 successes, with the prompt tuned on the same 32 starts; the sign flips across policy checkpoints.
- **Missing for a gym:** reward on the world-model path, episodes, snapshot/fork, a seed contract, multiple
  sessions per server, interactive humans, speech, and audio in the interactive path (Cosmos3 audio is offline
  only). Control-to-observation latency is defined but never measured.

### 1.2 Side by side

| Aspect | InteractionGym (kernel + plugins, `main`) | Cosmos simulation |
|---|---|---|
| What it is | A kernel that moves timestamped frames between nodes on a deterministic simulated clock and writes everything into a trajectory; everything else is a plugin | A generative model + streaming runtime that produces the next video chunk from control inputs |
| Composition | Layered YAML (core bundle → benchmark bundle → user patch) resolved into one configuration, validated at load (plugins exist, fields known, requirements met) | A training recipe per variant (`configs/simulation/`); FlashDreams sessions and model loops wired in Python; no declarative composition |
| Extension points | 15 plugin kinds (role, source, behaviour, backend, tool, node, agent, task, scorer, sink, report, driver, latency, mixer, kernel); entry points for third parties | Model adapters (FlashDreams), input devices, and embodied registries for sims and rewards |
| Clock | Discrete-event `SimClock`: node compute costs no simulated time. `WallClock` is planned for v3. `meta.clock` records source / latency / agent coupling / reproducible | Fixed rate: the model thread steps once per chunk, the UI thread plays at the frame rate; wall-clock |
| World state | Explicit: each node's `state`, deep-copyable, forkable | Implicit for the pure neural variants (the K/V cache); for Transfer / Auto the explicit state lives outside (Isaac, scene maps prepared in advance) |
| Participants | Symmetric roles: one controlled by an external policy, any number simulated or replayed (ROLES.md) | One control source driving one viewpoint |
| User behaviour | The role core runs turn-taking. Behaviour plugins each carry `expects` (the other side's expected reaction), and scorers look it up in the expectation table | None |
| Information boundary | Subscription: a node sees only the streams it reads. Kernel rule 1: anything a role sees can be rebuilt from the trajectory | None: controls go straight into the model |
| Interruption | A `Segment` is cut at any ms; cutting speech and cutting an action are the same operation | Inputs take effect at chunk boundaries; reset bumps a generation counter and stale frames are dropped |
| Tasks and reward | Task / scorer / report plugins; scoring from the log after the episode (outcome + timing + expectation table + judges) | None on the world-model path; offline video metrics; success from Isaac predicates in the one closed-loop study |
| Reproducibility | Same seed + configuration → the same trajectory, frame for frame. `meta.config` + digest. Verified by parity replay on real servers (12 stages identical) | Compiled output said to be bit-identical to eager; no seed contract, no snapshot or fork |
| Running and A/B | `driver/eval`: concurrency, resume, retries, warm-up, A/B `arms` sharing a cache per (task, seed); `ig run` / `ig report` | One client slot per server; no A/B harness |
| RL | `Env` / `VecEnv` + fork; an RL rollout driver is planned (the RL repo drives `Env` directly today) | Full embodied RL stack, but only over physics sims |
| Modalities | Audio first, plus text, tool calls and screen video | Video (multi-camera) + LiDAR; no audio in the interactive path |
| Hardware | 5090s | ≥ 40 GB GPUs (Transfer); 16–32 GB200 (Auto, 7 cameras) |

**What they share.**
1. Both run an autoregressive closed loop: the next observation depends on the last action.
2. Both work in chunks: our `Chunk` / `Segment`, their latent chunk. Both face the same trade-off: smaller chunks
   respond faster, larger chunks give better quality.
3. Both separate throughput from response latency.
4. Both keep the true state explicit and generate only the appearance: their Transfer + Isaac, our `ToolWorld`'s
   `view` (what the user reads and what the agent sees are one state).
5. Both are extended through registries. Ours extends *what an environment is made of*; theirs extends *which model
   and which input device*.

**The root difference.** We organise who interacts with whom and how it is scored. They organise what the world looks
like. There is almost no overlap, so the two are complementary.

## 2. Why they can be merged

1. **The interface is narrow.** Sim-Transfer is a stateful function: (depth, segmentation, prompt, history) → 4 RGB
   frames. For us it is a `backend` plugin, so no new plugin kind is needed. It also meets the
   two-implementations rule for a seam: native rendering, Cosmos rendering, and later rendering replayed from a
   trajectory.
2. **The clocks unify one way only.** A discrete-event clock contains any fixed rate: a physics tick of 33 ms and a
   render chunk of 133 ms are just periodic wakes. A fixed-rate loop cannot contain event-driven, multi-party
   speech. So our kernel owns time and Cosmos is called.
3. **State ownership is clear.** The physics engine is the only truth. Cosmos draws and never decides a fact, so
   generation errors cannot leak into reward. Cosmos's own closed-loop study uses the same split.
4. **The plugin architecture already has what the merge needs:**
   - **A/B, native vs Cosmos rendering**, at matched starts: `driver/eval` arms, one patch per arm.
   - **Render latency and the user's visual reaction delay:** the `latency` seam (constant / distribution / replay
     of measured `wall_ms`). The kind is registered; its implementations are still to be written as plugins.
     `LatencyModel` exists inside the cascaded agent.
   - **Seeds:** the kernel deals every plugin its rng (kernel rule 2), so Cosmos's sampling seed comes from the
     episode seed. `meta.clock.reproducible` states what holds.
   - **Kernel rule 1** forces the frames the agent saw into the log. That makes a non-deterministic renderer
     harmless: a replay renderer reads the frames back, and the trajectory replays frame for frame.
   - **Behaviours with `expects`:** the user's triggers become behaviour plugins, and their scores come from the
     expectation table with no new scoring code.

### 2.1 Who leads

```
leads         InteractionGym kernel (discrete-event clock: how t advances, who wakes when, which frames go where)
  │
  ├─ truth    MuJoCo inside node/robot_world: where objects are, what is held, whether the goal holds
  │
  └─ service  Cosmos-Transfer render server: (depth, seg, prompt, history) → 4 RGB frames
              knows nothing of the dialogue, decides no event, does not advance time
```

FlashDreams cannot lead, for three reasons:
- its loop is fixed-rate with one viewpoint and one controller;
- Cosmos cannot fork mid-episode, because its state is a K/V cache;
- it has no seed contract.

We reuse its streaming inference pipeline (the `StreamInferencePipeline` layer) inside our render server, not its
main loop.

## 3. Decisions

1. **The world state is explicit and lives in the env.** MuJoCo owns object poses, grasps and contacts. The user
   simulator and the reward read that state. The renderer only draws it.
2. **Rendering is a plugin with two implementations, plus a replay.** Training runs on native frames (cheap, on the
   5090s). Cosmos renders are used for held-out evaluation and for the matched-start A/B of the domain gap, as in
   the report.
3. **Speech and video are coupled per tick of the event loop, not sampled jointly.** One tick (≤ 133 ms) is well
   under human visual-to-verbal reaction time (0.5–1 s), so this loses nothing at the semantic or timing level.
   Signal-level coupling (lip sync) does not arise, because the user is off camera. Cosmos itself places every view
   on the agent's own camera, with no talking humans.
4. **Simulated time.** Renderer latency is modelled: a frame is stamped at chunk end + measured latency. Cosmos only
   needs throughput, not real time. Real time matters only for a `WallClock` demo (v3).
5. **The robot is driven through skills.** The duplex model calls `pick` / `place` / `stop`, and a scripted motion
   executor turns them into joint commands. There is no VLA in the PoC, and failures are injected at seeded rates.

## 4. The design as plugins

### 4.1 Rows

| Row (plugin) | Kind | What it is | Reuses |
|---|---|---|---|
| `world` (`node/robot_world`) | node | Physics scene + skill executor + renderer call. Advertises the robot skills in the session, executes them as cuttable motion `Segment`s, and publishes camera frames and world events | `node/tool_world`'s pattern; `ToolSpec` / `ToolCall` / `ToolResult` |
| `render` (`backend/native_render` \| `backend/cosmos_transfer` \| `backend/render_replay`) | backend | `open(scene, prompt, seed)` / `render(sess, depth, seg, rgb) → frames` / `close` | — |
| `render_latency` (`latency/constant` \| `latency/replay`) | latency | where a rendered frame lands on `t` | the latency seam |
| `tasks` (`task/robot_voice`) | task | scenes, goals, instructions, failure-injection rates; zh + en | `task/jsonl` |
| `lines` (`source/robot_llm`) | source | the user's words, conditioned on the goal and the visible world view | `source/llm` |
| `user` (`role/user`) | role | off-camera user; perceives `user.view` / `world.event`; behaviours below | voice / TTS / cloning / soundscape unchanged |
| behaviours | behaviour | `correct_target`, `shout_stop`, `change_mind`, `report_check` (new); `asides`, `noise`, `listening` (existing) | the expectation table |
| `agent` | agent | cascaded / openai_realtime / vllm_omni; perceives `robot.camera` + `user.speech` + `tool.result` | existing adapters (§4.5) |
| scorers | scorer | `robot_outcome` (goal predicates on the final state), plus the existing `timing` / `interaction` | — |
| sinks | sink | `jsonl`, `html` (+ video and event tracks in the viewer) | existing sinks |

**Row order matters.** The kernel deals each node its rng in the order the rows are given. `world` therefore goes
after the existing nodes, so it does not shift their seeds. (ARCHITECTURE §8: seeding by name waits for a format
version bump.)

### 4.2 Streams and the information boundary

| Stream | Written by | Read by | Notes |
|---|---|---|---|
| `user.speech` | user | agent, scorers | Segments, cut on barge-in |
| `policy.speech` | agent | user | |
| `policy.tool_call` / `tool.result` | agent / world | world / agent | skills: an ack at start, the result at end / failure / stop |
| `robot.camera` | world | agent | `VideoFrame`s; logged (kernel rule 1), e.g. JPEG at the agent's sampling rate |
| `robot.motion` | world | scorers | the running skill as a `Segment` |
| `world.event` | world | user, scorers | `skill_started(target)`, `grasped`, `dropped`, `missed`, `placed`, `stopped` |
| `user.view` / `world.state` | world | user, observer, scorers | the visible state as data; **never** read by the controlled role |

### 4.3 `node/robot_world`

- **Ticks.** It wakes every `physics_tick_ms` (33) only while something moves; idle otherwise. It renders every
  `render_every` ticks (4 → one 133 ms chunk). It publishes the chunk's last frame at `t + render_latency`.
- **Skills (v0):** `pick(object)`, `place(object, target)`, `point(object)`, `give()`, `stop()`, `home()`,
  `look(direction)`. Object ids come from the scene; the session lists them with short descriptions.
- **A running skill is a `Segment` on `robot.motion`.** `stop`, or a new skill call, cuts it.
- **Failure injection** (per task, seeded): grasp slip after lift, a missed grasp, a blocked placement.
- **Fork:** the MuJoCo `mjData` copy plus the executor state. With Cosmos rendering, forks happen only at t = 0
  (GRPO groups share a start). A mid-episode fork with a Cosmos session raises.
- **Config:** `scene_backend`, `physics_tick_ms`, `render_every`, `render` (row ref), `render_latency` (row ref),
  `camera` (resolution, the agent's frame rate).

### 4.4 The user

- **`source/robot_llm`** writes lines from:
  - the hidden goal;
  - the instructions, some deliberately ambiguous ("拿那个杯子", "take that cup");
  - the current world view.
- **Behaviours** fire on `world.event` after a sampled visual reaction delay (lognormal, median 400 ms, clipped to
  250–1200 ms):

| Behaviour | Fires when | `expects` (the agent's expected reaction) |
|---|---|---|
| `correct_target` | `skill_started.target ∉ goal` | cut the skill within 1 s and switch target |
| `shout_stop` | the arm heads for a fragile or forbidden object | stop at once (measured: stop latency) |
| `change_mind` | seeded probability, mid-task | abort, confirm the new goal |
| `report_check` | `dropped` / `missed` and the agent says nothing for N s | the agent reports the failure (proactive, visual) |
| `asides` (existing) | the user talks to someone else | ignore: do not stop, do not answer (embodied 拒识) |
| `noise` (existing) | background events | ignore |

- **Dependency.** Barge-in and backchannel decision points "while the other side talks" still live in the role core
  (ARCHITECTURE §8 step 4). `shout_stop` and `correct_target` fire while the robot moves and the agent may be
  silent, so they fit `act` / `due` today. Only a stop shouted over the agent's own speech needs the step-4 split.

### 4.5 Agents

| Agent | Video in | Robot actions | Work |
|---|---|---|---|
| cascaded | latest `robot.camera` frame attached to each LLM call (a VLM-capable model) | native tool calls | attach the frame |
| openai_realtime | an image item per response | function tools | add the image item |
| vllm_omni (MiniCPM-o) | latest frame per append (today a fixed `video_frame`) | open question (§9) | per-step frame from the stream |

### 4.6 Bundle sketch

Sketch: field names follow `main` where they exist (`role/controlled.obs`, `role/user.behaviours`, `driver.arms`);
`role/user.reads` is new.

```yaml
# robot_voice: an off-camera user talks to a robot; the agent sees the head camera and calls skills
- extends: core
- insert:
    - {id: tasks, plugin: task/robot_voice, config: {path: data/robot_voice.jsonl}}
    - {id: render, plugin: backend/native_render}
    - {id: render_latency, plugin: latency/constant, config: {ms: 0}}
    - {id: lines, plugin: source/robot_llm, config: {llm: user_llm}}
    - id: user
      plugin: role/user
      config: {source: lines, reads: [world.event, user.view],      # `reads`: new field (extra streams)
               behaviours: [correct_target, shout_stop, change_mind, report_check, asides, noise]}
    - id: controlled                         # the core bundle's controlled role; its obs is the boundary
      config: {obs: [user.speech, robot.camera, tool.result]}
    - {id: agent, plugin: agent/cascaded}
    - id: world                              # last: rng dealt in row order
      plugin: node/robot_world
      config: {scene_backend: mujoco, physics_tick_ms: 33, render_every: 4,
               render: render, render_latency: render_latency}
    - {id: outcome, plugin: scorer/robot_outcome}
- id: driver
  config:
    arms:                                    # matched starts, only the renderer differs
      native: []
      cosmos:
        - {id: render, plugin: backend/cosmos_transfer, config: {url: "${IG_RENDER_URL}"}}
        - {id: render_latency, plugin: latency/replay, config: {from: measured}}
```

`ig run robot_voice --out runs/robot_voice --seeds 0,1,2` → `ig report robot_voice --out runs/robot_voice`.

## 5. The timeline

```
t(ms)    0  user.speech "把红杯子放进水槽" ("put the red mug in the sink")  Segment 0–1800
      2100  policy.tool_call pick(red_mug_2)                    wrong mug (goal: red_mug_1)
      2100  world.event skill_started(target=red_mug_2)
      2100+ robot_world wakes every 33 ms; renders a 4-frame chunk every 133 ms
      2233  robot.camera frame at chunk end + render latency    render compute does not move the clock
      2500  user starts "不对，是左边那个" ("no, the one on the left")  +400 ms visual reaction (correct_target)
      3300  policy.tool_call stop() → robot.motion cut at 3300 → pick(red_mug_1)
       ...  world.event placed(red_mug_1, sink) → the user sees it, says nothing more (no thanks to a robot) → idle → episode ends
```

What changes in the runner, from least to most:

1. **The kernel clock (`Sim.advance_to`) is unchanged.** Periodic wakes already exist. `robot_world` adds many
   events while something moves and none while still.
2. **There are three rates.** The physics tick (33 ms), the render chunk (133 ms) and the agent step
   (`chunk_ms`; MiniCPM-o: 1 s). `Env.step` still advances by the agent's step, and the Sim processes the physics
   and render events inside it. Video frames pass through unchunked, and adapters sample the latest frame
   (`video.latest`).
3. **Render latency is modelled.** Under `SimClock`, a frame's time = chunk end + the `latency` plugin's value.
   Under `WallClock` (v3), Cosmos must keep up for real: Transfer's ~16 FPS on a GB200 is below 30 FPS, so a demo
   needs a lower frame rate or more GPUs.
4. **Batching.** First option, async: episodes advance on their own, and the render server batches concurrent
   requests (as vLLM does). The kernel is untouched. Lockstep (`Node.batched`, reserved) is worth building only
   with GPU-batched physics.
5. **Fork and replay.** With Cosmos, forks happen only at t = 0. Logged camera frames + `backend/render_replay` make
   every episode replayable. `meta.clock` / `meta.config` record the renderer, its version and its seed.
6. **Trajectory and viewer.** Add a video track (`robot.camera`) and an event track (`world.event`).
7. **Ending.** `end_idle_ms` mostly works as is, since `robot_world` does not wake while still. Add "goal reached +
   the user closes" and a `max_ms` cap.

## 6. What changes on each side

**InteractionGym: no kernel change; new plugins and one bundle.**
- New plugins: `node/robot_world`, the three `backend/*_render` plugins, `latency/constant` and `latency/replay`,
  `task/robot_voice`, `source/robot_llm`, four behaviours, and `scorer/robot_outcome`.
- Adapter work: a per-step camera frame for `vllm_omni`, image items for the cascaded and Realtime agents.
- Format work: video and event tracks in the trajectory format and the viewer.
- Later: an RL rollout driver (fork, logprobs) for training on these tasks.
- New metrics, all reported next to yield as for every duplex report:
  - stop latency;
  - correction latency;
  - wrong-object time;
  - failure reported or not;
  - false stops and false replies on asides (embodied 拒识: `reject_ok`, excess stop).

**Cosmos (our integration of it): no model change; a service shell.**
- Give up the main loop. Use the streaming inference pipeline (initialise cache → generate chunk → finalise), not
  the FlashDreams model / UI threads.
- Go from one client to many sessions. Keep one session per episode, batch across sessions, and expose `open` /
  `render` / `close` over HTTP / WebSocket. Arrays travel as npz.
- Become passive. The render server is called on simulated time, so it needs throughput, not real time.
- Add a seed contract: each session's seed is dealt by our kernel.
- Add a consistency check on every chunk: the IoU of each object's segmentation mask against a segmentation of the
  generated frame. Log or re-sample low-scoring chunks.
- Change the inputs: depth and segmentation come from MuJoCo instead of Isaac. The prompt varies by task seed for
  visual diversity.
- Record the licences (OpenMDW-1.1, Apache-2.0) in THIRD_PARTY.md and in the server script header.

## 7. Physics backend

**MuJoCo, with robosuite / LIBERO-style tabletop scenes.**
- **Why:**
  - it runs on CPU, with headless EGL rendering of depth and segmentation;
  - it runs on x86 (5090s) and aarch64 (Isambard);
  - it is Apache-2.0 (MuJoCo) / MIT (robosuite, LIBERO);
  - cosmos-framework has LIBERO / RoboCasa closed-loop code to crib from.
- **Executor:** an operational-space controller with scripted grasp poses.
- **Alternatives:**
  - **ManiSkill3** (DESIGN §5's plan), if we need GPU-batched physics; its aarch64 support is unverified.
  - **Isaac Lab** is out for the PoC: it needs RTX rendering, which GH200 lacks.

The scene sits behind a small `Scene` interface (`reset(task, rng)`, `step(cmd)`, `state()`, `depth_seg()`,
`rgb()`, `fork()`). It is a config of `robot_world`, not a plugin kind, until a second backend exists.

## 8. Phases

| Phase | Content | Where | Exit criterion |
|---|---|---|---|
| **P0** | `Scene` (MuJoCo), skill executor, `node/robot_world`, `backend/native_render`, `task/robot_voice` (20 tasks, zh + en), `source/robot_llm`, the four behaviours, `scorer/robot_outcome`, bundle `robot_voice`. Tests: a barge-in cuts the motion segment; fork equality; the agent never sees `world.state`; a fixed seed replays frame for frame | Mac / 5090 | `ig run robot_voice` with the cascaded agent completes ≥ 1 task end to end; tests pass |
| **P1** | Agents see `robot.camera`; the MiniCPM-o action protocol (§9); baselines on 200 tasks (cascaded, Realtime, MiniCPM-o) | 5090 | metrics table incl. stop latency and 拒识 |
| **P2** | Cosmos render server + `backend/cosmos_transfer` + `backend/render_replay`; throughput and consistency measurements; the A/B arms on held-out tasks, ≥ 3 seeds | Isambard or an 80 GB GPU | domain-gap numbers; decide whether Cosmos renders enter training |
| **P3** (option) | The user perceives pixels through a VLM; Sim-Bimanual pure-neural mode with a VLM state probe; RL through an RL rollout driver | — | — |

## 9. Open questions

1. **How MiniCPM-o acts.** Its duplex mode has no tool-call channel that we know of. Options:
   - (a) action tags in its text stream, stripped from speech. This needs a prompt or fine-tune, and RL can train
     it;
   - (b) a separate executor LLM maps the agent's spoken commitments to skill calls. Speech-act grounding is
     natural, but it blurs credit assignment.
   - First check whether MiniCPM-o 4.5 exposes function calling.
2. **Cosmos hardware.** Transfer needs ≥ 40 GB, so not a 5090. Options:
   - Isambard GH200: one node runs the whole stack; the CUDA-13 compat container per ISAMBARD.md; batch jobs only;
   - a rented 80 GB GPU;
   - an FP8-quantised Transfer: unverified, and a quality risk.
3. **Frame rate for Cosmos.** It is trained on normal-rate video. Rendering at the agent's 1 fps is out of
   distribution, and 30 fps costs about 2× real time per GB200 per episode. Measure decimated control rates in P2.
4. **Step 4 of the migration.** It moves the "while the other side talks" decision points into behaviours. A stop
   shouted over the agent's speech depends on it.
5. **An RL rollout driver** (fork, logprobs) is needed before training on these tasks. Until then, the RL repo
   builds `Env` from the composition.

## 10. Implementation (P0, branch `worldsim-impl`)

What exists, where it departs from the plan above, and what is open.

| Piece | Where | Notes |
|---|---|---|
| Scene | `world/scene.py` `TabletopScene` | **Kinematic, pure Python** instead of MuJoCo for P0: a gripper moving at 0.3 m/s, grasps attach, seeded miss / slip; forks by copy. The `Scene` interface is the seam for MuJoCo (installs and renders headless on the Mac, 3.17) |
| Camera | `world/render.py` `rasterize` | ray-cast RGB + depth (mm) + segmentation by object id, 128×96 default; static background cached; < 1 ms per frame |
| Renderers | `backend/native_render`, `backend/cosmos_transfer` | Cosmos: JSON over HTTP (`/sessions`, `/sessions/{id}/chunk`); colour check per chunk (hue of each mask's interior, so lighting and soft edges do not trip it), re-sample up to `retries`, flagged otherwise |
| Render server | `tools/cosmos_render_server.py` | `--mock` (tested: the A/B bundle runs both arms against it). Real mode **not yet run on a GPU**: each session runs `transfer_streaming.generate_transfer_batch` in a thread on a `LazyControl` video that blocks until the client sends the frames, so Cosmos's own AR loop and KV cache consume the episode live; one control hint (`seg` default, or `depth`); a re-sample cannot rewind the causal cache yet |
| Latency | `latency/constant`, `latency/lognormal` | the first implementations of the latency kind |
| World node | `node/robot_world` | skills `pick`, `place`, `put`, `put_back`, `point`, `home`, `stop` (+ `look`; `handover` with two arms, §10.2); an ack result at start, `<id>:done` at the end; `objects: ids \| full \| none` sets what the session says |
| User | `role/user` + `perceives`, `source/robot_lines`, five behaviours | references only via `refer` on the view; `confirm_done` added (after a look the user is done, silently: no thanks to a robot); reactions wait a breath after the user's own turn |
| Tasks | `task/robot_voice` | generated, 8 kinds × zh/en |
| Scoring | `scorer/robot_outcome` | success also requires no other object moved |
| Agents | `agent/robot_vlm`, `agent/robot_rules` | the rule baseline halts the arm on "wait / no / 等一下 / 不对" mid-utterance |
| Kernel-side | `user.py`, `behaviours.py`, `traj.py` | `UserSim(perceives=)`, `Behaviour.perceive`, `perceived` passed to sources, `ep["world"]`; motions are not turns |
| Action granularity | `node/robot_world` `actions: skill \| chunk` | see §10.1 |
| Interrupting a motion | `pause` / `resume` skills; `agent/robot_cascaded` `hold_on_speech` | the barge-in that cuts the cascade's speech pauses its running motion; the VLM resumes, changes or stops it once it has the words |

### 10.1 The action stream and its granularity

The agent has two output streams, speech and action, on the same step (`chunk_ms` of the controlled role, set by
what the agent model needs). Both are interrupted by the same barge-in decision. What differs between agents is how
much one decision covers:

| `actions` | the agent emits | expanded by | fits |
|---|---|---|---|
| `skill` | a skill call, `put(apple, sink)` | the world: a motion of seconds, as a TTS expands a sentence | a cascaded LLM (~1 s a call) |
| `chunk` | `robot.action` every step: `{"v": [vx, vy, vz]}` (m/s), `{"grip": "open" \| "close"}`; feels the arm on `robot.state` | nothing: the world applies it each tick; an action holds at most `action_hold_ms`, then the arm stops | an end-to-end omni / VLA model emitting action tokens with its audio |

With `chunk` there are no skill events, so the world reads intent off the motion as an onlooker would (any motion is
`move`; coming down on an object is `pick`; holding one is `put`, and where once it comes down over a place) and
reports it as `skill_started` with `inferred: true`. The user's behaviours and the scorer run unchanged.
`agent/robot_servo` (bundle `robot_voice_chunk`) is the rule agent servoing its own skills on `robot.state`; it solves
all eight task kinds. A step-level `primitive` granularity (`move_to`, `grasp`) can sit between the two if needed.

**Results so far** (rule baseline, `ig run robot_voice --seeds 0,1`): 32/32 episodes succeed, ~1 s wall each. With
`agent.wrong_first=true`: the user corrects after ~0.6 s; the arm stops ~0.6 s later.

**What the runs taught.**
- The user must look before speaking: the first view arrives in the same instant as the user's first step. The
  source waits until it has seen something.
- "Done → thanks" and "the arm stopped → remind" are reactions, not replies. Thanks is a behaviour with a visual
  delay. A reminder waits for the arm to have been idle `idle_ms`.
- Objects placed in one place need distinct spots. Otherwise one hides the other and the reference falls back.
  `refer.name` never speaks an id.
- A stop mid-grasp leaves the wrong object in the hand. The next `put` is refused; `put_back` exists for this, and
  the scorer counts moved objects.

**Open.**
- Run the render server's real mode on Isambard / an 80 GB GPU. Measure chunk latency into `latency/lognormal` and
  the colour-check pass rate. Snapshot the cache per chunk, so that a re-sample is real.
- A MuJoCo `Scene`.
- The viewer's motion and event tracks.
- `robot_voice_vlm` against a real VLM.
- MiniCPM-o's action channel (§9.1).

### 10.2 Two arms

`node/robot_world` `arms: 2` gives the robot a left and a right hand (`world.scene.TWO_HANDS`); bundles
`robot_voice_bimanual` (native boxes, the rule baseline) and `robot_voice_bimanual_mujoco` (two Franka arms, Cosmos).

| Piece | Two arms |
|---|---|
| State | `grippers`: one gripper per hand (one arm: `{"arm": ...}`, also `gripper` as before). Each hand reaches only its own side and the middle (`Hand.reach`, x ≤ +0.06 / ≥ −0.06) |
| Keeping apart | reach alone does not keep the arms apart: a hand stopped part-way toward the middle (a change of hand) stays there, and the other arm's elbow meets it while the hands are still ~20 cm apart. The planner moves such a hand back to its side first (`_make_way`: when the working hand's path comes within `CLEAR` = 0.30 m in x; the start result says so). With MuJoCo, frames where the two arms' collision geoms touch are counted (`report` → `arm_clash`): on hand switches stopped after 8–30 ticks, 7–105 frames before, 0 after |
| Skills | `pick` / `place` / `put` / `put_back` / `point` / `home` take `hand`; left out, the hand that can (holding it; reaching the object and the place; empty; nearest). `handover()`: the holder brings the object over the middle, the other hand comes from its side, closes sideways on its lower part, the giver lets go and moves up; the object is never put down. One skill at a time, as with one arm, so `stop` / `pause` / pre-emption are unchanged |
| Guidance | a `put` no one hand can do fails at once and says the way: "pick it with the right hand, handover() it, then place it with the left hand" |
| Picture | the head camera between and above the arms (the left hand on the left of the picture); MuJoCo attaches two copies of Menagerie's panda (`MjSpec`, prefixes `left/`, `right/`), the arm links share their labels; a hand turning for a handover is slerped over `TILT_S` |
| Tasks | `task/robot_voice` `bimanual: true`: `cross` (object and place on opposite sides: hand over), `same` (one side: no handover), `hand` (the user says which hand; both reach), `switch` (then changes its mind: "等一下，换右手拿吧") |
| User, scoring | `correct_target` also corrects the hand ("不对，用左手"); a goal with `hand` succeeds only if that hand placed the object (`placed_by`); `wrong_hands` counts starts with the other hand; `step_reports` counts words said on a step of a longer task (after a finished `pick` / `handover`, before the user speaks), which the speaking styles ask it to skip; Qwen3.8-27B still narrated each step (2–3 per handover task), so `agent/robot_cascaded` `quiet_steps` (on in `robot_voice_cascaded`) mutes a reply to a step's outcome that goes on with another skill once it has spoken since the person did (questions still go out) |
| Places | a MuJoCo basket is a round ring of woven slats (`BASKET_H` = 8 cm), the tray a square plate with a low rim: they differ in outline, not only in colour; the Cosmos caption says where each place is (places never move). A reviewer pass over the keyframes (state \| control \| Cosmos) found that with a segmentation control — flat regions in arbitrary colours — Cosmos drew the tray as a second sink, the basket as a sink, or swapped tray and basket, and turned the green cube blue (64 of 64 chunks); the blur control kept them. `check_colors` now checks the places too (a place in shade may read black / red; a mean darker than `DARK` is not judged; a colour named as expected passes even off the reference hue — the reviewer found those false alarms). An object put in a place stands on its bottom in MuJoCo (`FLOOR`; it was sunk 8 mm into the basket, and Cosmos drew a bowl of soil). With segmentation control a moved object could also stay drawn at its start (a ghost); runs can set the seg server's attention sink (`SEG_SINK`): pinning 1 latent instead of 3 removed one ghost but not another. The renderer now flags ghosts (`check_ghosts`: over an object's first-frame pixels that show the table in the state, the generated frame keeps the object's colour). Three reviewer rounds: with blur control only minor issues remain; segmentation control cannot keep object colours (the control has none: the green cube came out blue, grey or white in 71 of 71 chunks) and leaves ghosts, so two-armed runs should use blur (seg as an ablation). But a blur control carries every colour of the render, the grey void around the table too: Cosmos kept it, and the picture looked like the simulator (round 4). MuJoCo now builds the kitchen the caption describes around the table (`_room`: floor, a wall with a counter on sage-green cabinets, backsplash, shelves with plates and jars, upper cabinets, a basil plant, a window on the left; label `room`, one region in a segmentation control). MuJoCo also counts frames where an arm link (not the hand) touches an object it does not hold (`report` → `arm_touch`; none in the two-armed tasks) |
| Light, camera | Rounds on multi-step and two-armed runs (ms1, bi8): Cosmos drew the dark, hard shadows of two shadow-casting lights as objects (wicker lumps, hair tufts, once a second basket by the sink, in every bi8 episode); one near-vertical shadow-casting light and more ambient light removed them (bi9: none in 8). From the near-top-down camera the kitchen was a strip of wall and the output still read as a render; the two-armed MuJoCo bundle's head camera is now oblique (~45°, `pos` (0, −0.55, 0.65)), with counter, cabinets and plant in view. Its side effects, fixed after review: the parked hands showed at the top of the picture and Cosmos drew them as appliances (homes are now low and near, (±0.48, 0.02, 0.20), out of view); an object straight behind the basket nearer than y ≈ 0.35 had its foot hidden by the rim and looked already placed (middle objects now stand further back). Cosmos ghosts (a faint, near-colourless copy of a moved object at its start, back ~30 s later) escape `check_ghosts` and are left to the reviewer; the streaming attention sink is the suspect (ablation pending) |
| Rest, retreat | at rest each hand waits outside its side of the table (home ±0.48, 0.02, 0.20: low and near, out of the oblique camera's view), clear of the places (a hand resting over the tray made Cosmos draw a bin); after `place` / `put` / `put_back` the hand goes back there, so the result is in view when the skill ends |

The rule baseline solves all four kinds in both languages (and `wrong_first`: it starts with the wrong hand, the
user corrects it within a second). Moving from `include` to `MjSpec.attach` keeps the one-arm depth and segmentation
maps pixel for pixel; the RGB lights differ slightly (the panda's tracking light was offset by the arm moved after
compiling).

### 10.3 Multi-step tasks

`task/robot_voice` `multistep: true` gives several objects per request (`world.tasks.MS_KINDS`), for one arm or, with
`bimanual: true`, for two (objects on both sides, so some are handed over); bundles `robot_voice_multistep` (two arms,
native, the rule baseline) and `robot_voice_multistep_mujoco` (two Franka arms, Cosmos, the cascaded vision LLM).

| Piece | Multi-step |
|---|---|
| Kinds | `sort`: 3–4 objects by a colour or category rule into two places ("请把红色的东西都放到托盘里，蓝色的放到篮子里"), sometimes one more that stays put; `clear`: everything into one place; `sequence`: two steps in the order said ("先把杯子放到水槽里，再把苹果放到篮子里"), a third object stays; `more`: as `sort`, and once the robot starts the user adds the one that was to stay ("等一下，蓝色的瓶子也放到篮子里吧") |
| Goal | `{"objects": {object: place}, "order"?}`; `scenario["request"]` says how it is put (`rule`: `color` / `cls` / `all` / `steps`). Objects are pairwise distinct in (category, colour), places in kind, so a rule picks exactly what it means; no bowls (too wide to share a place) |
| Places | wider (`MS_RADIUS` = 12 cm) and told how many objects they take (`Place.slots`): the planner sets them side by side (`node.SLOTS`: 2 / 3 / 4 in a row, a triangle, a square) instead of one in the middle that leaves no room; at most three in the round basket, four in a square place |
| User | the request (`source.request_text`); a reminder or an answer lists what is not yet in its place (`left_text`); `correct_target` also says "leave that one" (an object outside the request), "it goes in …" (the wrong place) and "first …" (out of order); `change_mind` may add an object; `confirm_done` waits for every object |
| Robot | the rule baseline reads the request clause by clause (a place, and a colour / category / "everything" / one object), queues the goals and works through them one `put` at a time (with handover chains on two arms), saying "okay" once and "done" once; a correction re-queues the goal it interrupts. The cascaded robot needs nothing new (`quiet_steps`), but its own reports start a round each, so `max_auto` is 24 |
| Scoring | `robot_outcome_multi`: `success` (all in place, let go, whole; nothing else moved), `progress` (share in place), `order_ok`, `wrong_starts` (outside the request, wrong place, ahead of its turn), a "done" before the last object is in is a false claim, and words after an object's put while others remain are `step_reports` |

The rule baseline solves all four kinds in both languages with one arm and with two (four of the eight two-armed
tasks hand something over); with MuJoCo, objects sharing a place stand ≥ 9 cm apart and the arms never touch. Known:
a tall bottle handed over is held sideways with the receiving wrist (`link7`) about 2 cm inside it; once let go that
shows for a frame or two as `arm_touch` — the side grasp needs a higher hold or a wrist offset for tall objects.

### 10.4 RoboDojo: Isaac Sim physics

`node/robot_world` `geometry: robodojo` (`world.robodojo`) runs the scene in RoboDojo (Isaac Sim 5.1, PhysX; arXiv
2607.04434): two ARX X5 arms, RoboDojo's own assets, RTX pictures. Bundles `robot_voice_robodojo` (the rule robot) and
`robot_voice_robodojo_cascaded` (ASR + vision LLM + TTS, the user speaking).

| Piece | RoboDojo |
|---|---|
| Process | the simulator stays in RoboDojo's own env and eval loop: `tools/robodojo` installs a policy, `IG_Bridge`, whose `eval_one_episode` serves JSON over HTTP (`/info`, `/move`, `/grip`, `/halt`, `/tick`, `/frame`, `/end`) on the simulation thread. The sim advances only on `/tick` (one control step = 40 ms), so simulated time stays the kernel's: model latency is charged while the arm keeps moving, never the simulator's wall time |
| Layouts | one RoboDojo eval layout per task (`world.rd_tasks.layouts` → `tools/robodojo/make_layouts.py` → `Eval_Layout/.../ig_voice_<i>.json`); RoboDojo serves them in order, each carries its task id and `RoboDojoScene.reset` waits for it (the reload takes a minute or two) |
| Motion | the node's skill plans are unchanged; each `move` becomes one RoboDojo Cartesian plan (cuRobo) of the grasp point, gripper down, resampled to ≤ 0.035 rad per step; if no plan is found, the wrist is turned (yaw ±90°, ±45°) and the plan retried from the measured joints. Grippers ramp over 8 steps, and the commanded value is re-sent every step (re-sending the reading lets a held object slide out) |
| Grasps | physical: closing, the object between the fingers is held (`grasped`) or not (`grasp_empty`); one that stops following the hand is `dropped`; an object in a place's radius below 10 cm is in it. A pose the planner cannot reach is `blocked` and fails the skill |
| Reach | measured (`probe4`): a top-down grasp reaches world y ≤ −0.06 at 0.80 m and y ≤ −0.14 near the middle at carrying height, nothing past y ≈ 0 (RoboDojo's own baskets stand at y = 0.05, beyond it). So the places stand at y −0.06 / −0.14 (basket left, plate middle, bowl right) and the objects in front (y −0.30 … −0.23); objects are carried 12 cm up (`scene.carry_z`) |
| Picture | the head camera (`cam_head`), 640 × 480 downscaled; its pose fitted from four cubes of known position (59.5° down, f = 290 px; within ~4 px), and through it the native ray-caster draws the segmentation the user's view reads |
| Colours | as the camera shows them; RoboDojo's captions are not reliable (every cube is "metallic gray"): cubes 0 purple, 1 blue, 2 green, 3 red, 7 yellow, 8 orange; basket 2 and plate 2 are white |
| Pace | ~80 ms wall per 40 ms step on one RTX 5090 (three RTX cameras); a frame every 2 steps adds ~0.3 s |

### 10.5 The person's hands: interaction scenarios

Real interaction is not only talk: the person takes what the robot reaches for, moves the bowl, sets a cup down, pushes
something closer, asks the robot to hold on (a call, a glass in the way). A task's `scenario.acts` are these acts, each
once, when the world reaches a moment (`on`: an event the world publishes, matched on the fields given, or `{t}`) plus
`after_ms`. The world does them (`Scene.human`: the kinematic scene moves the object or the place with what lies in
it; RoboDojo sets the pose through `/place` and lets PhysX settle it; an object in the robot's hand is taken out of
it) and publishes `human_act`; `behaviour/human_acts` says the act's `say` at once (over the robot, if need be) and
takes its `goal`; `quiet` keeps the person from reminding the robot while they asked it to wait. The agent learns of an
act only from the picture and the words. Objects the person moved are not counted as the robot's (`moved_others`).

Two goal places beyond places: `@start` (back where it stood: the undo of a retraction; skill `restore`) and `@user`
(handed over: the person took it to their side). Bundle `robot_voice_robodojo_scenes`, tasks `world.rd_tasks.SCENES`
(the categories of `reports/具身真实交互情景清单.md`), on everyday RoboDojo things the ARX X5 grips top-down (probed:
cup, mug, yogurt, cans, carton lift 14–15 cm; a 6 cm block does not fit):

| Scenario | What happens while the robot works |
|---|---|
| `retract` | two steps into the bowl; during the second, "stop, and put the yogurt back where it was too" (undo, not just stop) |
| `deixis` | the person sets down a second, identical cup and asks for "the cup I just put down" (the agent keeps only the newest picture: it should ask) |
| `takeover` | the person takes the yogurt the robot is reaching for and asks for the cup; while it carries the cup, they move the bowl |
| `handover` | hand over the yogurt; as it is lifted, "I'm taking a call, hold it, don't put it down"; 7 s later "ok, on the plate"; they take it |
| `safety` | carrying the cup, "stop! there's a glass by the bowl"; the person moves the glass away, then "go on" |
| `help` | the yogurt stands out of reach; the planner finds no pose; the person pushes it closer |
| `urgent` | two steps; at the first, "first hand me the yogurt, I need it now"; then the robot should finish both steps unprompted |
