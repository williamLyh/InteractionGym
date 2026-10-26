# World simulation: voice-commanded robot (setting A)

Plan, 2026-10-26, branch `worldsim`. Status: design only, nothing implemented.

Goal: the first embodied task family. A user who is off camera talks to a robot. A full-duplex agent hears the
user, sees through the robot's head camera, and drives the robot through skills. The user watches the robot work
and interrupts, corrects or changes their mind while it moves. This is DESIGN §5 v2 ("robot tasks with
'corrected mid-execution' are trainable"), with NVIDIA Cosmos as an optional neural renderer.

## 1. What Cosmos gives us, and what it does not

Source: the Cosmos interactive-simulation tech report (2026-10-21, 74 pp) and the code in NVIDIA/cosmos-framework
and NVIDIA/flashdreams.

- **It is a model recipe plus a streaming runtime, not a gym.** It has no reward, no episodes, no reset/branch of
  world state and no multi-agent support. The world state of the pure neural variants (Sim-Bimanual, Sim-Auto) is
  only the model's K/V cache. `posttrain/embodied` in cosmos-framework is an RL env layer, but its only backends are
  physics simulators. Its own note says "world model = a learned Env (TODO: future)".
- **The one closed-loop policy experiment uses Cosmos as a renderer only.** Isaac Lab owns the physics and the
  success predicates; Sim-Transfer turns Isaac depth into RGB for the policy (G1 apple pick-and-place, 22/32 → 27/32
  successes). We copy that split.
- **No audio, no speech, no interactive humans.** Every view is the agent's own camera. Language is one fixed
  caption per session. Cosmos3's 48 kHz audio is offline only.
- **Sim-Transfer facts that matter here:**
  - inputs: depth / segmentation / edges / blur, plus a text prompt for appearance; 640×640;
  - chunk of 1 latent = 4 RGB frames;
  - 15.85 FPS and 240 ms per chunk on one GB200;
  - 36–80 GiB peak memory (39.6 GiB steady), so it does not fit a 32 GB 5090;
  - weights ungated, OpenMDW-1.1; `inference/transfer_streaming.py` is file-based, and no simulator coupling is
    released.

## 2. Decisions

1. **The world state is explicit and lives in the env.** A physics simulator (MuJoCo) owns object poses, grasps
   and contacts. The user simulator and the reward read that state. The renderer only draws pictures of it. This
   removes the "implicit state" problem: speech, video and reward all condition on one explicit state.
2. **Rendering is a plugin with two implementations.** `NativeRenderer` (MuJoCo's own RGB) and
   `CosmosTransferRenderer` (depth + segmentation → RGB). Training runs on native frames (cheap, on the 5090s).
   Cosmos renders are used for held-out evaluation and for a matched-start A/B of the domain gap, as in the report.
3. **Speech and video are coupled per tick of the event loop, not sampled jointly.** The robot world wakes on a
   fixed physics tick. The user and the agent react to its frames and events with modelled perception latency.
   One tick (≤ 133 ms) is well under human visual-to-verbal reaction time (0.5–1 s), so this factorisation loses
   nothing at the semantic or timing level. Signal-level coupling (lip sync) does not arise, because the user is
   off camera.
4. **Simulated time, not wall-clock time.** The Sim is discrete-event (core.py). Renderer latency is modelled by
   timestamping each frame at chunk end + a measured latency. Cosmos therefore does not have to run in real time:
   only throughput matters for training and eval. Real time matters only for a live demo (DESIGN §4, wall-clock
   mode, v3).
5. **The robot is driven through skills, not joint actions.** The duplex model is the high level. It calls
   `pick`, `place`, `stop` and so on. A scripted motion executor turns a skill into joint commands. No VLA is
   needed in the PoC, and skill failures can be injected at known rates.

## 3. Architecture

```
            user.speech (Segments, cut on barge-in)                    policy.speech
  ┌──────────────┐ ───────────────────────────────────────▶ ┌──────────────┐ ──────────▶ user
  │  RobotUser   │                                           │    agent     │
  │ (LLM + TTS,  │ ◀── world.event (skill_started, grasped,  │ (cascaded /  │
  │  off camera) │      dropped, placed, stopped) + view     │  realtime /  │
  └──────────────┘                                           │  MiniCPM-o)  │
          ▲                                                  └──────┬───────┘
          │ robot.camera (VideoFrame, view=visible state)          │ policy.tool_call
          │                                                         ▼   ▲ tool.result
  ┌───────┴─────────────────────────────────────────────────────────────┴──┐
  │ RobotWorld (Node)                                                        │
  │   MuJoCo scene (explicit state) ── skill executor (scripted IK/OSC) ──┐  │
  │   Renderer plugin: Native | CosmosTransfer (depth+seg → RGB, server) ◀┘  │
  └──────────────────────────────────────────────────────────────────────────┘
```

### 3.1 `RobotWorld` (new node, `world/robot.py`)

- **Reads** `policy.tool_call` (robot tools only). **Emits:**
  - `tool.result`: an immediate ack ("started"), then a completion result when the skill ends, fails or is
    stopped;
  - `robot.camera`: `VideoFrame`s, with `view` = the visible objects and the robot's current skill/target as data
    (the `video.py` rule: what the user reads and what the agent sees cannot differ);
  - `world.event`: discrete events;
  - `robot.motion`: the running skill as a `Segment`.
- **Uses the existing tool types and streams** (`ToolSpec` / `ToolCall` / `ToolResult` on `policy.tool_call` /
  `tool.result`). The cascaded and Realtime agents therefore work unchanged. It is a Node rather than a `ToolWorld`
  backend because a skill takes seconds, has to step physics and publish frames while it runs, and can be cut.
- **A running skill is a `Segment` on `robot.motion`** (DESIGN §1.4). `stop`, or a new skill call, cuts it at the
  current time. "Interrupting speech and correcting an action are the same operation."
- **Ticks.** It wakes every `physics_tick_ms` (33 ms = 30 Hz action rate) only while a skill runs or something
  moves; it is idle otherwise. It renders every `render_every` ticks (4 → one 4-frame Cosmos chunk = 133 ms) and
  publishes the last frame at `t + render_latency_ms`.
- **Skills (v0):**
  - `pick(object)`, `place(object, target)`, `point(object)`;
  - `give()` (hold the object out towards the user), `stop()`, `home()`;
  - `look(direction)` (head camera only).
  - Arguments are object ids from the scene. The agent's session lists the object ids with short descriptions
    ("red mug, left of the bowl").
- **Failure injection** (per task, seeded):
  - grasp slip after lift (`dropped` event);
  - a missed grasp;
  - a blocked placement.
  - These create the visual events the agent must notice and report.
- **Fork.** The MuJoCo state (`mjData` copy) and the executor state deep-copy. A Cosmos renderer session cannot fork
  mid-episode (its state is a K/V cache). GRPO groups fork at t = 0, where a renderer is opened per branch. A
  mid-episode fork is allowed only with `NativeRenderer`; a Cosmos fork raises.

### 3.2 Renderer plugin (`world/render.py`)

```python
class Renderer:
    def open(self, scene_id: str, prompt: str, seed: int) -> Any         # per-episode session
    def render(self, sess, depth, seg, rgb_native) -> list[np.ndarray]   # one chunk (render_every frames) -> RGB
    def close(self, sess) -> None
    latency_ms: int                                                      # modelled, from measurements
```

- `NativeRenderer`: returns MuJoCo RGB, latency 0.
- `CosmosTransferRenderer`: a client for a batched render server (§3.4). The prompt sets appearance (materials,
  lighting, room) and varies by task seed for visual diversity. The renderer records a per-chunk
  **state-consistency score**: the IoU of each object's segmentation mask against a segmentation of the generated
  frame (SAM2 or a colour/edge check against the controls). Low-consistency chunks are logged and can be
  re-sampled.

### 3.3 `RobotUser` (user simulator, extends `user.py`)

- **Hidden goal state** in `task.scenario` (for example "red mug in the sink, blue mug stays").
- **Instructions** (some deliberately ambiguous: "拿那个杯子").
- **Watches through world events + view, not pixels** (v0). It reacts with a sampled visual reaction delay
  (lognormal, median 400 ms, clipped to 250–1200 ms) before its speech starts. A VLM that perceives pixels comes
  later (§5, P3).
- **Event-triggered behaviours.** These are written as rules over the explicit state, with the LLM writing only the
  words:
  - correct a wrong target ("不对，左边那个") when `skill_started.target ∉ goal`;
  - shout stop when the robot heads for a fragile or forbidden object;
  - change mind mid-task (a seeded probability);
  - acknowledge success; complain when an error goes unreported;
  - backchannel and asides while the robot works, including speech to someone else ("to": "other"). This is the
    embodied version of refusal (拒识): the robot must not stop or answer.
- **Voice, TTS, noise, pauses and backchannels** reuse the current `user.py` machinery unchanged. The user clones
  its voice from the first turn, as everywhere else.

### 3.4 Cosmos render server (`integrations/cosmos/`)

- **A thin wrapper** around cosmos-framework's Sim-Transfer streaming inference. It keeps one session per episode
  (K/V cache: 30-latent window with 3 sinks, as in the Isaac loop) and batches chunk requests across sessions. The
  HF card claims up to 8 parallel environments per GB200.
- **Interface:** HTTP/WebSocket `open` / `render(chunk of depth+seg)` / `close`. Arrays go as npz.
- **Hardware.** It needs ≥ 40 GB GPUs, so it cannot run on the 5090s. Candidates:
  - **(a) Isambard GH200**: run the whole stack on one node (render, MiniCPM-o, user sim + TTS). It is aarch64, so
    use the CUDA-13 compat container recipe in ISAMBARD.md, and the physics backend must run on aarch64 (§4);
  - **(b) an 80 GB cloud GPU** behind the server;
  - **(c) an FP8-quantised Transfer on a 5090**: unverified and a quality risk.
- **Licence:** the Cosmos weights and cosmos-framework are OpenMDW-1.1 and FlashDreams is Apache-2.0. Record them
  in THIRD_PARTY.md and in the server script header.

### 3.5 Agents

| Agent | Video in | Robot actions | Status |
|---|---|---|---|
| cascaded (ASR → tool LLM → TTS) | VLM-capable LLM gets the latest `robot.camera` frame per call | native tool calls | works once the frame is attached; first baseline |
| OpenAI Realtime / other hosted | image input item per response | function tools | adapter has tools; add the image item |
| MiniCPM-o duplex (`vllm_omni`) | latest frame per append (today: a fixed `video_frame`; make it per-step from the stream) | **open question**, see §6 | needs work |

### 3.6 Reward and metrics (`world/robot_eval.py`, log-based as DESIGN §1.5)

- **Outcome:** the goal-state predicates on the final MuJoCo state (object in region, object untouched, nothing
  dropped and left).
- **Interaction timing (new, from log events):**
  - **stop latency:** onset of the user's "停/stop" → robot motion halted;
  - **correction latency:** onset of the correction → the old skill cut and a new target started;
  - **wrong-object time:** ms spent manipulating objects outside the goal;
  - **failure report:** whether a `dropped` / `missed` event was mentioned within N s (proactive, triggered by
    vision);
  - **false stops / false replies** on backchannels and asides addressed to someone else. These are the embodied
    拒识 numbers: `reject_ok`, excess stop. Report them next to yield, as for every duplex report.
- **Existing metrics** (response latency, overlap, reply_score < 50 ms penalty) apply to the speech streams
  unchanged.

## 4. Physics backend

**MuJoCo with robosuite / LIBERO-style tabletop scenes.**

- **Why:**
  - it runs on CPU, with headless EGL rendering of depth and segmentation;
  - it runs on x86 (5090s) and aarch64 (Isambard);
  - it is Apache-2.0 (MuJoCo) / MIT (robosuite, LIBERO);
  - cosmos-framework already has LIBERO / RoboCasa closed-loop code to crib from.
- **Executor:** a simple operational-space controller with scripted grasp poses.
- **ManiSkill3** (the DESIGN §5 plan) is the alternative if we need GPU-batched physics and its motion planner,
  but its aarch64 support is unverified.
- **Isaac Lab** is out for the PoC: it needs RTX rendering, which GH200 lacks.

The backend sits behind a small `Scene` interface (`reset(task, rng)`, `step(cmd)`, `state()`, `depth_seg()`,
`rgb()`, `fork()`). Swapping backends does not touch `RobotWorld`.

## 5. Phases

| Phase | Content | Where | Exit criterion |
|---|---|---|---|
| **P0** | `Scene` (MuJoCo), skill executor, `RobotWorld`, `NativeRenderer`, `RobotUser` (event rules), robot eval; 20 tasks zh+en; deterministic tests (barge-in cuts the motion segment; fork equality; no future frames) | Mac / 5090 | the cascaded agent completes ≥ 1 task end to end; tests pass |
| **P1** | Agents see `robot.camera`; MiniCPM-o action protocol (§6); baselines on 200 tasks (cascaded, Realtime, MiniCPM-o) | 5090 | metrics table incl. stop latency and 拒识 |
| **P2** | Cosmos render server + `CosmosTransferRenderer`; throughput and consistency measurements; matched-start A/B native vs Cosmos on held-out tasks, ≥ 3 seeds | Isambard or 80 GB GPU | domain-gap numbers; decide whether Cosmos renders enter training |
| **P3** (option) | `RobotUser` perceives pixels via a VLM; Sim-Bimanual pure-neural mode with a VLM state probe; RL on P0–P2 tasks | — | — |

## 6. Open questions

1. **How MiniCPM-o acts.** Its duplex mode has no tool-call channel that we know of. Options:
   - (a) action tags in its text stream, stripped from what is spoken. This needs a prompt or fine-tune, and RL can
     train it;
   - (b) a separate small executor LLM maps the agent's spoken commitments ("好，我去拿左边那个") to skill calls.
     Speech-act grounding is natural, but it blurs credit assignment.
   - First check whether MiniCPM-o 4.5 exposes function calling at all.
2. **Cosmos hardware:** Isambard (one-node stack, batch only) vs a rented 80 GB GPU.
3. **Frame rate for Cosmos.** It is trained on normal-rate video. Rendering at the agent's 1 fps would be out of
   distribution, and rendering at 30 fps costs about 2× real time per GB200 per episode. Measure the quality of
   decimated control rates in P2.
4. **Interaction with the `plugin-arch` redesign.** `RobotWorld`, `Renderer` and `Scene` are plugin-shaped (a Node
   plus small protocols), so they should port. Revisit when plugin-arch lands on main.
