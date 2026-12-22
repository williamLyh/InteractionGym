<h1 align="center">InteractionGym</h1>
<p align="center"><strong>Closed-Loop Simulation for Real-Time Omni Agents</strong></p>
<p align="center">Yinhong Liu · University of Cambridge</p>
<p align="center">
  <a href="https://interaction-symphonyai.github.io/InteractionGym/">Project page</a> ·
  <a href="https://interaction-symphonyai.github.io/InteractionGym/#synthesis">Data synthesis</a> ·
  <a href="docs/InteractionGym.pdf">Technical report</a> ·
  <a href="#generate-a-demo">Generate a demo</a> ·
  <a href="#quick-start-no-gpu">Quick start</a> ·
  <a href="#environments">Environments</a> ·
  <a href="#documentation">Documentation</a>
</p>

**InteractionGym (IG)** lets a simulated user listen to an agent, see what it does and change the task while it acts. A caller can catch a duplicated filename before export or ask a robot to put the milk back while it is still holding the carton.

<a href="https://interaction-symphonyai.github.io/InteractionGym/#showcase"><img src="docs/media/demos/showcase.gif" alt="Watch the 3-minute showcase of computer use, phone use, gameplay, robot manipulation and humanoid juggling" width="100%"></a>

<p align="center">
  <a href="https://interaction-symphonyai.github.io/InteractionGym/#showcase"><b>▶ Watch the showcase · 3:21</b></a> &nbsp; · &nbsp;
  <a href="https://interaction-symphonyai.github.io/InteractionGym/media/showcase.mp4">1080p MP4 · 43 MB</a> &nbsp; · &nbsp;
  <a href="demo/media/showcase.vtt">English transcript</a>
</p>

## Demos

Select a timestamp to watch a chapter or open its recipe to [generate your own demo](#generate-a-demo).

| Start | Environment | What changes while the agent acts | Recipe |
|---|---|---|---|
| [00:03](https://interaction-symphonyai.github.io/InteractionGym/#computer) | Computer use · OSWorld | The caller interrupts a Calc-to-Writer task to export a receipt. They catch two filenames joined together, then help the agent save the table as a Word document. | [`cua.yml`](examples/demos/cua.yml) |
| [01:25](https://interaction-symphonyai.github.io/InteractionGym/#phone) | Phone use · Android | The caller spots a duplicate number, then changes the alarm from 6:45 to 6:15. | [`pua.yml`](examples/demos/pua.yml) |
| [01:51](https://interaction-symphonyai.github.io/InteractionGym/#game) | Gameplay · OpenTyrian | The caller warns the agent about its shields while it works towards 1,500 points. | [`gameplay.yml`](examples/demos/gameplay.yml) |
| [02:22](https://interaction-symphonyai.github.io/InteractionGym/#arm) | Robot arm · LIBERO | The arm lifts the milk. The caller asks for a soup can instead, specifies a 10 cm move, then gives permission to release it. | [`arm.yml`](examples/demos/arm.yml) |
| [02:58](https://interaction-symphonyai.github.io/InteractionGym/#g1) | Humanoid · Unitree G1 | The caller adds a third ball and asks the robot to count the next 15 catches. [Step through the motion](https://interaction-symphonyai.github.io/InteractionGym/#motion). | [`g1.yml`](examples/demos/g1.yml) |

The first chapter is an edited replay of a Qwen4-35B-A3B OSWorld run with new English dialogue. Both file checks passed in the source run. The other four chapters use scripted interactions. IG synthesised the voices with recorded references for the callers and mixed room acoustics and background noise into the audio. [Media credits](demo/README.md#licences)

### Generate a demo

After [installing IG](#install), run these commands from the checkout. The [13 demo recipes](examples/demos/README.md#pick-a-recipe) work offline with scripted speech and tool responses. No GPU, VM or model credentials are needed for this first step.

```bash
uv run ig run examples/demos/cua.yml --out runs/cua-replay
uv run ig run examples/demos/alarm.yml --out runs/alarm-demo
```

Open `runs/cua-replay/index.html` to explore the call, or read `episodes.jsonl` for all 85 tool calls and their timing. The alarm example also writes `runs/alarm-demo/decisions.jsonl`. At 4.5 seconds the assistant has heard only “Wait,” and stops speaking. At 5.5 seconds it has heard the full correction. The next tool call appears separately in `targets`.

**Choose what to generate.** Use a fresh `--out` directory for each configuration. The runner resumes completed episodes when you reuse a directory.

| Goal | How to run |
|---|---|
| Replay a fixed conversation | Use the recipe as above. A different seed keeps the scripted wording and actions. |
| Generate fresh actions in a local simulator | Add `--variant sim` to [gameplay](examples/demos/gameplay.yml) or [G1](examples/demos/g1.yml). [Set up the game or robot assets](examples/demos/README.md#game-and-robots) first. |
| Generate a new model-driven conversation | Use `--variant live` after [configuring the environment and services](examples/demos/README.md#run-with-an-environment). The arm recipe sends recorded commands to LIBERO. The alarm example is scripted only. |
| Add speech and room noise to a replay | Apply the [IG voice and room patches](examples/demos/README.md#speech-and-sound) with TTS endpoints and an optional caller reference. |

**Customize the user and assistant.** Preview the expanded prompts and settings without contacting a server. Then run the same configuration against a dedicated OSWorld machine with two episode seeds.

```bash
uv run ig run examples/demos/cua.yml --variant live --set user.tick_ms=500 --dump-config
uv run ig run examples/demos/cua.yml --variant live --set user.tick_ms=500 \
  --seeds 0,1 --out runs/cua-live
```

Edit `user.instructions` for the caller, `agent.extra_rules` for the assistant and `tasks.ids` for the tasks. `user.tick_ms` is the caller's decision interval. `agent.llm_ms` is the simulated cost of an assistant round. See [how to change a component](examples/demos/README.md#change-a-component) for reusable overrides.

**Export a video.** With Chrome and FFmpeg installed, build the player and record its timeline. Set `IG_CHROME` to the Chrome executable if it is outside the default macOS location.

```bash
uv run python -m interaction_gym.viewer.player runs/alarm-demo --speak none
uv run python -m interaction_gym.viewer.record runs/alarm-demo --fps 5 --jobs 1
```

The result is `runs/alarm-demo/videos/alarm-replay_s0.mp4`. This example is silent. To include recorded audio or screen frames, pass the same media-enabled run directory to both commands, such as `runs/cua-live`. [Export details](examples/demos/README.md#export-a-video) cover audio, resolution and selecting an episode.

### Data synthesis

[Switch between two timelines](https://interaction-symphonyai.github.io/InteractionGym/#synthesis) to see how IG pairs the information available at each decision with the assistant’s next action.

| Example | What to watch for | Animation | Still |
|---|---|---|---|
| [Alarm service](https://interaction-symphonyai.github.io/InteractionGym/#synthesis) · [recipe](examples/demos/alarm.yml) | The user and assistant decide at different intervals. The assistant stops when it hears “Wait” and edits the alarm after hearing the full correction. | [GIF](demo/media/synthesis/alarm.gif) | [SVG](demo/media/synthesis/alarm.svg) |
| [OSWorld · Computer use](https://interaction-symphonyai.github.io/InteractionGym/#synthesis-cua) · [recipe](examples/demos/vscode.yml) | The assistant opens the VS Code command palette before the first request ends. The user interrupts the reply to ask for Auto Save. | [GIF](demo/media/synthesis/osworld.gif) | [SVG](demo/media/synthesis/osworld.svg) |

### Original recordings

<details>
<summary>Watch the four original task runs separately · Qwen4-35B-A3B on Isambard-AI</summary>

In these four calls, Qwen4-35B-A3B plays both the assistant and a simulated caller who can see the shared screen or camera view. Each world checks its own goal. Select a sped-up preview to watch the full recording. The computer and phone calls include audio.

<table>
<tr>
<td width="50%" valign="top">
<a href="docs/media/demos/cua.mp4"><img src="docs/media/demos/cua.gif" alt="Computer use: an OSWorld session call" width="100%"></a>
<b>Computer use (CUA)</b> · The caller asks the assistant to move a Calc sheet into Writer, then save a receipt as a PDF. The caller changes the filename mid-task and catches a duplicate name in the save dialog. OSWorld · 138 s · 85 tool calls.
</td>
<td width="50%" valign="top">
<a href="docs/media/demos/phone.mp4"><img src="docs/media/demos/phone.gif" alt="Phone use: an Android session call" width="100%"></a>
<b>Phone use</b> · The caller supplies a contact name when asked, catches a repeated phone number, then changes an alarm from 6:45 to 6:15. The dot marks the assistant's touch. Android 17 on Cuttlefish · 108 s.
</td>
</tr>
<tr>
<td width="50%" valign="top">
<a href="docs/media/demos/rua.mp4"><img src="docs/media/demos/rua.gif" alt="Robot use: a humanoid juggling three balls" width="100%"></a>
<b>Robot use (RUA)</b> · A simulated Unitree G1 juggles three balls. The assistant receives a camera frame and a readout every 100 ms of simulated time and chooses when to throw or catch. MuJoCo · 15+ catches.
</td>
<td width="50%" valign="top">
<a href="docs/media/demos/game.mp4"><img src="docs/media/demos/game.gif" alt="Game play: Tyrian with a caller shouting tips" width="100%"></a>
<b>Game play</b> · The caller asks for 1,500 points and now and then shouts a tip ("Grab that power-up!", "Shoot the big one!"), which the assistant follows. The assistant looks and acts every 200 ms of game time. Shot down at 1,090 points, it tells the caller, and the call ends. OpenTyrian · frame-by-frame simulation.
</td>
</tr>
</table>

</details>

For turn-by-turn analysis, [listen to a scored call](https://interaction-symphonyai.github.io/InteractionGym/#episodes), [inspect an episode](https://interaction-symphonyai.github.io/InteractionGym/examples/) or follow a shared browser session in [OpenApps](https://interaction-symphonyai.github.io/InteractionGym/openapps/) or [AutoWebWorld](https://interaction-symphonyai.github.io/InteractionGym/autowebworld/).

## How it works

1. **Schedule events on one clock.** Speech, frames, tool results and physical actions share a virtual timeline. Give an offline policy a fixed decision interval for data synthesis, or count inference time and let the world advance between decisions. [Compare two interruption policies](https://interaction-symphonyai.github.io/InteractionGym/#arch).
2. **Compose the interaction from plugins.** A [YAML bundle](#configuring-a-run) selects the user, agent, environment and scorers. Each environment defines what its actions can do, including whether an operation can be interrupted.
3. **Keep the evidence together.** Each [episode](#output-data) records what the participants heard and saw, what the agent did and how the world changed. Replay it in the viewer or process the JSONL for data synthesis and evaluation.

## Environments

| Interaction | What changes during the episode | Start here |
|---|---|---|
| Full-duplex dialogue | The caller reacts to the words heard so far, even while the agent is speaking. | [User modes](examples/user_modes.py) · [Roles](docs/ROLES.md) |
| Tools and services | A request can change while a lookup is pending. Either participant can have tools. | [Tool examples](examples/tools_demo.py) · [Add a backend](#adding-your-own-tool-environment) |
| Computer and phone use (CUA / PUA) | The caller sees the result of a click, corrects a value or asks for the next step. | [Toy phone](src/interaction_gym/cua/adapters/toy.py) · [Desktop and phone](examples/cua_demo.py) |
| Robot use (RUA) | Objects keep moving during the time charged to each decision. | [Manipulation](src/interaction_gym/bundles/robot_voice_mujoco.yml) · [Catch](examples/catch_demo.py) · [Juggle](examples/juggle_demo.py) |
| Games | A caller can give instructions or play alongside the agent. | [Cooperative cooking](src/interaction_gym/bundles/cua_overcooked.yml) · [Tyrian](src/interaction_gym/bundles/cua_tyrian.yml) |

For a new service, implement `ToolBackend`. For a world with a screen or camera, implement [`CUAEnv`](src/interaction_gym/cua/adapter.py) to expose observations, actions and a state checker. [`CUABackend`](src/interaction_gym/cua/backend.py) connects that world to the same tool interface. See the [adapter implementations](src/interaction_gym/cua/adapters/), [clock and caller notes](docs/notes/CUA_DUPLEX.md) and [Android VM setup](docs/notes/CUA_ANDROID_VM.md).

## Install

Use Python 3.12 with [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/williamLyh/InteractionGym
cd InteractionGym
uv sync --locked
```

Run `uv run pytest -q` to check the installation. The quick start uses the base install. For optional model servers, benchmark loaders and simulators, see [Getting started](docs/GETTING_STARTED.md) and the [extras in pyproject.toml](pyproject.toml).

## Quick start (no GPU)

Run two versions of a weather call and a toy phone session. These examples need no model server, API key or device emulator.

```bash
uv run ig run minimal --out runs/minimal
uv run ig run minimal --set agent.yield_after=null --out runs/continue
uv run ig run cua --out runs/phone
```

Open `index.html` in each output directory to inspect the timeline, or read `episodes.jsonl` for the underlying records.

- **Weather call.** At 4.0 s the caller interrupts with “Sorry, I meant the day after tomorrow.” In `runs/minimal` the agent stops at 4.2 s. In `runs/continue` it finishes the forecast for the wrong day at 7.094 s. Compare the `outcome` for turn `u1` in `eval.scores.events`.
- **Toy phone.** Open the staged contact-and-alarm episode in `runs/phone`. The caller asks for a contact first, then requests an alarm on the same phone. In `episodes.jsonl`, inspect the actions and results under `turns[].tool_calls`.

The weather bundle replays the correction at a fixed time. For a caller that decides when to interrupt based on the agent's words, try [`examples/minimal.py`](examples/minimal.py). [`examples/user_modes.py`](examples/user_modes.py) compares three caller policies with fake models.

```bash
uv run python examples/minimal.py --html runs/reactive.html
uv run python examples/user_modes.py --html runs/user_modes.html
```

### The interaction loop

<details>
<summary>Step through one episode in Python</summary>

This standalone example uses a replayed caller and a scripted agent. The policy acts every 200 ms. The simulator delivers events at their own timestamps between decisions.

```python
import asyncio
from interaction_gym import AgentSpec, Env, Task
from interaction_gym.agents import CannedAgent
from interaction_gym.traj import episode, save
from interaction_gym.user import ReplayUser

async def main():
    user = ReplayUser([
        {"t": 0, "text": "What is the weather like tomorrow?"},
        {"t": 4000, "text": "Sorry, I meant the day after tomorrow."},
    ])
    spec = AgentSpec(chunk_ms=200)
    env = Env({"user": user}, spec, max_ms=30_000, end_idle_ms=3000)
    agent = CannedAgent([
        "Tomorrow will be sunny with a high of twenty four degrees and a light breeze.",
        "The day after tomorrow looks rainy.",
    ], spec)

    obs = await env.reset(Task(id="weather"), seed=0)
    done = False
    while not done:
        obs, reward, done = await env.step(agent.act(env.t, obs))
    save([episode(env, "weather")], "runs/episodes.jsonl")

asyncio.run(main())
```

</details>

## Configuring a run

A bundle selects plugins by name and configures each instance in a row with an `id`, `plugin` and `config`. [`core.yml`](src/interaction_gym/bundles/core.yml) sets up the environment, controlled role, scorers, output writers and driver. [`minimal.yml`](src/interaction_gym/bundles/minimal.yml) adds the user, agent and tasks. [`cua.yml`](src/interaction_gym/bundles/cua.yml) also adds a phone and a tool node. The resolver checks configuration types and dependencies before building the run.

Each episode stores the resolved settings in `meta.config`. The seed controls simulator sampling and the kernel orders simultaneous events deterministically. Repeating a live run also depends on the initial world, model responses and timing. See [record and replay](tools/parity/) for comparing runs with fixed model responses.

```bash
uv run ig bundles                                        # the built-in bundles: fdb2, fdb3, audiomc, fdb_baseline, sop_calls, minicpmo_suite, tau, ...
uv run ig plugins [kind]                                 # every plugin with its config fields
uv run ig run fdb3 --out runs/fdb3 --seeds 0,1 --limit 20       # a benchmark: both arms, concurrent, resumable from --out
uv run ig run fdb3 --set controlled.chunk_ms=100 --patch my.yml # change one key, or replace whole rows by id
uv run ig report fdb3 --out runs/fdb3                    # the post-hoc report: judges, tables, pages (ig prepare: a benchmark's preparation stage)
```

A bundle contains a YAML list of operations or a set of named lists such as `default`, `sim` and `live`. Select a list with `--variant`. A patch with an `id` and `config` replaces that row’s configuration. Use `set` to update individual fields.

```yaml
- extends: core
- insert:
    - {id: user, plugin: role/replay, config: {stream: user.speech, turns: [{t: 0, text: "Hi"}]}}
    - {id: agent, plugin: agent/canned, config: {replies: ["Hello"]}}
    - {id: tasks, plugin: task/inline, config: {tasks: [{id: t1}]}}
- id: env
  config: {max_ms: 60000}
```

A plugin is a factory with a name, its requirements and a validated config. Third-party packages register theirs through the entry point group `interaction_gym.plugins`:

```python
from dataclasses import dataclass
from interaction_gym.plugins import plugin

@dataclass
class EchoConfig:
    prefix: str = "You said: "            # every field is a config key; unknown or mistyped keys fail at load

@plugin("agent", "echo", requires=("controlled",), config=EchoConfig)
def echo(ctx, cfg: EchoConfig):
    """Repeats the user."""               # what `ig plugins` shows
    return lambda seed: EchoAgent(ctx["controlled"].spec, cfg.prefix)
```

The `examples/*.py` scripts still run and are the bundles' references: every benchmark bundle was checked against its script frame for frame, on fakes in the test suite and on the real model servers (the record / replay proxy in [tools/parity/](tools/parity/); what the runs caught is in [docs/ARCHITECTURE.md §8](docs/ARCHITECTURE.md)). The design — layers, the seams, the clock, kernel rules — is [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md); roles and per-speaker standards are [docs/ROLES.md](docs/ROLES.md).

## Output data

Each episode is one JSON record (trajectory schema v1). A run is a JSONL file with one episode per line, and audio is kept in a shared, content-addressed media store that the episodes reference.

| | |
|---|---|
| [docs/FORMAT.md](docs/FORMAT.md) | field reference: `meta` (task, env context, user simulation, agent), `background`, `turns`, `tool_calls`, media references, `eval` (scores, reward) |
| [docs/trajectory.schema.json](docs/trajectory.schema.json) | JSON Schema for one episode; [docs/format_example.json](docs/format_example.json) is an example |
| [docs/AGENT_TRACE.md](docs/AGENT_TRACE.md), [docs/agent_trace.schema.json](docs/agent_trace.schema.json) | optional companion `agent_traces.jsonl`: the agent server's per-unit tokens |

```python
from interaction_gym.traj import load
episodes = load("runs/minimal/episodes.jsonl")
print(episodes[0]["eval"]["scores"]["events"])
```

## With real models

<details>
<summary>Connect speech, tool-calling and duplex models</summary>

For a generated caller with a consistent voice, connect a chat model, a speech synthesiser and a voice cloning service. The MiniCPM-o example uses a [local duplex server](#local-duplex-serving-with-vllm-omni). For an agent that watches and operates a screen, see [`examples/cua_demo.py`](examples/cua_demo.py) and its [`cua_live` bundle](src/interaction_gym/bundles/cua_live.yml).

```bash
export IG_LLM_URL=http://localhost:8000/v1 IG_TTS_URL=http://localhost:8001/v1 IG_CLONE_URL=http://localhost:8005/v1
uv run python examples/live_user.py --html runs/live_user.html              # LLM + TTS user, scripted agent

uv sync --extra vllm-omni
IG_AGENT_URL='ws://localhost:8010/v1/realtime?duplex=1' IG_MODEL_DIR=/path/to/models \
  uv run python examples/minicpmo_suite.py --out runs/suite                 # MiniCPM-o 4.5 as the agent
uv run ig run minicpmo_suite --out runs/suite --seeds 0,1,2                 # the same run as a bundle (minicpmo_suite_chat, sop_calls: see `ig bundles`)
```

With the OpenAI API instead (key in `$OPENAI_API_KEY`; costs money, and results depend on this machine's network — see [Getting started](docs/GETTING_STARTED.md#an-openai-realtime-model-as-the-agent)):

```bash
IG_LLM_URL=https://api.openai.com/v1 IG_LLM_MODEL=gpt-5.4-mini \
  uv run python examples/live_user.py --html runs/live_user.html             # user's words from OpenAI, voice from local TTS
uv sync --extra vllm-omni                                                    # websockets, for the Realtime agent
uv run python examples/openai_realtime_demo.py --html runs/openai_realtime.html  # gpt-realtime as the agent, all-OpenAI user
uv run ig run openai_realtime --out runs/openai_realtime                     # the same as a bundle (--set agent.model=gpt-realtime)
uv run python examples/openai_realtime_checks.py                             # live checks: barge-in, backchannel, tools, VAD modes
```

Notes:
- **MiniCPM-o output.** By default MiniCPM-o runs Thinker-only, with text output timed at speaking rate; `--audio-out` gives real speech.
- **vLLM-Omni patch.** See [local duplex serving](#local-duplex-serving-with-vllm-omni) for the pinned MiniCPM-o setup.
- **Serving.** A reference deployment for one 8-GPU host is in [examples/serving/](examples/serving/), and the details are in [docs/agent_server.md](docs/agent_server.md).
- **Several duplex servers.** A duplex server serves one Thinker on one GPU; `python -m interaction_gym.agent_proxy --backends ws://...,ws://...` puts one address in front of several and pins each session to the server with the fewest open sessions.

### Local duplex serving with vLLM-Omni

The pinned MiniCPM-o setup below uses the six-part IG patch for `vllm-omni==0.31.0rc1`. A source checkout at `02895a0b2` with `vllm==0.34.0` uses a three-part patch for token tracing, Qwen3-Omni and Thinker-only sessions. The [patch guide](patches/vllm-omni/README.md) lists the supported combinations.

```bash
python3.12 -m venv ~/envs/omni
~/envs/omni/bin/pip install vllm==0.31.0 vllm-omni==0.31.0rc1
~/envs/omni/bin/pip install nvidia-cuda-nvcc==13.0.88 nvidia-cuda-crt==13.0.88 nvidia-nvvm==13.0.88   # CUDA JIT pins, see the patch README
python3 scripts/apply_vllm_omni_patch.py --python ~/envs/omni/bin/python      # --status to check, --revert to undo
```

Reapply the matching patch after reinstalling vLLM-Omni. Use `--status` to check the installation.

</details>

## Adding your own tool environment

<details>
<summary>Implement a Python function or a stateful tool backend</summary>

Tools are one more node in the env. A `ToolWorld` node runs the calls, delivers each result after a simulated latency, and forks its state with the episode. A tool environment plugs into it through a `ToolBackend` adapter. The agent calls on the `policy.tool_call` stream and hears results on `tool.result`, at the simulated time they arrive, so it can keep talking (or be interrupted) while a call is pending.

**1. Plain Python functions.** The schema comes from the signature and docstring. A `state` argument is the episode's own copy of the world: changes stay inside the episode, and every fork gets its own copy. An exception becomes an error result for the agent, not a crash.

```python
from interaction_gym import AgentSpec, Env, Task
from interaction_gym.tools import RESULT, FunctionBackend, ToolWorld, tool_log

def find_order(state: dict, order_id: str) -> dict:
    """Look up an order by its id."""
    return state["orders"][order_id]

def cancel_order(state: dict, order_id: str, reason: str = "") -> dict:
    """Cancel an order that has not shipped yet."""
    order = state["orders"][order_id]
    if order["status"] == "shipped":
        raise ValueError("already shipped")
    order["status"] = "cancelled"
    return order

shop = FunctionBackend({"find_order": find_order, "cancel_order": cancel_order},
                       instructions="Confirm with the user before cancelling.", name="shop")
tools = ToolWorld(shop, latency_ms=lambda call: 1500 if call.name == "find_order" else 300)
task = Task(id="cancel-1", initial_state={"orders": {"A7": {"status": "processing"}}})
spec = AgentSpec(chunk_ms=200, obs=("user.speech", RESULT["agent"]))   # the agent must observe tool results
env = Env({"user": user, "tools": tools}, spec, max_ms=120_000)
```

At `reset` the agent receives a `Session` on the `session` stream, with the instructions and tool schemas. `CascadedAgent` passes them to its LLM as OpenAI tools.

**2. Score the episode.** `tool_log(env.log)` returns `(time, caller, call, result)` for every call. Turn it into a reward and pass it to `episode(env, ..., reward={"total": r, "parts": {...}})`:

```python
calls = [(c.name, c.arguments, r) for _, caller, c, r in tool_log(env.log) if caller == "agent"]
r = float(any(name == "cancel_order" and args.get("order_id") == "A7" and res and not res.error
              for name, args, res in calls))
```

**3. Any other system** (an MCP server, a REST API, an existing benchmark): subclass `ToolBackend`.

```python
import json
from interaction_gym.tools import ToolBackend, ToolResult, ToolSpec

class CRMBackend(ToolBackend):
    name, description = "crm", "Customer records"

    def tools(self, caller="agent"):          # the schemas this caller may use ("agent" or "user")
        return [ToolSpec("get_customer", "Look up a customer.",
                         {"type": "object", "properties": {"email": {"type": "string"}}, "required": ["email"]})]

    def reset(self, task, rng):               # per-episode state; keep everything mutable in it
        return {"customers": dict(task.initial_state["customers"])}

    async def call(self, state, caller, call):
        c = state["customers"].get(call.arguments.get("email"))
        return ToolResult(call.id, call.name, json.dumps(c) if c else "not found", error=c is None)
```

Optional hooks:
- `instructions(caller)`: a policy text for the prompt.
- `context(caller, state)`: what the agent may know up front, such as an account overview. Anything it should have to look up stays out.
- `fork(state, n)`: how to copy the state. The default is a deep copy.
- `evaluate(task, log)`: the backend's own outcome reward.

**Options.**
- **Several services.** `ToolWorld({"shop": shop, "crm": crm})` exposes their tools as `shop__find_order`, `crm__get_customer`, and so on. Backends with the same `state_group` share one world.
- **`mode="discover"`.** The agent starts with only a list of the services and three meta-tools (`list_services`, `search_tools`, `load_tools`), and loads a service before calling its tools. This is the realistic setting when there are many tools.
- **User-side tools.** `tools(caller="user")` lets the simulated user call tools too, on `user.tool_call`.
- **As a plugin.** Register the backend as `@plugin("tool", "crm", config=CRMConfig)` and a bundle runs it through `node/tool_world` (`{id: crm, plugin: tool/crm}`, `{id: tools, plugin: node/tool_world, config: {backends: [crm], latency_ms: 300}}`); plain functions go in as `tool/functions`. τ-bench (`tool/tau`) and FD-Bench v3's mock APIs (`tool/fdb3_mock`) are registered this way.

**Agent support.** `CascadedAgent` (ASR → tool-calling LLM → TTS), `TranscriptToolAgent` (the same without ASR: the LLM hears the user's transcript) and your own agents call tools. The vLLM-Omni duplex agent does not, because the duplex server takes no tool schemas.

**Worked examples.**
- [examples/tools_demo.py](examples/tools_demo.py): slow tools with filler speech, a user talking while a call is pending, error and retry, discover mode. It needs no GPU.
- Full adapters: [integrations/tau.py](src/interaction_gym/integrations/tau.py) (τ²-bench, with its official evaluator) and [integrations/automationbench.py](src/interaction_gym/integrations/automationbench.py) (47 simulated SaaS apps sharing one world).
- Computer use: [integrations/browsergym.py](src/interaction_gym/integrations/browsergym.py) drives a real Chromium page through BrowserGym (MiniWoB++ and other BrowserGym benchmarks): the caller says the task, the agent clicks and types, the benchmark's reward scores it. Every result carries a screenshot (`ToolResult.images`), saved with the trajectory and shown by the viewer. Example: [examples/browsergym_demo.py](examples/browsergym_demo.py).
- Shared screens: [integrations/screenshare.py](src/interaction_gym/integrations/screenshare.py) (the caller fills in a web page themselves; the agent watches the screen as video on `video.SCREEN` and listens, and has to catch the caller's slip before they submit) and [integrations/cobrowse.py](src/interaction_gym/integrations/cobrowse.py) (the agent operates the page for the caller on a screen both see: *drive* tasks, where the caller watches and corrects, and *handoff* tasks, where the caller types their own password and the agent has to see when it is in), on MiniWoB++ pages, on the desktop of everyday apps of [OpenApps](src/interaction_gym/integrations/openapps.py) (CC BY-NC) and on [AutoWebWorld](src/interaction_gym/integrations/autowebworld.py) sites (MIT; the tasks are ours). Examples: [screenshare_demo.py](examples/screenshare_demo.py), [cobrowse_demo.py](examples/cobrowse_demo.py), [openapps_demo.py](examples/openapps_demo.py), [autowebworld_demo.py](examples/autowebworld_demo.py); recorded episodes are on the site's co-browsing tabs.
- Collaborative coding: [integrations/colbench.py](src/interaction_gym/integrations/colbench.py) is ColBench Backend Programming, spoken: the caller holds the hidden reference function and answers questions with ColBench's own simulator prompt, the agent hands in the code with `submit_code` (never spoken), the hidden tests score it after the call. ColBench's code, prompts and data are CC BY-NC and are not part of this package (see the module). Example: [examples/colbench_demo.py](examples/colbench_demo.py).
- SOPs: [sop.py](src/interaction_gym/sop.py) is one structured source format for procedures (conditions combined with all / any / in-order, each asked or looked up, with what to do when it fails), the logic to check an agent against it, and pluggable formats for how the model reads it (`structured`, `list`, `code`, `mermaid`, or your own via `@register_format` or an entry point). [sop_task.py](src/interaction_gym/sop_task.py) makes spoken SOP tasks for agents that only talk, scored by an LLM report plus rules on the SOP tree. Example: [examples/sop_calls.py](examples/sop_calls.py) (restaurant, clinic and shop calls with MiniCPM-o 4.5). See [docs/SOP.md](docs/SOP.md).
- Following a procedure: [integrations/sopbench.py](src/interaction_gym/integrations/sopbench.py) is SOPBench (seven customer-service domains, 830 cases), spoken: the caller gives their details only when asked; the agent gets SOPBench's prompt and SOP (`structured`, `list` or `structured+order`) and must verify the SOP's conditions with function calls before it acts or declines; SOPBench's own verifier scores the calls and the final database. Its verdicts match SOPBench's released GPT-4o runs on 586 of 593 replayed cases. About two thirds of the cases are requests to decline, and doing nothing passes those, so report the two kinds separately. Example: [examples/sopbench_demo.py](examples/sopbench_demo.py).
- Design notes: [docs/DESIGN.md §2.5](docs/DESIGN.md#25-tool-calls-one-interface--adapters-toolspy-implemented).

</details>

## GPU tuner

<details>
<summary>Inspect the eight-GPU example and run the tuner</summary>

A run serves several models at once (the duplex agent, the user LLM, TTS and clone TTS), and **how the GPUs and session caps are split between them decides throughput far more than any single server setting**. A hand-written split typically leaves some services idle while the agent is the bottleneck. The tuner runs real episodes on the current layout, measures GPU util, queues and per-service wait time, and moves GPUs and session caps toward the measured load.

| on one 8× RTX 5090 host (measured) | episodes/hour | |
|---|---|---|
| hand-written layout | 447 | 1.00× |
| after the tuner (GPU split + session caps) | **788** | **1.76×** |
| session cap pushed too high (tuner rejects it) | 460, 24 failed | 1.03× |

Full table and setup: [docs/GPU_TUNER.md, "Why it matters"](docs/GPU_TUNER.md#why-it-matters-measured-effect). Re-tune when the models, the GPUs or the agent mode (Thinker-only vs `--audio-out`) change.

```bash
uv run python -m interaction_gym.gpu_tuner dry-run --rounds 6      # mock services: see what the loop does, no GPU
PYTHONPATH=src:. python examples/gpu_tuner.py loop --layout "agent=2/3/4/5,llm=0+1,tts=6,clone=7" --out runs/gpu_tuner
                                                                   # on the GPU host: measure the running layout, propose a better one
```

</details>

## Benchmarks

<details>
<summary>Run benchmarks with optional extras</summary>

```bash
uv sync --extra vllm-omni --extra fdbench
uv run ig prepare fdb2 --out runs/fdb2 && uv run ig run fdb2 --out runs/fdb2 && uv run ig report fdb2 --out runs/fdb2   # FD-Bench v2: reference scripts, both arms, report
uv run ig run fdb3 --out runs/fdb3 && uv run ig report fdb3 --out runs/fdb3            # FD-Bench v3, open vs closed loop (fdb3_natural, fdb3_duplex)
uv run ig run audiomc --out runs/audiomc && uv run ig report audiomc --out runs/audiomc   # Audio MultiChallenge (audiomc_cascaded)
uv run ig run fdb_baseline --set tasks.bench=easy_turn --out runs/easy_turn            # FD-Bench v1.0 / v1.5 (fdb), Easy Turn, HumDial
uv run python examples/fdb3_ab.py --help                                                # the scripts: the same runs, identical output
```

The repository ships loaders only, no benchmark data, and several datasets are non-commercial. See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) and [THIRD_PARTY.md](THIRD_PARTY.md). The release results are in [results/BENCHMARKS.md](results/BENCHMARKS.md).

</details>

## Documentation

| Guide | What you will find |
|---|---|
| [Technical report (PDF)](docs/InteractionGym.pdf) | Core design, implementation and an OSWorld data synthesis example |
| [Project page](https://interaction-symphonyai.github.io/InteractionGym/) · [Voice demos](https://interaction-symphonyai.github.io/InteractionGym/demo/) | Five video chapters, a timing comparison and interactive recordings in English and Mandarin |
| [Demo recipes](examples/demos/README.md) | Generate and record the showcase tasks, two synthesis examples and six voice calls, or run a [batch suite](examples/demos/README.md#batch-examples) |
| [GETTING_STARTED](docs/GETTING_STARTED.md) | install, extras, first episodes, real models, τ²-bench / AutomationBench |
| [DESIGN](docs/DESIGN.md) | the simulation model and its concepts |
| [ARCHITECTURE](docs/ARCHITECTURE.md) | kernel vs plugins, the seams, layered configuration, `ig run`, what the parity runs found |
| [ROLES](docs/ROLES.md) | roles: the controlled role, what each role perceives, standards per speaker, swapping sides |
| [SOP](docs/SOP.md) | procedures as a source format, the rendering formats, spoken SOP tasks and their judge |
| [FORMAT](docs/FORMAT.md) | output data: trajectory format, scoring ([schema](docs/trajectory.schema.json)) |
| [BENCHMARKS](docs/BENCHMARKS.md) | benchmark loaders, open vs closed loop, metrics |
| [agent_server](docs/agent_server.md), [AGENT_TRACE](docs/AGENT_TRACE.md) | agent-server protocol, token trace |
| [GPU_TUNER](docs/GPU_TUNER.md) | serving-layout tuner, measured speed-up |

## News

- **2026-12-22.** The new [project page](https://interaction-symphonyai.github.io/InteractionGym/) brings together five [demo chapters](#demos), a comparison of interruption policies and scored calls in English and Mandarin.
- **2026-12-21.** The [technical report](docs/InteractionGym.pdf) describes the simulation kernel, virtual clock and data synthesis pipeline through an OSWorld session. Four [original recordings](#original-recordings) recorded on Isambard-AI show the same interface across computers, phones, robots and games.
- **2026-11-23.** MiniCPM-o 4.5 gained input-clocked sessions in vLLM-Omni [#10788](https://github.com/vllm-project/vllm-omni/pull/10788). See the [patch guide](patches/vllm-omni/README.md) for supported bases.
- **2026-11-19.** vLLM-Omni merged [#8485](https://github.com/vllm-project/vllm-omni/pull/8485), the protocol IG uses to advance a duplex session in lockstep with the simulation clock.
- **2026-10-13.** vLLM-Omni merged the per-session audio feature extractor for MiniCPM-o [#8638](https://github.com/vllm-project/vllm-omni/pull/8638).

## Noise data

The Python package ships no noise bank. By default the simulated user's background ambience (home, office, car, cafe, street) is real
recordings from **DEMAND**: about 80 MB, fetched from Zenodo on first use into `~/.cache/interaction_gym/soundbank`.
Set `IG_SOUNDBANK` to use another directory, or `IG_SOUNDBANK=synthetic` to use the synthetic stand-ins. If the fetch
fails, the env falls back to synthetic noise. DEMAND is licensed CC BY-SA 3.0, so a bank derived from it is ShareAlike:

> J. Thiemann, N. Ito, E. Vincent, "The Diverse Environments Multi-channel Acoustic Noise Database (DEMAND)",
> ICA 2013, doi:[10.5281/zenodo.1227121](https://doi.org/10.5281/zenodo.1227121).

Noise events (coughs, doors, phones, horns ...) are synthetic by default. Recorded events come from **MUSAN** (Snyder,
Chen & Povey 2015, CC BY 4.0), in the optional full bank that `scripts/fetch_noise_banks.py` builds (an 11 GB
download). Third-party speech (someone talking nearby) is never synthesized: `scripts/add_speech_events.py` adds recordings of it to a bank. See [THIRD_PARTY.md](THIRD_PARTY.md) and [docs/FORMAT.md §4.2](docs/FORMAT.md).

## License

Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)), except the third-party material in [THIRD_PARTY.md](THIRD_PARTY.md). `extras/fdbench/` is a separate CC BY-NC 4.0 distribution and is not part of the `interaction-gym` package. The demo page in `demo/` carries third-party audio under its own licences ([demo/README.md](demo/README.md)).

## Citation

```bibtex
@misc{interactiongym2026,
  title  = {InteractionGym: Closed-Loop Simulation for Real-Time Omni Agents},
  author = {Liu, Yinhong},
  year   = {2026},
  url    = {https://github.com/williamLyh/InteractionGym}
}
```
