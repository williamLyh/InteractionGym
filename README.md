# InteractionGym: closed-loop simulation for full-duplex spoken agents

InteractionGym is a set of closed-loop environments for **training and evaluating full-duplex spoken agents**. The agent listens and speaks at the same time. A simulated user reacts to what it actually hears: it answers, interrupts, backchannels, pauses, and talks to someone else in the room. Agents are evaluated, and can be trained with online RL, against that user instead of fixed recordings.

- **Virtual-time simulation.** Episodes are exact and reproducible, and can run faster than real time, including input-clocked lockstep with full-duplex models served by [vLLM-Omni](https://github.com/vllm-project/vllm-omni).
- **LLM + TTS simulated users.** Model-decided backchannels, barge-ins and pauses come from a structured persona, in English or Chinese; the persona's surroundings set the recorded room ambience, noises and remarks to someone nearby. Every user behaviour is a labelled, scored turn.
- **Built-in pieces.** A trajectory format with a JSON Schema, one rule-based score per user turn (usable as metric and reward), an HTML viewer, benchmark loaders run open and closed loop, [pluggable tool environments](#adding-your-own-tool-environment), and a GPU tuner for serving layouts.
- **A kernel and plugins.** The kernel moves timestamped frames between nodes on a deterministic simulated clock and writes the trajectory. Roles, behaviours, model backends, tools, tasks, scorers, sinks and drivers are plugins, composed from layered YAML bundles ([`ig run`](#runs-are-compositions-ig-run)); the resolved configuration is written into every episode, so a run is reproducible from that file alone.

Status: research code, version 0.1.0; APIs may still change. **Project page, demo and example episodes:** https://yinhongliu.com/InteractionGym/ (source in [demo/](demo/))

## Demos: an agent that talks and acts at once

A simulated caller talks to an assistant while the assistant works a machine they both see: a computer, a phone, a robot, a game. The caller watches the shared screen, adds requests mid-task, corrects slips it sees, and hangs up when it is done; the task's own checker decides success. All four are closed-loop calls with Qwen4-35B-A3B on both sides (the assistant with vision and tools, the caller with eyes on the screen), run in simulated time on Isambard-AI. Each preview is sped up; click it for the full call (MP4; the CUA and phone calls have sound). The environments behind them are the `cua` adapters (`interaction_gym.cua.adapters`: `osworld`, `cuttlefish`, `juggle`, `tyrian`; notes in [docs/notes/CUA_DUPLEX.md](docs/notes/CUA_DUPLEX.md) and [docs/notes/CUA_ANDROID_VM.md](docs/notes/CUA_ANDROID_VM.md)).

<table>
<tr>
<td width="50%" valign="top">
<a href="docs/media/demos/cua.mp4"><img src="docs/media/demos/cua.gif" alt="Computer use: an OSWorld session call" width="100%"></a>
<b>Computer use (CUA)</b> · OSWorld Ubuntu VM. "Move this Calc sheet into a Writer table", then a receipt photo to PDF, renamed mid-call (receipt.pdf → receipt_v2.pdf); the caller sees the doubled name in the save box and the ODF format, and talks it through. Checker pass, 138 s, 85 tool calls; the VM is paused while the models think.
</td>
<td width="50%" valign="top">
<a href="docs/media/demos/phone.mp4"><img src="docs/media/demos/phone.gif" alt="Phone use: an Android session call" width="100%"></a>
<b>Phone use</b> · Android 17 (AOSP Cuttlefish) under QEMU, paused with its clock. The caller withholds the name until asked, spots a doubled phone number on the screen and has it fixed, then asks for an alarm and changes 6:45 to 6:15. Checker pass, 108 s; the glowing dot is the assistant's touch.
</td>
</tr>
<tr>
<td width="50%" valign="top">
<a href="docs/media/demos/rua.mp4"><img src="docs/media/demos/rua.gif" alt="Robot use: a humanoid juggling three balls" width="100%"></a>
<b>Robot use (RUA)</b> · A Unitree G1 juggles a three-ball cascade in MuJoCo. Qwen4 sees a camera picture and a readout every 100 ms of simulated time and arms, throws and feeds with its hands' skills; the world waits while it thinks. 15+ catches: done.
</td>
<td width="50%" valign="top">
<a href="docs/media/demos/game.mp4"><img src="docs/media/demos/game.gif" alt="Game play: Tyrian with a caller shouting tips" width="100%"></a>
<b>Game play</b> · Tyrian (OpenTyrian, stepped frame by frame). "Get me 1500 points": the assistant flies on a 200 ms decision chunk while the caller, watching like a friend on the couch, shouts tips ("Go left!", "Grab that!"). Score met; the caller says thanks and hangs up.
</td>
</tr>
</table>

## News

- **2026-12-21.** [Demos](#demos-an-agent-that-talks-and-acts-at-once) of an assistant that talks and acts at once, with Qwen4-35B-A3B as assistant and simulated caller: computer use (OSWorld VM), phone use (a rootless Android 17 Cuttlefish phone, paused with its clock under QEMU), robot use (a Unitree G1 juggling three balls in MuJoCo) and game play (Tyrian, with the caller shouting tips). The machine is held in lockstep with simulated time (at most ~7 s ahead over a call). The replay page is in English, with fixed screen : call shares (computer 6 : 4, phone 5 : 5) and a glowing touch point on phones. The environments are the `cua` adapters (`interaction_gym.cua.adapters`).
- **2026-11-23.** [vllm-project/vllm-omni#10788](https://github.com/vllm-project/vllm-omni/pull/10788) is merged: MiniCPM-o 4.5 opts into input-clocked sessions on vLLM-Omni `main` ([`7d0f18e7f`](https://github.com/vllm-project/vllm-omni/commit/7d0f18e7f)), so a stock `main` server now runs lockstep MiniCPM-o sessions. The patch is rebuilt on that base ([patches/vllm-omni/](patches/vllm-omni/README.md): main at `02895a0b2`, three parts left: token trace, Qwen3-Omni opt-in, Thinker-only sessions).
- **2026-11-19.** [vllm-project/vllm-omni#8485](https://github.com/vllm-project/vllm-omni/pull/8485) is merged: input-clocked (lockstep) duplex sessions, the server-side protocol InteractionGym's virtual-time simulation is built on, are now part of vLLM-Omni `main` ([`5363d0b5a`](https://github.com/vllm-project/vllm-omni/commit/5363d0b5a3378dffb7f095c6c9e2970bfeef2919)). Upstream has the protocol, not yet the models: no shipped model opts in, and the token trace and the Thinker-only path are still ours, so the [install below](#agent-server-vllm-omni--our-patch-required-for-full-duplex-agents) keeps the patch until a release contains #8485 and the opt-ins are upstream too (the next PRs).
- **2026-10-13.** [vllm-project/vllm-omni#8638](https://github.com/vllm-project/vllm-omni/pull/8638) is merged (MiniCPM-o's per-session audio feature extractor, in vllm-omni 0.32.0 and later).

## Install

Python 3.12 with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/williamLyh/InteractionGym && cd InteractionGym
uv sync && uv run pytest -q          # deterministic tests, no models or network
```

Optional extras are `vllm-omni`, `tau`, `automationbench` and `fdbench` (Full-Duplex-Bench, CC BY-NC 4.0). See [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md).

### Agent server: vLLM-Omni + our patch (required for full-duplex agents)

> [!IMPORTANT]
> Stock vLLM-Omni releases do **not** have what InteractionGym needs: lockstep (input-clocked) sessions, the token trace, Thinker-only MiniCPM-o, and the per-session feature-extractor fix. vLLM-Omni `main` has lockstep sessions with MiniCPM-o 4.5 since 2026-11-23 ([#8485](https://github.com/vllm-project/vllm-omni/pull/8485), [#10788](https://github.com/vllm-project/vllm-omni/pull/10788)), but no release carries them yet (0.34.0 was cut before), and the token trace and the Thinker-only path are not upstream, so a server still needs the patch. Either install `vllm-omni==0.31.0rc1` in its own environment and apply the six-part patch (below), or check out `main` at `02895a0b2` with `vllm==0.34.0` and apply the three-part patch ([patches/vllm-omni/README.md](patches/vllm-omni/README.md)).

```bash
python3.12 -m venv ~/envs/omni
~/envs/omni/bin/pip install vllm==0.31.0 vllm-omni==0.31.0rc1
~/envs/omni/bin/pip install nvidia-cuda-nvcc==13.0.88 nvidia-cuda-crt==13.0.88 nvidia-nvvm==13.0.88   # CUDA JIT pins, see the patch README
python3 scripts/apply_vllm_omni_patch.py --python ~/envs/omni/bin/python      # --status to check, --revert to undo
```

Three of the six parts are upstream now: the lockstep protocol ([vllm-omni#8485](https://github.com/vllm-project/vllm-omni/pull/8485), merged 2026-11-19), MiniCPM-o 4.5's opt-in ([#10788](https://github.com/vllm-project/vllm-omni/pull/10788), merged 2026-11-23; neither in a release yet) and the per-session feature extractor ([#8638](https://github.com/vllm-project/vllm-omni/pull/8638), in 0.32.0+). The token trace, the Qwen3-Omni opt-in (follow-up PRs, to be opened next) and the Thinker-only path are not. The patch for a source checkout of `main` at `02895a0b2` carries only those three; the 0.31.0rc1 patch keeps all six. Supported bases, CUDA pins and other install pitfalls: [patches/vllm-omni/README.md](patches/vllm-omni/README.md). Reinstalling vLLM-Omni removes the patch; apply it again.

## Quick start (no GPU)

```bash
uv run ig run minimal --out runs/minimal                      # the built-in bundle: a replayed user, a scripted agent; open the HTML in runs/minimal
uv run ig run minimal --set agent.yield_after=null --dump-config   # change one key; print the complete configuration the run would use
uv run python examples/minimal.py --html runs/minimal.html    # the same episode built by hand in Python (below)
uv run python examples/user_modes.py --html runs/user_modes.html   # the three user mechanisms (replayed, scripted, LLM-driven) on one scenario, fake models
```

```python
from interaction_gym import AgentSpec, Env
from interaction_gym.agents import CannedAgent
from interaction_gym.traj import episode, save

spec = AgentSpec(chunk_ms=200)                          # the agent acts every 200 ms of simulated time
env = Env({"user": user}, spec, max_ms=60_000)          # nodes: a simulated user, tools, ...
agent = CannedAgent(replies, spec)
obs, done = await env.reset(task, seed=0), False
while not done:
    obs, reward, done = await env.step(agent.act(env.t, obs))
save([episode(env, "ep-0")], "runs/episodes.json")      # view: python -m interaction_gym.viewer runs/*.json -o viewer.html
```

## Runs are compositions: `ig run`

Everything above the kernel is a plugin of one kind: `role`, `source`, `behaviour`, `backend`, `tool`, `node`, `agent`, `task`, `scorer`, `sink`, `report`, `driver`. A run is a list of rows `{id, plugin, config}`, layered: the `core` bundle (the two roles, the default behaviour library and standards, the model backends, the driver), a benchmark bundle on top of it, and your patches. Resolving validates every row (the plugin exists, its config fields are known and typed, the rows it requires are there) and orders the build; the resolved configuration goes into each episode's `meta.config` with a digest.

```bash
uv run ig bundles                                        # the built-in bundles: fdb2, fdb3, audiomc, fdb_baseline, sop_calls, minicpmo_suite, tau, ...
uv run ig plugins [kind]                                 # every plugin with its config fields
uv run ig run fdb3 --out runs/fdb3 --seeds 0,1 --limit 20       # a benchmark: both arms, concurrent, resumable from --out
uv run ig run fdb3 --set controlled.chunk_ms=100 --patch my.yml # change one key, or replace whole rows by id
uv run ig report fdb3 --out runs/fdb3                    # the post-hoc report: judges, tables, pages (ig prepare: a benchmark's preparation stage)
```

A bundle is a YAML list of operations; a patch replaces a row's config by id:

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
episodes = load("runs/episodes.json")          # list of dicts, as in the schema
```

## With real models

The user simulator needs OpenAI-compatible servers: a chat LLM, a TTS, and a voice-clone TTS (later user turns are cloned from the first). A full-duplex agent also needs a vLLM-Omni duplex server.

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
- **vLLM-Omni patch.** The agent server must run the patched vLLM-Omni from [Install](#agent-server-vllm-omni--our-patch-required-for-full-duplex-agents).
- **Serving.** A reference deployment for one 8-GPU host is in [examples/serving/](examples/serving/), and the details are in [docs/agent_server.md](docs/agent_server.md).
- **Several duplex servers.** A duplex server serves one Thinker on one GPU; `python -m interaction_gym.agent_proxy --backends ws://...,ws://...` puts one address in front of several and pins each session to the server with the fewest open sessions.

## Adding your own tool environment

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

## GPU tuner: run it before any large run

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

## Benchmarks

```bash
uv sync --extra vllm-omni --extra fdbench
uv run ig prepare fdb2 --out runs/fdb2 && uv run ig run fdb2 --out runs/fdb2 && uv run ig report fdb2 --out runs/fdb2   # FD-Bench v2: reference scripts, both arms, report
uv run ig run fdb3 --out runs/fdb3 && uv run ig report fdb3 --out runs/fdb3            # FD-Bench v3, open vs closed loop (fdb3_natural, fdb3_duplex)
uv run ig run audiomc --out runs/audiomc && uv run ig report audiomc --out runs/audiomc   # Audio MultiChallenge (audiomc_cascaded)
uv run ig run fdb_baseline --set tasks.bench=easy_turn --out runs/easy_turn            # FD-Bench v1.0 / v1.5 (fdb), Easy Turn, HumDial
uv run python examples/fdb3_ab.py --help                                                # the scripts: the same runs, identical output
```

The repository ships loaders only, no benchmark data, and several datasets are non-commercial. See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) and [THIRD_PARTY.md](THIRD_PARTY.md). The release results are in [results/BENCHMARKS.md](results/BENCHMARKS.md).

## Documentation

| | |
|---|---|
| [GETTING_STARTED](docs/GETTING_STARTED.md) | install, extras, first episodes, real models, τ²-bench / AutomationBench |
| [DESIGN](docs/DESIGN.md) | the simulation model and its concepts |
| [ARCHITECTURE](docs/ARCHITECTURE.md) | kernel vs plugins, the seams, layered configuration, `ig run`, what the parity runs found |
| [ROLES](docs/ROLES.md) | roles: the controlled role, what each role perceives, standards per speaker, swapping sides |
| [SOP](docs/SOP.md) | procedures as a source format, the rendering formats, spoken SOP tasks and their judge |
| [FORMAT](docs/FORMAT.md) | output data: trajectory format, scoring ([schema](docs/trajectory.schema.json)) |
| [BENCHMARKS](docs/BENCHMARKS.md) | benchmark loaders, open vs closed loop, metrics |
| [agent_server](docs/agent_server.md), [AGENT_TRACE](docs/AGENT_TRACE.md) | agent-server protocol, token trace |
| [GPU_TUNER](docs/GPU_TUNER.md) | serving-layout tuner, measured speed-up |

## Noise data

No audio is shipped. By default the simulated user's background ambience (home, office, car, cafe, street) is real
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
  title  = {InteractionGym: Closed-Loop Environments for Full-Duplex Spoken Agents},
  author = {Liu, Yinhong},
  year   = {2026},
  url    = {https://github.com/williamLyh/InteractionGym}
}
```
