# Getting started

InteractionGym is a closed-loop simulator for full-duplex spoken agents. This guide goes from a fresh clone to a closed-loop episode against real models. Steps 1-3 need no GPU and no network access
beyond installing packages.

## 1. Install

Python 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/williamLyh/InteractionGym
cd InteractionGym
uv sync
uv run pytest -q          # all tests are deterministic; a few skip without optional extras
```

Optional extras:

| extra | for | install |
|---|---|---|
| `vllm-omni` | the vLLM-Omni duplex agent adapter (WebSocket client) | `uv sync --extra vllm-omni` |
| `tau` | τ²-bench tasks (Sierra's tau2-bench, pinned git commit) | see [τ²-bench and AutomationBench](#τ²-bench-automationbench-and-sopbench) |
| `automationbench` | AutomationBench tasks | see [τ²-bench and AutomationBench](#τ²-bench-automationbench-and-sopbench) |
| `fdbench` | Full-Duplex-Bench v1 / v1.5 / v2 / v3 loaders: the separate component `interaction-gym-fdbench` in `extras/fdbench`, **CC BY-NC 4.0 (non-commercial only)** | `uv sync --extra fdbench` (the dev group includes it) |

With pip: `pip install -e ".[vllm-omni]"`; `pip install ./extras/fdbench` for the Full-Duplex-Bench component.

## 2. A first offline episode

```bash
uv run python examples/minimal.py
```

A scripted user asks about tomorrow's weather; while the scripted agent answers, the user notices the wrong day and
interrupts (300 ms reaction time); the agent yields and answers again. The output is the event log (time, stream,
segment span, transcript), the reward, and response / yield latencies.

Things to try in `examples/minimal.py`: `AgentSpec(chunk_ms=80)` (a finer agent step), `CannedAgent(...,
yield_after=None)` (an agent that never yields), `streaming=True` (the agent emits its reply in chunks).

The same episode can be run from a configuration instead of a script. A run is a list of rows (`{id, plugin,
config}`), layered from bundles and patches; every part above the kernel is a plugin ([ARCHITECTURE.md](ARCHITECTURE.md)):

```bash
uv run ig run minimal --out runs/minimal                       # the built-in bundle: a replayed user, a canned agent
uv run ig run minimal --set controlled.chunk_ms=80 --set agent.yield_after=null --out runs/minimal-80
uv run ig run minimal --dump-config                            # the complete configuration the run would use
uv run ig plugins                                              # what can go in a row, with each plugin's config fields
```

Rows are patched by id (`--set row.key=value`, or a `--patch file.yml` with `- id: env` / `config: {...}` entries);
the resolved configuration and its digest are written into every episode's `meta.config`. The benchmark runs of
§5 are bundles too (`ig bundles`): `ig prepare fdb2` (its reference scripts), `ig run fdb2 --out runs/fdb2_ab`,
`ig report fdb2 --out runs/fdb2_ab` (the official judge and tables), the same for `audiomc` and `fdb3`
([BENCHMARKS.md](BENCHMARKS.md)).

## 3. The viewer

```bash
uv run python examples/minimal.py --html runs/minimal.html
uv run python examples/user_modes.py --html runs/user_modes.html
```

Open the pages in a browser: one row per episode variant, a timeline with every turn (click to play its audio when
there is any), the user simulation's settings, the environment context and the duplex scores. `user_modes.py`
compares the three kinds of user (replay, scripted, LLM-driven) on one scenario with fake LLM / TTS clients, so it
produces (synthetic) audio without any model.

Episodes are plain JSON ([FORMAT.md](FORMAT.md)): save them with `interaction_gym.traj.save`, rebuild a page
with `uv run python -m interaction_gym.viewer runs/*.json -o viewer.html`, and score them with
`interaction_gym.eval.scores(episode["turns"], end_ms=episode["meta"]["duration_ms"])`: one score per user
turn (did the agent do what the user expected, graded by latency when it took over: `eval.latency_score`, a
logistic with full score up to ~500 ms, 0.92 at 700 ms, 0.38 at 1 s; a reply within ~50 ms of the user's end is
penalised as too fast, `eval.reply_score`; docs/FORMAT.md §6.3).

## 4. A closed-loop episode with real models

You need an OpenAI-compatible chat LLM, a TTS server and a voice-cloning TTS server (e.g. vLLM and vLLM-Omni with
Qwen3-TTS CustomVoice and Base; see
[examples/serving/](../examples/serving/) for an example deployment). If they run on another machine, tunnel them:

```bash
ssh -N -L 8000:localhost:8000 -L 8001:localhost:8001 -L 8005:localhost:8005 <gpu-host>
```

Then run an LLM-driven user (its words from the LLM, its voice from the TTS) against a scripted agent:

```bash
IG_LLM_URL=http://localhost:8000/v1 IG_LLM_MODEL=<served LLM name> \
IG_TTS_URL=http://localhost:8001/v1 IG_CLONE_URL=http://localhost:8005/v1 \
  uv run python examples/live_user.py --html runs/live_user.html
```

`IG_TTS_MODEL` / `IG_TTS_VOICE` select another TTS model or voice (defaults: Qwen3-TTS 1.7B CustomVoice, voice
`vivian`). The user's first turn is synthesized with a neutral everyday-speech instruction and every later turn is
cloned from it by the clone TTS (`IG_CLONE_URL`, `IG_CLONE_MODEL`, default Qwen3-TTS 1.7B Base), so the user keeps one
voice, pace and manner for the whole call; each turn is also trimmed and loudness-normalised (`user.Voice`,
docs/FORMAT.md §4.1.2). A `Voice` with a TTS but no clone TTS raises; `Voice(tts, clone=False)` opts out. The page shows what the user said, when, and why it barged in. The same LLM decides, at each phrase boundary of the agent, whether the user listens, backchannels or cuts in (`LLMInterrupt` = `LLMListener`); a persona with `surroundings` (e.g. `{"profile": {"surroundings": "cafe"}}`) also gets random noises, asides and a matching background track — every one a labelled user turn on the page (docs/FORMAT.md §4.4).

**OpenAI instead of local servers.** Point a URL at `https://api.openai.com/v1` and put the key in
`$OPENAI_API_KEY`; the clients switch to the hosted API by its host (in code: `OpenAIChat.openai(model)`,
`OpenAISpeech.openai()`, `OpenAITranscribe.openai()`, `ToolChat.openai(model)`). For example, the user's words from
OpenAI and its voice still from the local TTS and clone TTS:

```bash
IG_LLM_URL=https://api.openai.com/v1 IG_LLM_MODEL=gpt-5.4-mini \
IG_TTS_URL=http://localhost:8001/v1 IG_CLONE_URL=http://localhost:8005/v1 \
  uv run python examples/live_user.py --html runs/live_user.html
```

Rate limits are retried, request fields only local servers take are not sent, `max_tokens` is sent as
`max_completion_tokens` (plus headroom for reasoning models), and a field a model refuses (`temperature` while it
reasons) is dropped with a warning; `meta` records `provider: openai` and what was not sent, and each client's `usage`
counts requests and tokens. OpenAI's TTS cannot clone: with it, use its preset voices
(`Voice(OpenAISpeech.openai(), voices=OPENAI_TTS_VOICES, clone=False)`), or keep a local clone TTS. A cascaded agent on
OpenAI parts still runs on the simulated clock (model calls happen while simulated time stands still; latency comes
from its `LatencyModel`), so episodes do not depend on network speed. Hosted calls cost money: they are made only by
runs you start.

**Noise.** The background ambience is recorded by default. On first use the env fetches the DEMAND recordings
(about 80 MB of range requests to Zenodo) into `~/.cache/interaction_gym/soundbank` (or `$XDG_CACHE_HOME/...`). It
prints one line naming the dataset, its licence and the directory, and reuses that bank afterwards. Parallel workers
share one download through a file lock. The fetch can take several minutes (Zenodo is slow per connection; the bank is ~100 MB on
disk), and the first episode waits for it, so on a server pre-build it (below). If the fetch fails (offline, a sandbox), the env warns once and uses the
synthetic stand-ins instead; an episode never fails for want of recordings.

| To | Do |
|---|---|
| pre-build the bank, e.g. on a server before a run | `uv run python -m interaction_gym.noisebank` |
| keep the bank somewhere else | `export IG_SOUNDBANK=/path/to/bank` |
| use only an existing bank, never download | `export IG_SOUNDBANK_FETCH=0` |
| use synthetic noise only (CI, tests) | `export IG_SOUNDBANK=synthetic`, or `Soundscape(bank=None)` |

Noise *events* (coughs, door slams, phone rings ...) stay synthetic unless the bank has recordings for them. The full
bank adds MUSAN events. Build it once: MUSAN is one 11 GB archive, of which only the noise part is kept; the bank is
about 115 MB, 16 kHz mono. Then point the env at it:

```bash
uv run python scripts/fetch_noise_banks.py --out ~/ig_soundbank      # downloads, then builds ~/ig_soundbank/bank
export IG_SOUNDBANK=~/ig_soundbank/bank                                # the default bank: ambience + events
```

You can also pass a bank directly: `UserSim(..., soundscape=Soundscape(bank="~/ig_soundbank/bank"))`. The
datasets' licences are in THIRD_PARTY.md: DEMAND is CC BY-SA 3.0, MUSAN CC BY 4.0.

## 5. A full-duplex model as the agent

With a vLLM-Omni duplex server for MiniCPM-o 4.5 (on `:8010`) as well:

```bash
uv sync --extra vllm-omni
IG_LLM_URL=http://localhost:8000/v1 IG_TTS_URL=http://localhost:8001/v1 \
IG_AGENT_URL='ws://localhost:8010/v1/realtime?duplex=1' IG_MODEL_DIR=/path/to/models \
  uv run python examples/minicpmo_agent.py --html runs/minicpmo_agent.html
```

This runs in realtime mode (works on stock vLLM-Omni). `--clock input` (lockstep), `--trace-tokens` and the
Thinker-only server need the patched vLLM-Omni (lockstep MiniCPM-o sessions are on upstream `main` since
2026-11-23, vllm-omni#8485 and #10788, but no release has them; the token trace and the Thinker-only path are not
upstream): install `vllm-omni==0.31.0rc1` (with `vllm==0.31.0`) and apply
`patches/vllm-omni/vllm_omni-0.31.0rc1-interactiongym.patch` (or a source checkout of `main` at `02895a0b2`
with `vllm==0.34.0` and the three-part patch next to it, see the patch README):

```bash
<env>/bin/pip install vllm==0.31.0 vllm-omni==0.31.0rc1 stepaudio2-minicpmo
<env>/bin/pip install nvidia-cuda-nvcc==13.0.88 nvidia-cuda-crt==13.0.88 nvidia-nvvm==13.0.88   # flashinfer's JIT needs nvcc = the CUDA runtime
c=<env>/lib/python3.12/site-packages/nvidia/cu13; ln -s lib $c/lib64; ln -s libcudart.so.13 $c/lib/libcudart.so  # its link step
python scripts/apply_vllm_omni_patch.py --python <env>/bin/python --dry-run
python scripts/apply_vllm_omni_patch.py --python <env>/bin/python
```

[patches/vllm-omni/README.md](../patches/vllm-omni/README.md) lists what the patch contains, its upstream PRs, the source-checkout
variant and `--revert`. For several personas, voice cloning
and the token-trace pages, see `examples/minicpmo_suite.py`.

The agent's output is **text only by default**, timed at `speech_cps` (11.3 characters per second for MiniCPM-o
4.5): `VllmOmniDuplexAgent(audio_out=False)`, served by a Thinker-only MiniCPM-o server (one GPU; the reference
deployment's default; needs the patch above). This is what every MiniCPM-o runner and
example in the repository does. `--audio-out` asks for the agent's real speech and needs the full two-GPU deployment
(`AGENT_LAYOUT=audio`); there, the first session after the server starts may return no audio (lazy initialisation):
run it twice or warm the server up first. Text-only runs are not bit-identical to audio runs (the deployments
differ at bf16 level from the first speak unit), their agent timing is an estimate, and their results are not
directly comparable with full-audio runs ([BENCHMARKS.md](BENCHMARKS.md), "Agent output").

Served model names default to the reference deployment's; override them with `IG_LLM_MODEL`, `IG_TTS_MODEL`,
`IG_CLONE_MODEL`, `IG_AGENT_MODEL` (see each example's docstring). `IG_MODEL_DIR` locates MiniCPM-o's reference
voice (`MiniCPM-o-4_5/assets/system_ref_audio.wav`; or set `IG_AGENT_REF_AUDIO`). An example deployment for one
8-GPU host is in [examples/serving/](../examples/serving/).

### An OpenAI Realtime model as the agent

```bash
OPENAI_API_KEY=... uv run python examples/openai_realtime_demo.py --model gpt-realtime-mini --html runs/openai_realtime.html
OPENAI_API_KEY=... uv run ig run openai_realtime --out runs/openai_realtime        # the same as a bundle (--set agent.model=gpt-realtime)
```

`OpenAIRealtimeAgent` (agents/openai_realtime.py) runs a `gpt-realtime*` model against the simulated user (here all on
OpenAI: gpt-5.4-mini for the words, gpt-4o-mini-tts for the voice). The API cannot be paused, but its turn detection
counts the audio it receives, not wall time, so the adapter sends the microphone at real-time pace and simply sends
nothing while the env stands still for the user simulator: the server never sees those pauses. A reply starts at the
simulated time the server began it plus the wall time its first audio took (the model's real latency, network
included); a reply that streams slower than real time is waited for rather than played with gaps
(`underrun="silence"` plays the gaps, as a live client would); user speech during a reply stops it and the server is
told how much was heard. Episodes take at least their own length in wall time (more while the user simulator
computes), are not reproducible, and cost money (`agent.usage`); use it for evaluation, not RL. Session tools work if
`AgentSpec.obs` includes `"tool.result"`. `examples/openai_realtime_checks.py` runs short scripted calls against the real
API and checks the adapter's part in each (barge-in cut and truncation, backchannel, tool round trip, `semantic_vad`,
`underrun="silence"`, `audio_format="pcmu"`).

> **Warning: the network is part of the measurement.** A Realtime agent's latency includes this machine's round trip
> to the API, and a slow link delays both the reply audio and the server's turn-detection events (they queue behind
> the audio over the WebSocket). The adapter compensates where it can — it waits for slow audio instead of playing
> gaps, and syncs with the server (barriers) while the user may be interrupting, so barge-ins are cut where the server
> detected them — but episodes then take longer, and first-audio latency still varies with the link
> (`audio_format="pcmu"` downloads 8x less, at telephone quality). Run comparisons
> from one well-connected machine, and check `agent.trace(...)["input_lag"]` (a warning is printed when a
> turn-detection event arrives more than 1 s late).

## τ²-bench, AutomationBench and SOPBench

τ²-bench (Sierra's tau2-bench, MIT; not the unrelated `tau2` package on PyPI) is installed from git at a pinned
commit (`5bfa7e3`); its domain data is read from a checkout:

```bash
git clone --depth 1 https://github.com/sierra-research/tau2-bench third_party/tau2-bench   # data (or set TAU2_DATA_DIR)
uv sync --extra tau
uv run python examples/tau_mock.py --html runs/tau_mock.html
uv run ig run tau --out runs/tau_mock                      # the same as a bundle (--set tools.latency_ms=1500 for slow tools)
```

AutomationBench ([Zapier, MIT](https://github.com/zapier/AutomationBench)): business workflows across 47 simulated
SaaS apps, scored on the end state of the world; the simulator is local Python. Loaded from a checkout (tested at
v1.0.6; it declares Python ≥ 3.13, the parts used run on 3.12):

```bash
git clone --depth 1 https://github.com/zapier/AutomationBench third_party/automationbench   # or set AUTOMATIONBENCH_PATH
uv sync --extra automationbench
uv run python examples/automationbench_demo.py --html runs/automationbench_demo.html
```

SOPBench ([Li et al. 2025](https://arxiv.org/abs/2503.08669); code MIT, data CC BY 4.0): seven customer-service domains
whose SOPs say what to verify, with which functions and in which order, before a service action may run (830 cases,
about two thirds to decline). Loaded from a checkout; it needs no extra packages and no API key (tested at `8790ed7`):

```bash
git clone --depth 1 https://github.com/Leezekun/SOPBench third_party/sopbench   # or set SOPBENCH_PATH
IG_LLM_URL=http://localhost:8000/v1 uv run python examples/sopbench_demo.py --domains bank hotel --n 20   # text level
```

`--format structured | list | structured+order` sets how the SOP is written in the agent's prompt. Report the cases to
carry out and the cases to decline separately (the demo prints both): an agent that makes no call at all passes every
case to decline under SOPBench's verifier.

## Next

- [DESIGN.md](DESIGN.md): the simulation model and its design choices
- [ARCHITECTURE.md](ARCHITECTURE.md): kernel vs plugins, layered configuration, the migration plan
- [FORMAT.md](FORMAT.md): the trajectory format
- [BENCHMARKS.md](BENCHMARKS.md): benchmark loaders, open- vs. closed-loop evaluation
- [GPU_TUNER.md](GPU_TUNER.md): splitting GPUs between agent, user LLM and TTS
