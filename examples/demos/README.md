# Reproducing the demos

Start from the repository root with Python 3.12. The default variant of each example uses IG's simulation clock, scripted speech and recorded or illustrative tool responses. It runs offline with PyYAML. It does not produce video, interact with your desktop or measure a policy's success.

```bash
uv sync --locked
uv run ig run examples/demos/cua.yml --out runs/cua-replay
uv run ig run examples/demos/alarm.yml --out runs/alarm
uv run ig run examples/demos/cua.yml --variant live --dump-config
```

Open `runs/cua-replay/index.html` to inspect the conversation. In `episodes.jsonl` look at `turns`, the assistant's `tool_calls`, any `unsaid` speech and `meta.config` for the resolved rows and digest. Use a fresh output directory when changing parameters. The driver can skip completed episode IDs.

[Pick a recipe](#pick-a-recipe) · [Edit prompts and timing](#change-a-component) · [Connect a simulator](#run-with-an-environment) · [Add audio](#speech-and-sound) · [Export MP4](#export-a-video) · [Run a suite](#batch-examples)

## Pick a recipe

Click a filename for its exact timings, task settings, prompts and overrides. `--variant sim` runs the environment's reactive policy locally. `--variant live` connects the configured models or simulator. A live run can diverge from the recording. Changing the seed of a scripted run leaves the script intact.

| File | What the reference contains | Other variants |
|---|---|---|
| [cua.yml](cua.yml) | Calc → Writer, interrupted by a receipt export. 85 actions from Qwen4 run `e94b16e15c1e`, retimed from 138.2 to 82.4 s, English rewrite, compact results without screenshots or accessibility tables | live · OSWorld |
| [pua.yml](pua.yml) | Android 13 contact entry with approximate timing and a schematic Clock sequence, 06:45 → 06:15 | live · Cuttlefish |
| [gameplay.yml](gameplay.yml) | Recorded stick changes and score samples up to 1,525, seed 7. The film plays at 1.5× | sim, live · OpenTyrian |
| [arm.yml](arm.yml) | Milk → soup can, 17 relative moves in cm and radians plus one stop, retimed for the English edit | live · LIBERO with scripted actions |
| [g1.yml](g1.yml) | Recorded juggling commands with a staged conversation about adding a third ball. The actual task starts with a three-ball goal of 15 catches, seed 3 | sim, live · MuJoCo |
| [alarm.yml](alarm.yml) | Independent caller and assistant decision clocks, interrupted confirmation, alarm correction | scripted only |
| [vscode.yml](vscode.yml) | First 50 s of the desktop synthesis example, paraphrased with selected and schematic actions. Wrap at 50 columns and auto-save after 500 ms | live · OSWorld with staged cues |
| [a-clinic.yml](a-clinic.yml) | Clinic booking, seed 1 | live · MiniCPM-o |
| [b-housing.yml](b-housing.yml) | Short illustrative housing call, seed 0. The licensed recording and prompts stay in FD-Bench | live · FD-Bench v3, arm B |
| [c-checkup.yml](c-checkup.yml) | Mandarin health check, incomplete opening, seed 1 | live · MiniCPM-o |
| [d-parcel.yml](d-parcel.yml) | Mandarin parcel rescheduling, seed 1 | live · ASR, LLM, TTS and local tools |
| [e-news.yml](e-news.yml) | English technology news, seed 0 | live · MiniCPM-o |
| [f-bank.yml](f-bank.yml) | Mandarin bank call, seed 0 | live · ASR, LLM, TTS and local tools |

## Change a component

Each file is an ordinary `ig run` bundle. `--dump-config` expands inherited rows, environment settings and `!py` prompt constants without starting a simulator. Dynamic instructions such as the caller's current task and the machine's available tools are added during the episode. Inspect plugin fields and their defaults with `uv run ig plugins role`, `uv run ig plugins agent` or `uv run ig plugins task`.

```bash
uv run ig run examples/demos/pua.yml --variant live \
  --set 'tasks.values.contacts/add.name=Alex Rivera' \
  --set 'user.instructions=Speak English. Remind me if the number appears twice.' \
  --set user.tick_ms=500 --set 'agent.extra_rules=Check the final alarm time aloud.' \
  --dump-config
```

To keep an experiment, copy the recipe beside its base files and put overrides at the end of the selected variant. A `set` operation preserves other fields. An `id` operation with `config` replaces that row's entire configuration. CLI patches run in order, followed by `--set` overrides. Keep credentials out of configuration recorded in the episode.

```yaml
  - set:
      user.tick_ms: 500
      agent.llm_ms: 200
      tools.refresh_ms: 200
```

- **User and assistant.** In [_replay.yml](_replay.yml), `user.turns` and `agent.turns` schedule speech. `t` is the start time, `dur` is the duration and `cut_ms` is the absolute stop time, all in milliseconds. The script itself determines each utterance.
- **Environment.** `agent.calls` schedules tool names, arguments, latency (`ms`) and results. `machine.calls` shares the list through `*calls`. Edit the anchored list so both change together. A CLI override affects just one row. The replay tool checks the call name and arguments before consuming the next response. A native adapter owns its own rules for stopping actions.
- **Sampling.** `--seeds 0,1` selects episode seeds. `tasks.seeds` selects environment seeds where supported. Keep the command, model revision and simulator version alongside the resolved config when comparing runs.

### Inspect a decision

[alarm.yml](alarm.yml) adds `sink/decisions` to any ordinary run through a bundle row. The user samples every 2 s starting at 0 and the assistant every second starting at 0.5 s. The six-second window produces nine rows in `decisions.jsonl`. At 4.5 s the assistant has heard only “Wait,” from the correction. It cuts its confirmation, calls `edit_alarm` at 5.7 s and receives `07:30` at 5.85 s. Use `heard` and `result` as observations. The following calls and their results in `targets` are labels and must stay out of the input.

## Run with an environment

### Desktop and phone

[_screen.yml](_screen.yml) sets common Qwen4-35B-A3B sampling, memory and voice parameters. `user.tick_system` and `user.tick_ask` supply the shared decision prompt. `user.instructions` adds the case-specific behavior. `agent.rules` and `agent.extra_rules` accompany the environment's tool instructions. The caller checks every 1,000 ms, screens refresh every 200 ms and `agent.llm_ms` models 200 ms of inference time per round.

Run the matching adapter on a dedicated VM host with IG installed. For [OSWorld](../../src/interaction_gym/cua/adapters/osworld.py) provide the checkout, ARM disk and QEMU command prefix on a KVM host. For [Android](../../docs/notes/CUA_ANDROID_VM.md) provide a Cuttlefish installation with a userdebug image and Apptainer. Use one machine per concurrent call. The two commands below are alternatives on the same port.

```bash
python -m interaction_gym.cua.remote osworld --port 8031 --kw \
  osworld_dir="$OSWORLD" disk="$DISK" qemu="$QEMU" coords=norm1000 fast=true
python -m interaction_gym.cua.remote cuttlefish --port 8031 --kw \
  cf_dir="$CF_DIR" coords=norm1000
```

Point `IG_CUA_URL` at that server (default `http://127.0.0.1:8031`). Set `IG_LLM_URL` and `IG_VLM_URL` for the caller and assistant (both default to `http://127.0.0.1:8000/v1`). The corresponding model variables are `IG_LLM_MODEL` and `IG_VLM_MODEL`. Speech uses `IG_TTS_URL` (CustomVoice, port 8001) and `IG_CLONE_URL` (CosyVoice3, 8007), both with `/v1`. Optional `IG_VOICE_PACKS` selects a local JSON file and `IG_SOUNDBANK` defaults to synthetic noise.

```bash
uv run ig run examples/demos/cua.yml --variant live --seeds 0 --out runs/cua-live
```

The desktop session groups two [OSWorld task IDs](https://github.com/xlang-ai/OSWorld/blob/main/evaluation_examples/test_all.json) inside one pair of brackets under `tasks.ids` and uses `tasks.cues: [session]`. VS Code uses `staged` cues. The phone case fixes the contact in `tasks.values` and withholds a detail with `tasks.hold_kind`. Change both the task and the caller's instructions when changing the goal.

### Game and robots

```bash
uv run ig run examples/demos/gameplay.yml --variant sim --out runs/game-native
uv run --extra world ig run examples/demos/g1.yml --variant sim --out runs/g1-native
uv run --with pillow ig run examples/demos/arm.yml --variant live --out runs/arm-native
```

- Build [OpenTyrian with step I/O](../../patches/opentyrian-stepio/README.md) and set `IG_OPENTYRIAN` and `IG_TYRIAN_DATA`. The live version uses a model caller and a 200 ms controller.
- Set `IG_G1_DIR` to the Unitree G1 model directory with `g1.xml` and its assets. The native run uses the head camera and robot skills. The live controller uses 100 ms ticks with a rule-based caller. Both model controllers use `IG_VLM_URL` and `IG_VLM_MODEL`.
- Follow the [AnyDive setup](../../docs/ANYDIVE.md) for LIBERO on Linux. The live variant sends recorded commands to `libero-libero_object-0-0` at their original times. Speech is scripted. Reproducing the original multimodal planner requires a separate policy.

## Speech and sound

To render scripted turns, supply IG's TTS services, FFmpeg and optional local recordings you have permission to use. [voice.yml](patches/voice.yml) uses CustomVoice on port 8001 and Qwen3-TTS Base on 8007 for reference cloning. It enables media, a background soundscape and a 1.15× caller rate at 24 kHz. [room.yml](patches/room.yml) adds RealEcho with seed 37 and a 19 dB signal-to-echo ratio. The files suggest room settings. Synthesized durations can change overlap.

```bash
IG_ROOM=open_office uv run --extra realuser --extra acoustics ig run examples/demos/cua.yml \
  --patch examples/demos/patches/voice.yml --patch examples/demos/patches/room.yml \
  --set 'user.reference={audio: /path/to/caller.wav, text: "Exact reference transcript."}' \
  --set bed.spec.file=/path/to/ooffice.wav --out runs/cua-voice
```

Omit both `--set` lines for preset voices and generated noise. For other rooms try `IG_ROOM=living_room` (phone or game) or `IG_ROOM=kitchen` (arm). See the [recording credits](../../demo/README.md#licences).

### Live voice calls

- A, C and E share [_duplex.yml](_duplex.yml). Set `IG_AGENT_URL` (MiniCPM-o 4.5 WebSocket, port 8010), `IG_AGENT_MODEL` and `IG_AGENT_REF_AUDIO`. The assistant receives 1,000 ms chunks. The caller uses `IG_LLM_URL` and `IG_LLM_MODEL` (Qwen3.8-27B by default). The first turn comes from `lines.first`, the caller profile and instructions from the task, and the assistant prompt from `scenario.agent_instructions`.
- D and F use [_cascade.yml](_cascade.yml) with 100 ms chunks, `IG_ASR_URL` (Qwen3-ASR-1.7B, port 8006), a tool-calling LLM, TTS and local fixtures. No real parcel or banking service is connected.
- A, C and D use `IG_CLONE_URL` for Qwen3-TTS Base on 8005. E and F default to CosyVoice3 on 8007. Provide `IG_TTS_URL` for CustomVoice. Supply a local recording as shown below to replace the synthesized opening.
- B needs the [FD-Bench component](../../extras/fdbench), licensed task data under `IG_FDB3_DATA` and the services listed in [fdb3.yml](../../src/interaction_gym/bundles/fdb3.yml). Respect its non-commercial license.

```bash
uv run --extra vllm-omni --extra realuser ig run examples/demos/e-news.yml --variant live \
  --set 'lines.first={text: "tell me the latest technology news", audio: /path/to/authorized.wav}' \
  --seeds 0 --out runs/news-live
uv run --extra fdbench ig run examples/demos/b-housing.yml --variant live --out runs/housing-live
```

## Export a video

Use the development environment from `uv sync --locked` with NumPy and websockets. Install Chrome and FFmpeg with MP3, AAC and H.264 support on the recording host. On Linux set `IG_CHROME` to the Chrome executable, for example `export IG_CHROME="$(command -v google-chrome)"`. The recorder launches an isolated headless browser.

```bash
uv run ig run examples/demos/alarm.yml --out runs/alarm-demo
uv run python -m interaction_gym.viewer.player runs/alarm-demo --speak none
uv run python -m interaction_gym.viewer.record runs/alarm-demo --fps 5 --jobs 1
```

Open `runs/alarm-demo/player.html` for a scrubber or play `runs/alarm-demo/videos/alarm-replay_s0.mp4`. Keep `player_media/` beside the HTML when moving it. Regenerate the player after changing a run. The recorder reuses an existing player.

The recorder captures the replay layout with the streams saved in the episode. Default scripts contain dialogue and actions, so this export is silent and shows a timeline. Use [IG speech](#speech-and-sound) to render the voices before exporting. `--speak none` keeps recorded audio and disables the macOS preview voice. For screen or camera frames, use a native or live run with `driver.media=true` and a visual environment. Rendering the player does not recreate the edited showcase film.

For example, after running the [G1 simulator](#game-and-robots), export a single episode at 1920 × 1080. Get the exact ID from `meta.episode_id` in `episodes.jsonl`. Omit `--only` to record all episodes.

```bash
uv run python -m interaction_gym.viewer.player runs/g1-native --speak none
uv run python -m interaction_gym.viewer.record runs/g1-native --only cua-juggle-juggle_three-s3/s0 \
  --size 1920x1080 --scale 1 --fps 10 --kbps 2500 --jobs 1
```

## Batch examples

The four suites use ordinary single bundles. Run them without `--variant`. Use `--dump-config` to inspect the inherited model, role and environment settings first.

| Suite | Inputs |
|---|---|
| [OpenApps](suites/openapps.yml) | 6 co-browsing cases. [Install OpenApps](../../src/interaction_gym/integrations/openapps.py) in an isolated sandbox and set `OPENAPPS_CONFIG`. Observe its non-commercial terms. |
| [AutoWebWorld](suites/autowebworld.yml) | 8 cases. Supply [built sites](../../src/interaction_gym/integrations/autowebworld.py) under `AWW_SITES` and an isolated Chromium browser. Both suites share [_browser.yml](suites/_browser.yml). |
| [Conversation](suites/conversation.yml) | 13 scenarios with the MiniCPM-o adapter. Use `--seeds 0,1,2` for the sweep. |
| [SOP](suites/sop.yml) | 8 scenarios with the same model adapter and seed sweep. The site shows a selection of the calls. |
