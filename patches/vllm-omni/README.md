# vLLM-Omni patch for InteractionGym

`VllmOmniDuplexAgent` needs a few vLLM-Omni server features that are not upstream yet. This directory has them as
one patch per supported vLLM-Omni base: install vLLM-Omni, apply one patch, and the server has every feature
InteractionGym uses. When an upstream PR is merged and released, the matching part is removed from the patch.

**Status, 2026-11-24.** Three of the six parts are upstream: part 01, the lockstep protocol
([#8485](https://github.com/vllm-project/vllm-omni/pull/8485), merged into `main` 2026-11-19 as [`5363d0b5a`](https://github.com/vllm-project/vllm-omni/commit/5363d0b5a3378dffb7f095c6c9e2970bfeef2919));
part 03, MiniCPM-o 4.5's opt-in ([#10788](https://github.com/vllm-project/vllm-omni/pull/10788), merged 2026-11-23 as
[`7d0f18e7f`](https://github.com/vllm-project/vllm-omni/commit/7d0f18e7f)); and part 05 ([#8638](https://github.com/vllm-project/vllm-omni/pull/8638), in vllm-omni 0.32.0 and later).
No release carries #8485 or #10788 (0.34.0, released 2026-11-22, was cut before #8485), so a pip install still takes the
six-part patch for 0.31.0rc1. A source checkout of `main` at `02895a0b2` (2026-11-24, `vllm==0.34.0`) takes the new
three-part patch: 02 token trace, 04 Qwen3-Omni opt-in, 06 Thinker-only sessions. On that base the lockstep protocol and
the MiniCPM-o opt-in are upstream's merged code, which `VllmOmniDuplexAgent` already handles (see "Merged #8485 vs.
part 01" below).

| file | for |
|---|---|
| `vllm_omni-main-02895a0b2-interactiongym.patch` | **the current base**: a source checkout of vllm-project/vllm-omni at commit `02895a0b2cbc43da3a52a3c4709b59a263aa37e9` (main, 2026-11-24; `vllm==0.34.0`). Parts 02, 04 and 06 (17 package files), plus their upstream unit tests and docs. |
| `vllm_omni-0.31.0rc1-interactiongym.patch` | **vllm-omni 0.31.0rc1 from PyPI** (with `vllm==0.31.0`), applied to site-packages. Also applies to a checkout of tag `v0.31.0rc1`. All six parts, package files only. |
| `vllm_omni-main-61cae20d-interactiongym.patch` | a source checkout at commit `61cae20d0f5c2b438564a892e250e08e72e5afa2` (main, 2026-10-09; `vllm==0.31.0`). All six parts, package files plus their unit tests and docs. |
| `components/0N-*.patch` | the parts as they are in the **current** patch (02, 04, 06 against `02895a0b2`; package files only, in apply order), for reading and for dropping a part once it is upstream. The 0.31.0rc1 and `61cae20d` patches were built from the earlier six-part set, whose 01/03/05 are now upstream. |

The two older patches make the same change to `vllm_omni/` (27 files); only the context lines differ.

## Which base, and why

- **main at `02895a0b2`, the current base (source checkout, `vllm==0.34.0`).** It has the merged #8485 and #10788, so
  lockstep MiniCPM-o sessions run on upstream's own code and the patch is down to the three parts upstream lacks. It
  is the base the next release will resemble; when a release carries #8485 and #10788 the patch moves there.
- **vllm-omni 0.31.0rc1 (PyPI), for pip installs.** `pip install vllm-omni==0.31.0rc1` followed by the six-part patch
  is all a user needs; the lockstep protocol it carries is the PR's `eacc510a` revision (differences below). It is a
  pre-release; pip installs it only when the version is pinned exactly.
- **main at `61cae20d`** (2026-10-09, `vllm==0.31.0`): the earlier source-checkout base, kept for existing installs.
- **Not supported: vllm-omni 0.32.0–0.34.0.** They postdate the six-part set's base but predate #8485: the duplex
  engine changed under the patch (the input clock's review rounds, the MiniCPM-o internals cleanup #10461), so neither
  patch applies. Use a `main` checkout. **Not supported: 0.30.0** (see the earlier note: about 25 duplex engine commits
  short of the PR base).

## What is inside

| part | what it adds | upstream | remove when |
|---|---|---|---|
| 01 `input-clock` | `extra_body.silence_continuation` (`false`: the server never feeds the model silence of its own); input-clocked sessions, `extra_body.clock: "input"`: model time advances only with client input, and every append / commit / `response.create` gets one `input_audio_buffer.processed` after all of its outputs; refused inputs are acknowledged (`decision: "rejected"`, `reason`), so the adapter can resend them; per-unit `units[]` with `listen` / `speak` / `timed_out` ...; the unit timeouts; the `DuplexModelPlugin` hooks (`supports_input_clock`, `unit_decision`, `unit_output_complete`) | [vllm-project/vllm-omni#8485](https://github.com/vllm-project/vllm-omni/pull/8485), **merged 2026-11-19** as [`5363d0b5a`](https://github.com/vllm-project/vllm-omni/commit/5363d0b5a3378dffb7f095c6c9e2970bfeef2919) on `main`; not in a release yet. The 0.31.0rc1 patch carries the PR's `eacc510a` revision | **dropped from the `02895a0b2` patch** (upstream there); stays in the 0.31.0rc1 patch |
| 02 `token-trace` | opt-in per-unit token trace: `extra_body.trace_tokens: true` (input-clocked sessions only) sends one `debug.unit_tokens` per unit with the ids each stage consumed and produced; the server must enable it with `duplex_session.enable_debug_events: true`; MiniCPM-o 4.5 reports its Thinker / Talker ids | follow-up of #8485, not opened yet (fork branch `duplex-input-clock-pr2-v3`; rebased onto `02895a0b2` for this patch) | that PR is merged |
| 03 `minicpmo-input-clock` | MiniCPM-o 4.5 opts into the input clock: units end where Code2Wav's audio for them ends (`tts_is_last_chunk`), backlog submission; audio-only clocked sessions | [vllm-project/vllm-omni#10788](https://github.com/vllm-project/vllm-omni/pull/10788), **merged 2026-11-23** as [`7d0f18e7f`](https://github.com/vllm-project/vllm-omni/commit/7d0f18e7f); not in a release yet. The merged version counts Code2Wav flushes per unit and forwards a unit that opens with the chunk terminator as an empty hand-off; the 0.31.0rc1 patch carries the earlier `speak_empty` design | **dropped from the `02895a0b2` patch**; stays in the 0.31.0rc1 patch |
| 04 `qwen3-omni-input-clock` | Qwen3-Omni opts in (commit-based turns, the default hooks). In the `02895a0b2` patch that is all: the unit hooks for Nemotron VoiceChat, PersonaPlex and AURA, which never opted in, are dropped (AURA's does not fit the merged clock, which credits one final segment end per unit while an AURA turn emits one per sentence); the 0.31.0rc1 patch still carries them | follow-up of #8485, not opened yet (`duplex-input-clock-pr3b-v3`) | that PR is merged |
| 05 `minicpmo-fe-per-session` | each MiniCPM-o duplex session gets its own audio feature extractor (the shared one's log-mel floor leaked between sessions and into the next session's reference voice) | [vllm-project/vllm-omni#8638](https://github.com/vllm-project/vllm-omni/pull/8638), **merged 2026-10-13** as [`4546c6118`](https://github.com/vllm-project/vllm-omni/commit/4546c6118bff354fee05a5878d917fcfac9d7fe9); in vllm-omni 0.32.0 and later | **dropped from the `02895a0b2` patch**; stays in the 0.31.0rc1 patch |
| 06 `minicpmo-thinker-only` | a session whose output modalities exclude audio ends at Stage 0 (the Thinker): no Talker / Code2Wav work, the transcript comes from the Thinker's tokens; pipeline `minicpmo_4_5_thinker` (Stage 0 only, one GPU) for `examples/serving/reference/configs/minicpmo_4_5_thinker_1gpu.yaml`. Generic part: `DuplexModelPlugin.text_output_stage_id` (opt-in per plugin). Audio sessions are unchanged | InteractionGym only, not proposed upstream | kept until upstream has a text-only duplex path |

In the `02895a0b2` patch, part 02 is the token-trace branch cherry-picked onto `main`: the trace of a final-stage
segment end moves to where the merged clock credits that end to its unit (`_credit_final_ends`), and the Talker
hand-off record includes empty hand-offs, which the merged code sends for a `<|speak|>` + `<|chunk_eos|>` unit and for a
unit that opens with the chunk terminator (#10066, #10788), so the trace stays one entry per Talker segment end. Part
06 is ported by hand (its hunks against the six-part set do not apply): a stage request's final stage is
`final_stage_id_for(session)` unless the caller names one, as `main`'s memory and transcription requests now do.
In the older patches, parts 01-04 are the PR stack's revision of October (#8485 at `eacc510a` with the follow-ups
rebased onto it) and part 06 was ported from the earlier fork patch (`fp/0006`).

What InteractionGym relies on, and the part that provides it (upstream on the `02895a0b2` base where noted): lockstep
acknowledgements and resends of refused inputs (01, 03; upstream), `silence_continuation: false` (01; upstream), the token
trace `debug.unit_tokens` (02, and 03's MiniCPM-o ids), the per-session feature extractor (05; upstream), and Thinker-only
text sessions and the one-GPU layout (06).

### Merged #8485 vs. part 01

The merged PR went through two more review rounds after `eacc510a`. The contract is the same; these details differ,
and `VllmOmniDuplexAgent` is compatible with both:

- A refusal (`decision: "rejected"`) of an append that server VAD split into several segments keeps the segments
  before the refused one; `audio_end_ms` ends where the kept audio ends. The patch rejects the whole append
  (`audio_end_ms` unchanged). The adapter resends from `audio_end_ms` either way.
- `session.resumed` carries `session.input_index`, the number of inputs the session admitted, so a client can tell
  which of its acknowledgements are still owed.
- An input-clocked session does not advertise `supports_concurrent_turn_requests` (a commit during a response waits
  for it).
- `bad_audio` errors carry the client's `event_id`, also in sessions without the clock; turn detection that cannot
  read an append refuses it like undecodable audio.
- `units[]` entries that time out are `{"decision": "timed_out", "reason": "no_progress" | "max_age"}` (same as the
  patch); the authoritative text is now `docs/serving/realtime_duplex_api.md` → *Input-clocked sessions* on upstream `main`.

### Not included, or different from earlier builds

- **Input clock for Nemotron VoiceChat, PersonaPlex and AURA.** Their hooks are in part 04, but they do not opt in,
  as in the PR: each still needs an engine prerequisite. On those models, a `clock: "input"` session is refused with
  `input_clock_unsupported`; run them with `clock="realtime"`. The prototype build on our hosts
  (`0.30.1.dev97+ge7c7dac58`) enabled them.
- **The token trace needs the input clock.** The PR refuses `trace_tokens` without `clock: "input"`
  (`token_trace_requires_input_clock`); the prototype allowed it. `VllmOmniDuplexAgent` therefore requests the trace
  only in lockstep (`trace_tokens=True` with `clock="realtime"` warns and records nothing).
- **`units[]` format.** A timed-out unit is `{"decision": "timed_out", "reason": "no_progress" | "max_age"}` (the
  prototype sent `"timed_out": true`).
- **Not shipped:** the mid-turn `<|listen|>` mask (`extra_body.mask_midturn_listen`, fork patch `fp/0007`). It is
  used only by RL training, not by InteractionGym.

## Apply

The script finds the `vllm_omni` package, checks that its version or commit is a supported base, dry-runs the patch,
backs up every file it touches, and applies it. It needs GNU `patch` (`apt-get install patch`; macOS:
`brew install gpatch`).

**pip install (site-packages):**

```bash
python3.12 -m venv ~/envs/omni
~/envs/omni/bin/pip install vllm==0.31.0 vllm-omni==0.31.0rc1
~/envs/omni/bin/pip install stepaudio2-minicpmo        # MiniCPM-o's Token2wav (audio output)
~/envs/omni/bin/pip install nvidia-cuda-nvcc==13.0.88 nvidia-cuda-crt==13.0.88 nvidia-nvvm==13.0.88   # see "Install pitfalls"
c=~/envs/omni/lib/python3.12/site-packages/nvidia/cu13; ln -s lib $c/lib64; ln -s libcudart.so.13 $c/lib/libcudart.so
python3 scripts/apply_vllm_omni_patch.py --python ~/envs/omni/bin/python --dry-run
python3 scripts/apply_vllm_omni_patch.py --python ~/envs/omni/bin/python
```

By hand, from the environment's site-packages:

```bash
cd ~/envs/omni/lib/python3.12/site-packages
patch -p1 --dry-run < <repo>/patches/vllm-omni/vllm_omni-0.31.0rc1-interactiongym.patch
patch -p1 < <repo>/patches/vllm-omni/vllm_omni-0.31.0rc1-interactiongym.patch
```

**Source checkout of the current base (the merged lockstep protocol and MiniCPM-o opt-in):**

```bash
git clone https://github.com/vllm-project/vllm-omni && cd vllm-omni
git checkout 02895a0b2cbc43da3a52a3c4709b59a263aa37e9
pip install vllm==0.34.0 && pip install -e .
python3 <repo>/scripts/apply_vllm_omni_patch.py --target .        # or: --python <env>/bin/python
# by hand: patch -p1 --dry-run < <repo>/patches/vllm-omni/vllm_omni-main-02895a0b2-interactiongym.patch, then without --dry-run
```

The older source base, `61cae20d` with `vllm==0.31.0`, takes `vllm_omni-main-61cae20d-interactiongym.patch` the same way;
a checkout of tag `v0.31.0rc1` takes the 0.31.0rc1 patch. The script picks the patch from the checkout's commit.

**Undo:** `python3 scripts/apply_vllm_omni_patch.py --python <env>/bin/python --revert` restores the touched files byte
for byte and deletes the files the patch added. The backup lives in `<site-packages or checkout>/.interaction_gym_vllm_omni_patch/`.
Reinstalling vLLM-Omni also drops the patch. After that, delete the backup directory, or the next apply refuses to run.

## Install pitfalls

- **flashinfer's JIT fails at server start** with `CUDA compiler and CUDA toolkit headers are incompatible`. A fresh
  resolve of `vllm==0.31.0` installs `nvidia-cuda-nvcc` / `nvidia-nvvm` 13.4 next to the CUDA 13.0 runtime headers, and flashinfer
  0.7 compiles its sampling kernels with that nvcc on first use. Pin the compiler to the runtime:
  `pip install nvidia-cuda-nvcc==13.0.88 nvidia-cuda-crt==13.0.88 nvidia-nvvm==13.0.88` (nvvm too: a 13.4 `cicc` emits PTX 9.4, which the 13.0 `ptxas` rejects). The launchers of the serving reference use the
  pip CUDA in the environment (`nvidia/cu13`) when there is no system toolkit. The JIT also links against
  `nvidia/cu13/lib64/libcudart.so`, which the wheels do not provide. Without a system toolkit, add two links
  (`ld: cannot find -lcudart` otherwise):
  `c=<env>/lib/python3.12/site-packages/nvidia/cu13; ln -s lib $c/lib64; ln -s libcudart.so.13 $c/lib/libcudart.so`.
- **A reinstall or upgrade of vllm-omni silently drops the patch**, and `--status` then reports `not-applied`. Delete
  `<site-packages>/.interaction_gym_vllm_omni_patch/` and apply again.
- **macOS:** the built-in BSD `patch` is not supported; the script needs GNU patch (`brew install gpatch`).

## Check that it is applied

```bash
python3 scripts/apply_vllm_omni_patch.py --python <env>/bin/python --status    # "...: applied", exit code 0
<env>/bin/python -c 'from vllm_omni.engine.duplex.session import input_clock, token_trace
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.plugin import MiniCPMO45DuplexPlugin as P
from vllm_omni.config.pipeline_registry import OMNI_PIPELINES
assert P.supports_input_clock and P.text_output_stage_id == 0 and "minicpmo_4_5_thinker" in OMNI_PIPELINES; print("patched")'
```

Against a running MiniCPM-o server (audio layout), `examples/serving/reference/scripts/lockstep_check.py` and
`token_trace_check.py` check the protocol end to end, and `examples/minicpmo_agent.py --clock input --trace-tokens`
runs a full episode. An unpatched server ignores `clock: "input"` and never sends `input_audio_buffer.processed`, so
the adapter fails with its `ack_timeout_s` error.

### On main: the reference deploy configs need changes on 32 GB cards

At `02895a0b2`, MiniCPM-o's Stage 0 fits an RTX 5090 with `enforce_eager: true` and `max_num_batched_tokens: 4096`
(the deploy the #10788 validation used; `limit_mm_per_prompt.image: 0` is no longer needed).

#### At 61cae20d

Main captures MiniCPM-o's Stage-0 encoder CUDA graphs after the memory profile (#8430) and profiles larger vision
tiles (#8462). With `examples/serving/reference/configs/minicpmo_4_5_*.yaml` as they are (tuned on 0.31.0rc1),
Stage 0 runs out of memory at start-up on an RTX 5090. The verification ran main with three changes:
- Stage 0 `enforce_eager: true`;
- `limit_mm_per_prompt.image: 0`;
- in the audio layout, Stage 0 `max_model_len: 16384`.

None of this is needed on 0.31.0rc1.

## Verified

**2026-11-24, the `02895a0b2` patch**, on 5090-2 (`vllm==0.34.0`, Python 3.12), built as four commits on `main`
(`ig-patch-rebuild`) and tested there before the diff was taken:

- **Upstream unit tests (CPU):** `tests/engine/duplex tests/protocol/duplex tests/entrypoints/duplex`, the MiniCPM-o
  stage-processor and duplex-plugin suites and `tests/worker/test_native_duplex_hooks.py`, including the token-trace,
  Qwen3-Omni and Thinker-only tests the patch adds: 2465 passed, 10 skipped (375 s). `pre-commit` on the changed files: all hooks passed.
- **GPU** (MiniCPM-o 4.5, 2× and 1× RTX 5090 32 GB; Stage 0 `enforce_eager: true`, `max_num_batched_tokens: 4096`):
  - the upstream e2e `tests/e2e/online_serving/test_minicpmo_4_5_duplex_input_clock.py`: 1 passed (3 min 47 s);
  - audio layout (two GPUs, `enable_debug_events: true`): `scripts/lockstep_check.py` (a) (b) (c) (d0) all pass: no
    events and no unit progress without input, 34.8 s of input in 7.7 s wall (4.5× real time) with correct answers,
    identical unit decisions / transcript / audio durations / input positions across two unpaced runs and one with
    random 0–2 s sleeps, and a plain session unaffected; `scripts/token_trace_check.py`: all 8 checks pass (one prompt
    trace, one trace per acknowledged unit, in order, before its acknowledgement, speak units with a Talker stage);
  - Thinker-only layout (one GPU, `minicpmo_4_5_thinker`): `scripts/thinker_only_check.py` (new; a text-only lockstep
    session with the token trace) all 8 checks pass: 236 appends, 236 acknowledgements, 47 units (28 listen / 19
    speak) all decided by the model, 3 responses with text and no audio deltas, 47 unit traces with a Thinker stage
    and none with a Talker stage, each before its acknowledgement; 47 s of input in 10.7 s wall.
  - Two bugs of the hand-ported part 06 were found by these runs and fixed before the diff was taken: the text-only
    `decide_output` used a policy helper that no longer exists on `main` (the server crashed on the first unit), and
    the text stage's segment end was marked finished from `RequestOutput.finished`, which `main` clears at segment
    stops (no text reached the client, units timed out). Both are covered by the new CPU tests
    (`tests/model_executor/models/minicpmo_4_5/duplex/test_text_only_sessions.py`,
    `tests/engine/duplex/test_minicpmo_text_only_sessions.py`).
  - The apply script on a clean checkout of the base: dry run, apply (25 files), `--status`, a second apply ("already
    applied"), the patched tree identical to the branch the diff was taken from, the import check below, and
    `--revert` restoring every file byte for byte.
  - Not run: `examples/minicpmo_agent.py` (no InteractionGym environment on that host); it exercises the same
    server features as the three checks.

**2026-10-09, the six-part patches**, on 5090-2 (8x RTX 5090 32 GB, driver 580 / CUDA 13.0), in fresh venvs:
- `pip install vllm==0.31.0 vllm-omni==0.31.0rc1`, patched in site-packages;
- `vllm==0.31.0` plus `pip install -e` of a checkout at `61cae20d`, patched in the checkout.

Each patch was applied with `scripts/apply_vllm_omni_patch.py` (dry run, apply, `--status`, a second apply reports
"already applied"). In site-packages, the 27 patched files were identical to the same patch applied to a `v0.31.0rc1`
checkout.

- **Upstream unit tests.** These ran before and after the patch: `tests/engine/duplex`,
  `tests/worker/test_native_duplex_hooks.py` and
  `tests/model_executor/stage_input_processors/test_minicpmo_4_5_async_chunk.py`, including the new tests of every part.
  - 0.31.0rc1: 618 passed before, 817 passed after.
  - main: 624 passed before, 823 passed after.
  - In both, 0 failed, 1 skipped and 1 xfailed.
- **MiniCPM-o 4.5, both layouts of `examples/serving/reference`, on each base.** Thinker-only ran on one GPU and audio
  on two, next to the reference LLM, TTS and clone TTS.
  - `scripts/lockstep_check.py` (audio layout): all four checks pass, (a) (b) (c) (d0). No events and no model time
    while input pauses, 4.6-6.3x faster than real time with correct answers, identical event sequences with and
    without random 0-2 s client sleeps, and realtime sessions unaffected.
  - `scripts/token_trace_check.py` (audio layout): all 8 checks pass.
  - `examples/minicpmo_agent.py --clock input --trace-tokens` ran three ways: against the Thinker-only server,
    against the audio server with `--audio-out`, and against the audio server text-only (Thinker-only sessions on
    the two-GPU layout). Each episode was lockstep, 40-60 s of conversation in 9-16 s of wall time. The agent spoke
    4-6 turns, 40-61 units were traced, with no retries and no dropped inputs.
  - `examples/minicpmo_suite.py` against the Thinker-only server: 6 episodes, one of them realtime and untraced.
    Every episode has agent turns, and the 5 lockstep episodes have their traces.
- **`--revert`.** 1,826 files of the rc1 site-packages `vllm_omni` were byte-identical to before the patch. The main
  checkout was byte-identical with a clean `git status`.
