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
| `osworld` | Isambard, ARM image under qemu+KVM, `remote` :8031 | 368 | none: 368; misspoke: 6; withheld: 6 (most checks compare to a gold *file*: no slot) | VM boot ~25 s on a GH200 node; live: writing the misspoken `editor.wordWrapColumn` 60 in the guest → slip 1, true 0; 50 → true 1; final check (with postconfig) 1 |
| `workarena` | — | — | — | not started: needs a ServiceNow developer instance (the user registers it) |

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

Fixed after these runs: a held-back value was worded by the benchmark's own template as "None" (now always the
vague phrase); `asked` counted a correction as an answer (now: an agent question before the value is given); the
caller LLM corrected its own misspoken first turn from its message history without seeing anything (seven times on
SimpleSmsSend) — `CUASource` now shows it the first turn as it meant it, so it notices only from the screen or when
the agent reads the value back.

Not yet: voices (TTS failed to share the GPU with the vision LLM at 0.72 utilisation; put TTS on its own GPU), the
WorkArena adapter (needs a ServiceNow developer instance), hand-made slots for composite values (AndroidWorld calendar
dates are year/month/day params; OSWorld gold-file tasks), and a stronger agent for meaningful success rates.
