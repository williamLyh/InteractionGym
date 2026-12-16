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
| `osworld` | Isambard, ARM image under qemu+KVM, `remote` :8031 | 368 | none: 368; misspoke: 6; withheld: 6 (most checks compare to a gold *file*: no slot) | VM boot ~25 s on a GH200 node; episode run: see below |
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
