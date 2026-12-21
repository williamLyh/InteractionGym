# Changelog

## [Unreleased]

### Added
- **A real-time embodied task through the CUA plumbing** (`cua/adapters/catch.py`, bundle `cua_catch`,
  `examples/catch_demo.py`, extra `world`): a MuJoCo Panda with a basket catches balls a person throws at it (lob,
  fast, the named colour of two, both of two). The machine's clock is exact under `pause` / `resume`, so lockstep runs
  the world only as long as the simulated time: in data mode the world is frozen while the assistant thinks, in eval
  mode the ball flies meanwhile. `agent/cua_reactive` (`cua.ReactiveAgent`) plays an adapter's own `policy` with a
  fixed `think_ms` per decision: the model-free baseline. Details and results: `docs/notes/CUA_DUPLEX.md`.
  Demo 2, `cua/adapters/juggle.py` (bundle `cua_juggle`, `examples/juggle_demo.py`): two arms side by side juggle a
  two- or three-ball cascade (`toss(hand)`, `move_hand(hand, ...)`, `feed()`); the throws are physical (the cup's
  stroke throws the ball, nothing sets its velocity). The oracle keeps three balls going with the world paused and
  drops them at 50 ms per decision.
  On a Unitree G1 (default) the robot knows the balls only through its head RealSense D435i as mounted
  (`perception="camera"`, `cua/adapters/juggle_eyes.py`: colour + aligned depth rendered at 60 fps with the D400's
  depth noise and 50 ms latency, colour blobs, a ballistic fit seeded by the hand's own throw); `perception="truth"` is
  the privileged upper bound. `skills=True` adds `catch(hand)` / `toss(hand, when="top")` as skills on that tracker
  (not SDK primitives: the G1's SDK has none that catch). Without them (`skills=False`, "B"), `toss`, `move_hand` and
  `feed` take `at`, a time on the robot's clock its controller does them at, and `tool/cua` can add a `python` tool
  (`python: {ms: ...}`, `cua/calc.py`); `agent/screen_tool` `tick_wakes` lets such a tool's answer wake a fixed-rate
  agent at once.
- **Robot world, setting A of [docs/WORLDSIM.md](docs/WORLDSIM.md)** (`interaction_gym.world`, bundles `robot_voice`,
  `robot_voice_vlm`, `robot_voice_ab`): an off-camera user voice-commands a robot arm at a table. `node/robot_world`
  runs a kinematic tabletop scene (pure Python, forkable), offers the skills as tools (`pick`, `place`, `put`,
  `put_back`, `point`, `home`, `stop`), plays each skill as a cuttable motion `Segment`, and publishes the head
  camera (`robot.camera`, pixels only), `world.event` and `user.view` (what the picture shows, as data: never the
  agent's). The camera is ray-cast to RGB + depth + segmentation; `backend/native_render` sends the RGB,
  `backend/cosmos_transfer` sends depth + segmentation + a per-episode prompt to a Cosmos-Transfer render server and
  re-samples chunks whose objects change colour; `latency/constant` / `lognormal` place a chunk in simulated time.
  The user (`role/user` `perceives: [world.event, user.view]`) names objects only through the view (`world.refer`:
  category, then colour, then left / right), reacts after a visual delay (`behaviour/correct_target`, `shout_stop`,
  `change_mind`, `report_check`, `confirm_done`), and speaks its lines from `source/robot_lines`. `task/robot_voice`
  generates eight kinds of task (unique, colour, spatial, ambiguous, missed grasp, slip, fragile, change of mind) in
  zh and en; `scorer/robot_outcome` scores the final state, wrong starts, stop latency after a correction,
  clarification, failure reports and false "done" claims. Agents: `agent/robot_vlm` (the screen tool agent on the
  camera) and `agent/robot_rules` (no model; the baseline the tests run). Kernel-side changes: `UserSim(perceives=)`
  and `Behaviour.perceive`; a source taking `perceived` gets what the user watches; the trajectory records
  `world.{motion, events, views}` and leaves motions out of `turns`.
- **Real user audio in a simulated episode** (`interaction_gym.realuser`, extra `realuser` = numpy): a recorded first
  turn (`task.scenario["first_turn"] = {"audio", "text"}`, as fdb3 / audiomc arm B already do) now also sets the
  *channel* of the later, cloned turns. `Voice(match_real=True)` (default; `voice.match_real` in the role config)
  pins the clone reference to the recording from the start (whatever its length) and gives every cloned turn the
  recording's long-term speech colour (a smoothed EQ within ±12 dB), its active-speech level, and 15 / 40 ms edge
  fades (`realuser.match`). `UserSim(real_bed=True)` (`user.real_bed`; off by default so benchmarks are unchanged)
  continues the recording's own noise floor under the rest of the episode (`realuser.continue_bed`: only speech-free,
  burst-free grains of its pauses, at their median level — a breath or a word decay in the loop sounds like an echo of
  the speaker), faded out under the real turns themselves (`Background.spec.under_real`); in a room (`acoustics`) a
  real recording goes to the microphone as it is, not from the user's spot. Every turn now carries `source`
  (`"real"` | `"synth"`) in the trajectory; `meta.user.real_turn` records the recording's floor, speech level, SNR and
  whether it is noise-gated (phone recordings under −60 dBFS: every clone model copies the gate and clips word ends;
  `realuser.prepare_reference` can fill it before cloning). Chosen by listening and seam metrics on SLURP (en,
  far-field) and MAGICDATA (zh, phone) recordings against four clone models: docs/notes/REAL_USER_AUDIO.md.
  Also: a recording talked over is cut at the next pause instead of mid-word (`realuser.next_pause`, used by the
  user's yield); `realuser.RealTurns` places further recordings of the speaker as new-topic turns at chosen indexes
  around an `LLMSource` / `ScriptSource` (never as a barge-in); `examples/servers/cosyvoice3_speech.py` serves
  Fun-CosyVoice3 in the gym's cloning dialect; `examples/real_user_pilot.py` runs one real-first-turn episode.
  Metric definitions and thresholds: docs/notes/REALISM_METRICS.md.
  With several recordings in an episode the clone reference follows the **latest** real turn (`Voice(latest_real=True)`,
  default) and the continued bed switches to that recording's own floor from its start (`core.SwitchingBackground`,
  `meta.env.background[].switches`, `meta.user.real_turn.later`). `CannedAgent(audio=[...])` speaks pre-rendered
  replies for exactly their length; a text-only canned agent times CJK replies by characters (was one "word").
  Every clone is screened against its reference's pace (`Voice(pace_check=True)`, `realuser.pace` / `paced_like` /
  `squeeze_pauses`): a clone that spaces its words out is synthesized once more, then its long pauses are cut to the
  speaker's own; every clone is cut to its words (`realuser.trim_to_speech`: imitated room before the first word).
  A recording whose only non-speech material is digital silence (a tightly cut headset clip) gets a silent floor
  (`RealVoice.bed_kind == "silence"`) instead of word decay laid under the call.
- `realuser._speech_on` ignores speech runs shorter than 60 ms (a click or a pop is not a word): a 20 ms pop at the
  start of an 8 kHz phone recording had made its lead silence a 1.5 s in-sentence pause and halved the measured rate.
  `CannedAgent.min_words` counts words as `user.n_words` does, so a Chinese barge-in (no spaces) is not a one-word
  sound it ignores. Duplex-behaviour demos with real audio (listening sounds, barge-ins, an eager assistant, a
  talked-over recording) are described in `docs/notes/REAL_USER_AUDIO.md`.
- Listening sounds stay listening sounds: a `kind="backchannel"` turn whose spoken span is over
  `Voice(backchannel_max_ms=600)` is synthesized once more, then replaced by the language's plainest sound
  (`user.LISTENING_FALLBACK`: "mm-hmm" / "嗯"), the shortest kept, and it is `backchannel_db` (−4 dB) under the speech
  level (a cloning TTS said "okay" as a 1.06 s word at full level); the segment carries the sound actually said. A
  backchannel starts `TurnTaking.backchannel_delay_ms` (150–500 ms, drawn per sound) after the phrase end it answers
  instead of at the decision point itself. `meta.user.turn_taking` ranges are lists (schema: arrays allowed).
- The `realuser` extra (numpy) is optional again: without it a recorded first turn is cloned from unmatched (a
  `RuntimeWarning`, not an `ImportError`; CI on main without the extra had 17 failures), `real_bed` is off for the
  episode, and `squeeze_pauses` is plain Python. The dev group installs numpy so the tests cover the extra.
- **A steady preset voice for an agent's TTS** (`agents.speech.SteadySpeech`, a `Speech` wrapper): one sampling seed per
  call, every reply trimmed and brought to one level, and a pace screen against the call's first reply (re-synthesize
  with the next seed, then squeeze long pauses) — the user simulator's recipe minus the cloning. A cascaded agent sending
  each reply as an independent request drifted within one call (median F0 128–171 Hz, rate 2.4–4.7 units/s, level ±2.5 dB).
- A clone's words are told from the room it imitates by the reference recording's own signal-to-noise ratio
  (`Voice._below_db`: min(22, SNR − 3) dB under the loud level, never under 8) for the trim and for the span of a
  listening sound; on a far-field reference the imitated room passed the fixed 22 dB as speech.
- **Loudness regime** (`Soundscape(snr="buckets")`, `--set 'user.soundscape={"snr": "buckets"}'`, `task.scenario["snr"]`;
  off by default): one total SNR of everything that is not the user, drawn per episode from the distribution a
  production duplex-training mix uses (`soundscape.SNR_BUCKETS`: mostly 5-10 dB under the voice, one call in eight 3-5 dB;
  the fixed tables put the surroundings 16-40 dB under it), shared between other voices, a set playing and the rest
  (`CLASS_SHARES`); the bed and the surroundings' events are levelled from it (`snr_regime`, `regime_offsets`; the
  user's own coughs do not move; events capped at +3 dB), recorded in `meta.env.background[].regime` and
  `meta.user.noise_offsets_db`. docs/FORMAT.md §4.2.
- **More of the surroundings in the room** (RealEcho d1cc5b2): a synthetic noise bed goes through the room's diffuse
  response (a recording, made in a room already, still goes in as it is); new noise labels `passerby`
  (`Behaviors.passerby_per_min`: someone walking through while talking, in a room along a path from the door and back)
  and `tv` (`Behaviors.playback_per_min`: a set playing speech or music from where it stands, through a small
  loudspeaker), both from the bank's `events/speech/` (or `events/tv/`, `events/music/`), long recordings cut to a
  seeded window; `acoustics.room: "auto"` picks the room for the persona's surroundings (`acoustics.room_for`: a home
  → a furnished bank living room, kitchen or bedroom, car → RealEcho's new `car` cabin, cafe → `cafe`, office →
  `open_office`, street → `courtyard`; RealEcho also adds a station `concourse`); `hardware: "random"` draws a device
  per episode; the scene's draws (room, device) come from the episode seed *and the task id*, so tasks run with one
  seed no longer share a room (`env.acoustics.seed` fixes them);
  `directivity_db: "voice"` cuts the reflected voice per octave band (2 dB at 125 Hz to 10 dB at 8 kHz) instead of
  6 dB flat. `scripts/fetch_noise_banks.py` now also builds `events/speech/` from MUSAN's public-domain speech
  (LibriVox, US government hearings; `--speech-hours`, default 2).
- **Room acoustics** (`interaction_gym.acoustics`, extra `acoustics`: [RealEcho](https://github.com/williamLyh/RealEcho),
  where the acoustics live; this module puts it on the gym's `Audio` and levels): the agent's microphone in a room. Six sample plans (`ROOMS`: bedroom ~0.35 s RT60, living room ~0.55 s, kitchen ~0.7 s, open-plan office,
  tiled bathroom ~1.6 s, a roofless courtyard), each with named spots (where the device sits, where people are,
  where noises come from); `device: held` is a phone in the user's hand. In an episode:
  `--set 'env.acoustics={"room": "kitchen", "user": "sink", "echo_ser_db": 0}'` (or `task.scenario["acoustics"]`,
  `false` to turn it off): the user's voice from its spot, surrounding noise events from the noise spot, the agent's
  own playback echoed from the device's loudspeaker (`echo_ser_db`; none = a headset), the talker's and microphone's
  directivity (`directivity_db`, RealEcho's default 6 dB cuts the reflected energy of the voice by that much; 0 = the
  omnidirectional simulation, which a 1.5 m kitchen call makes about 6 dB too reverberant), furniture as boxes in the
  room (`room.furniture`: they block the early reflections that cross them and add their absorption and scattering;
  RealEcho ships 3,534 furnished ProcTHOR-10K rooms with spots at the sofa, bed, counter or TV stand:
  `env.acoustics.room: "procthor:kitchen"` draws one per episode by the seed, `"procthor"` any room, `"procthor:living#3"`
  a fixed one), the device's own chain (`hardware: smart_speaker | phone | laptop`: capsule and enclosure band, a
  gain rider, the noise floor, clipping), steady sources at their places (`ambience: {}`: a fridge's hum where the
  room has a fridge, a vent in the ceiling, `outside_db` the street through the window) and every surrounding noise
  event from its own place (dishes at the sink, a phone on the table, a slam at the door, sirens through the window,
  low-passed), the background recording added before the device chain, rendered window by window with
  the tails carried in the episode state (forks with it; identical to rendering the whole track at once). A moving
  user: `user: [{t: 0, at: kitchen}, {t: 4000, at: sofa}]` (responses every 0.3 m, cross-faded sample by sample).
  Onsets and the voice's level are kept, so labels and SNRs are unchanged; the trajectory records the scene
  (`meta.env.acoustics`). Post-hoc on whole tracks: `reverberate`, `echo`, `mic_track`, `RoomMic.render_tracks`;
  `scripts/room_acoustics.py` renders clips through every room for listening.
  The scene is drawn (`acoustics.plan_svg`: plan with walls coloured by material, spots, device, user and its path,
  noise source, RT60 / DRR / C50 and the energy decay): a "Room acoustics" card in the viewer page, and
  `sink/room_plans` writes `rooms/<episode id>.svg` per episode.
  Real rooms: RealEcho's `realecho-swiss-dwellings` turns rooms of Swiss Dwellings apartments (CC BY 4.0; polygons,
  heights, windows, doors, kitchen blocks and fixtures) into rooms as plain data (usable as `env.acoustics.room`), with furnishing assumed by room type; the dwelling around the room is drawn as context.
- `driver.id_sep` (default `/`): the separator of the parts of an episode id (tag, task, `s<seed>`, arm); `--set driver.id_sep='"-"'`
  gives the scripts' flat `task-s0` names, which the viewer pages and the site use as file names.
- **Recorded turns with real pauses** (`scenario["first_turn"] = {"pieces": [{"audio", "text", "gap_ms"}, ...]}`,
  `UserTurn.then`): a recording split at its real mid-thought pauses is said piece by piece with the recorded gaps,
  each piece but the last expecting the agent to wait, like an LLM-placed pause. For training on real speech pauses
  (synthesized pauses did not transfer to FDB v1.0 Candor).
- **Sampled nudges** (`TurnTaking.nudge_sigma`, off by default): the silence before an unanswered user speaks again is
  drawn per user turn, lognormal around `nudge_after_ms`, clipped to `nudge_min_ms`–`nudge_max_ms` (was always
  exactly 5.000 s, a trivial cue).

- **Plugin layer and `ig run`** ([docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)). Everything above the kernel is a
  plugin of one kind (`role`, `node`, `behaviour`, `backend`, `tool`, `agent`, `task`, `scorer`, `sink`, `driver`,
  `latency`, `mixer`): a factory registered with `@plugin("kind", "name", requires=..., config=Dataclass)`; third
  parties add theirs through the entry point group `interaction_gym.plugins`. A run is a list of rows
  `{id, plugin, config}` layered from bundles (`interaction_gym/bundles/*.yml`, `extends:`) and patches that replace a
  row's config by id, plus `--set row.key=value`; resolving validates every row (plugin exists, config fields known
  and typed, requirements and config `refs` to other rows satisfied) and orders rows by their requirements. The
  resolved configuration goes into each episode's `meta.config` with a digest; `ig run <bundle> --dump-config` prints
  it. Built-in wrappers: `kernel/env`, `role/controlled` / `replay` / `user`, `agent/canned` / `vllm_omni` /
  `openai_realtime` / `cascaded`, `backend/chat` / `tool_chat` / `tts` / `asr` / `fake_chat` / `tts_fake`,
  `tool/functions` + `node/tool_world`, `task/inline` / `jsonl`, `scorer/interaction` / `timing`, `sink/jsonl` /
  `html` / `stdout`, `driver/eval` (concurrency, resume from the jsonl sink). Bundles `core` and `minimal`. The
  existing classes are wrapped, not changed; `tests/test_plugins.py` checks the composed episode equals the one built
  by hand. New dependency: PyYAML.
- **Audio MultiChallenge as a bundle** (`ig run audiomc`, `audiomc_cascaded`): `examples/audiomc_ab.py run` as a
  composition, checked against the script frame for frame (`tests/test_plugins_audiomc.py`; the parity table is in
  docs/ARCHITECTURE.md §8). For it: the `source` plugin kind (`script`, `llm`, `audiomc_script`, `audiomc_replan`; a
  `role/user` names its source row), `task/audiomc`, `backend/clone_fallback` (`clients.CloneWithFallback`),
  `backend/chat` `defaults` and `seed: episode` (every call carries the running episode's seed, what the runners did
  by building one client per episode), `role/controlled` `preset` (a duplex model's chunk), `agent/vllm_omni`
  `preset` / `instructions`, `agent/cascaded` with dict `endpointing` / `latency` and the shared per-pair cache,
  `sink/agent_traces`, `role/user` `benchmark: true` and `soundscape`. `driver/eval` gained what the A/B scripts
  shared: `arms` (each a patch layer; one (task, seed) runs through the arms in order sharing an
  `EpisodeContext.cache`; output `out/<tag>/<arm>/`, episode ids `<tag>/<task>/s<seed>/<arm>`, the layout the
  scripts' `report` commands read), `retries` / `retry_wait_s` / `retry_jitter_s`, `warmup` (one episode per server
  behind the agent URL), the output-mode check on resume, `run_id`, and `meta.condition` / `task_id` / `agent_name`.
  Config strings may reference the environment (`${IG_LLM_URL:-http://127.0.0.1:8000/v1}`); a patch that swaps a
  row's `plugin` drops the old config.
- **Full-Duplex-Bench v2 as a bundle** (`ig prepare fdb2` + `ig run fdb2`; `fdb2_confirm`, `fdb2_cascaded`):
  `examples/fdb2_ab.py` `prepare` + `run` as a composition, checked against the script (`tests/test_plugins_fdb2.py`;
  parity table in docs/ARCHITECTURE.md §8). For it: task sources — a `task` plugin may return an object with
  `tasks()`, `prepare(task, ep)` (the episode's view of a task: an arm's turns or first line, `ep.env` / `ep.meta`
  overrides) and `build(...)` (a preparation stage, `ig prepare`); `task/fdb2` (reference scripts, per-arm views);
  per-episode roles and sources (a `role` / `node` / `source` plugin may return a factory `(EpisodeContext) ->
  object`; `role/user` is one, so an examiner with a line log or a closing tracker starts fresh each episode);
  `source/fdb2_examiner` (`closing`); `backend/chat` `seed_offset`; `!py module:NAME` config values (a prompt
  constant, recorded expanded); `driver/eval` `limit_stride`, `run_id` with `{tag}`, `meta.agent_events`, and a
  node's or source's `episode_meta()` merged into `meta`; a `PluginError` inside an episode (e.g. a missing reference
  script) aborts the run instead of being retried. `backend/fake_chat` `per_episode` (the reply sequence restarts per
  episode, as the scripts' per-episode clients did).
- **Full-Duplex-Bench v3 as a bundle** (`ig run fdb3`; `fdb3_natural`, `fdb3_duplex`): `examples/fdb3_ab.py run` as a
  composition, checked against the script (`tests/test_plugins_fdb3.py`; parity table in docs/ARCHITECTURE.md §8).
  For it: `task/fdb3` (per-recording caps, `meta.recording`), `source/fdb3_user`, `tool/fdb3_mock`, `node/tool_world`
  `latency_by_task` (a world per episode, the latency from the recording's profile), `agent/vllm_omni`
  `instructions_vars` (a prompt template filled per task: the caller's domain), `scorer/fdb3_quick` (the runner's
  `eval.benchmark`). Rows keep their layer order through `--dump-config` and the A/B arms: the kernel deals each node
  its rng in the order nodes are given, so the order is part of the configuration.
- **Parity runs on real servers** (`tools/parity/`): a record / replay proxy for the model servers, an episode
  comparer and a stage runner; every benchmark's `main` script and its bundle ran on one GH200 node (Qwen3.8-27B,
  MiniCPM-o 4.5 duplex, Qwen3-TTS, Qwen3-ASR) and ended identical in every field — docs/ARCHITECTURE.md §8 lists
  what the runs caught: the agent's label (`Run.agent_label`), the seeded judges, the described seed, the warm-up.
- **τ-bench and the OpenAI Realtime demo as bundles** (`ig run tau`, `ig run openai_realtime`): `examples/tau_mock.py`
  as a composition — `task/tau`, `tool/tau` (the domain's tools on `node/tool_world`: the tool seam with an external
  provider), `agent/tau_oracle`, `scorer/tau` (the official reward → `eval.reward`); and the all-hosted demo
  (`backend/chat` / `backend/tts` with no `base_url`, `agent/openai_realtime`).
- **The MiniCPM-o suite as bundles** (`ig run minicpmo_suite`, `minicpmo_suite_chat`): `examples/minicpmo_suite.py`
  as compositions — the scenarios in `interaction_gym/data/minicpmo_suite.json` (the script loads it too),
  `task/scenarios` (a set of hand-written caller scenarios, the agent's prompt kept as `scenario.agent_instructions`
  for `instructions_vars`), `sink/pages` (a browsable run with a `note` template per episode, notes.json);
  `role/user` `behaviors` may be a `!py` `Behaviors` preset (`interaction_gym.user:PERSONA`, the realistic user), and
  `--dump-config` / `meta.config` record a resolved `!py` object as its fields. Parity test: `tests/test_plugins_suite.py`.
  The script's `offline-replay` diagnostic (a synthesized noise clip) stays in the script.
- **FD-Bench v1.0 / v1.5, Easy Turn and HumDial as a bundle** (`ig run fdb_baseline`, `--set tasks.bench=easy_turn |
  humdial`): `examples/fdb_baseline.py` as a composition — `task/fdb_samples` (a task per sample and clean variant,
  loaded when its episode starts; `limit` / `spread` per subset), `role/fdb_sample` (the recording replayed exactly:
  the episode is `input.wav` long, the residual input a background track), `scorer/fdb_sample_metrics`
  (`eval.benchmark`), `report/fdb_baseline` (`ig report fdb_baseline`: the official metrics, optional judges,
  `summary.json`, pages; the script's `report` runs the same code from `interaction_gym.benchmarks.reports`). The
  driver's `group_by` (a path into `task.scenario`) writes each group's episodes under `<out>/<group>/` and resumes
  from every group (`meta.group`); a task source may hand objects to the roles (`EpisodeContext.data`) and set the
  episode's background tracks (`ep.env.background`). Parity test: `tests/test_plugins_fdb_baseline.py`.
- **SOP service calls as a bundle** (`ig run sop_calls`): `examples/sop_calls.py` as a composition, the SOP package
  serving three seams — `task/sop_calls` (the scenarios, now `interaction_gym/data/sop_calls.json` via
  `sop_task.scenarios()` / `task_of()`, which the script loads too; per-episode `meta.policy`, `eval.verifier`, the
  scenario's `max_ms`), the controlled role's instructions (`agent/*` `instructions_by_task: module:function` +
  `instructions_args`, here `sop_task.agent_instructions` with the format), `scorer/sop_judge` (`sop_task.judge` →
  `eval.reward`, `meta.sop_judge`; scorers may be async and may write into the episode); plus `sink/sop_pages`
  (notes, judge results, viewer pages) and `report/sop_rejudge` (`ig report sop_calls`, the script's `--rejudge`).
  `role/user` `voice.voices: qwen3 | openai` (a speaker catalogue by persona) and `soundscape: {background:
  scenario}` (a track only for tasks that define one). Environment defaults may hold another reference
  (`${IG_JUDGE_URL:-${IG_LLM_URL:-...}}`). Parity test: `tests/test_plugins_sop.py`.
- **Behaviours as objects** (`interaction_gym.behaviours`). What the simulated user does besides its turns runs as
  a list of `Behaviour` objects (`init` / `sounds` / `act` / `due` / `report`), each on its own seeded stream and
  labelling what it produces: `NoiseEvents` and `Asides` (being addressed, being called away) moved out of `UserSim`
  unchanged — the default library equals the historical user frame for frame. `UserSim(behaviours=[...])` (`[]`: a
  user that only speaks); `role/user` `behaviours: [row ids]`; plugins `behaviour/noise`, `behaviour/asides`;
  `meta.user.behaviours`. The decision point while the agent talks is the `Listening` behaviour (the rule interrupt,
  the listener model's LISTEN / BACKCHANNEL / INTERRUPT, the backchannel caps, the calibration barge-ins, the
  held-answer cut-in; hook `while_other_talks`; plugin `behaviour/listening`; `UserSim(interrupt=, listener=)` still
  builds it). Rates still come from `Behaviors` and the persona; the turn itself, pauses and the response delay stay
  in the core for now (docs/ARCHITECTURE.md §8).
- **Roles** ([docs/ROLES.md](docs/ROLES.md)). The role the external policy plays may have any name: `role/controlled`
  `name` (its `out` stream must agree: `assistant` / `assistant.speech`; `policy.speech` stays `agent`). The
  trajectory records `meta.roles` (every role: stream, what it perceives, controlled or which component plays it)
  and `meta.controlled`; `eval.scores` / `eval.duplex`, `interaction.metrics`, the SOP transcript, the viewer's
  headlines and lanes judge relative to the controlled role, so the sides can be swapped (the policy as the user,
  a simulated assistant) or a third role added by configuration alone. Files without `meta.controlled` read as
  `agent`. Schema: `meta.roles`, `meta.controlled`. **Standards per speaker** (`eval.Standard`: `mid_ms`, `width_ms`,
  `early_floor`, `respond_within_ms`; `ASSISTANT_STANDARD`, `CALLER_STANDARD`): `scores(..., standards=)` grades the
  controlled role's reactions to each speaker's turns by that speaker's standard; `role/controlled` `standards:
  {"*": {...}, business: {...}}`; recorded as `meta.standards`. Without it, the assistant standard for everyone, as before.
- **`ig report`.** The benchmark scripts' `report` commands (judges, tables, confidence intervals, pages) moved into
  `interaction_gym.benchmarks.reports` (`audiomc`, `fdb2`, `fdb3`, plus the shared memoized judge, validity and
  timing tables) and run as the `report` plugin kind (`report/audiomc`, `report/fdb2`, `report/fdb3`; a row of each
  benchmark bundle with a `judge_llm` backend row): `ig report fdb2 --out runs/fdb2_ab`. `examples/*_ab.py report`
  call the same functions; the tests check both write identical `rows.json` / `summary.md` on one run.
- **Recorded sounds for online users.** Third-party speech: the noise label `speech` (someone else talking nearby, a
  TV), at `Behaviors.third_party_per_min` onsets per minute on top of the noise rates, recordings only (a sound bank's
  `events/speech/`; no synthetic stand-in, so a missing bank is an error). Voice packs (`task.scenario["voice_pack"]`,
  `user.VoicePack`): a recorded speaker for the simulated user — its voice is cloned from the speaker's own reference
  recording from the first turn on, and its backchannels and asides are that speaker's recordings instead of
  synthesized ones (levelled like the synthesized turns; `meta.user.voice_pack`, `random_events.pack_*`).
  `benchmarks.clip_bank.voice_packs` builds them from a clip bank's real speakers (HumDial, material split, one
  speaker per id prefix) and `clip_bank.speech_events` copies its real third-party speech into a sound bank.
- **Agent proxy.** `interaction_gym.agent_proxy` (`python -m interaction_gym.agent_proxy --backends ...`): one
  WebSocket address in front of several duplex agent servers. A vLLM-Omni server runs a single Thinker (no
  data-parallel Thinker yet), so several GPUs mean several servers; duplex sessions are stateful, so the proxy
  balances per connection — each session goes to the server with the fewest open sessions (ties rotate) and stays
  there; sessions queue when every server is at `--max-sessions` (1013 after `--queue-timeout-s`); a server that
  refuses is skipped; close codes pass through; plain HTTP returns the open sessions per server. The reference
  deployment starts it on `AGENT_PORT` (8009) and prints it as the one `IG_AGENT_URL` (the runners used to reach only
  the first of the four servers). `servers_behind(url)` lets the FD-Bench v2 / v3 and Audio MultiChallenge runners
  warm up one throw-away session per server. The extra hop measured well under a millisecond per round trip.
  docs/agent_server.md records the future alternative (Thinker data parallelism inside vLLM-Omni).
- **OpenAI API backends (non-duplex).** `OpenAIChat`, `OpenAISpeech`, `OpenAITranscribe` and the cascaded agent's
  `ToolChat` reach `api.openai.com` (by the URL's host, `api="openai"`, or `.openai(model)`): key from
  `$OPENAI_API_KEY`; retries with backoff on 429 (not an exhausted quota), 5xx and dropped connections, honouring
  `Retry-After`; local-server request fields not sent; `max_tokens` → `max_completion_tokens` with `reasoning_tokens`
  headroom on reasoning models; a field the API refuses for a model (e.g. `temperature` while it reasons) dropped and
  the request retried, then never sent again by that client; 4xx errors carry the API's message. `describe()` records
  `provider` and `not_sent`; every client (local too) counts `usage` (requests, tokens incl. reasoning, TTS characters,
  ASR seconds). Hosted TTS gets raw 24 kHz PCM, no `seed` / `language`, and raises on cloning;
  `user.OPENAI_TTS_VOICES` is a preset-voice catalogue for `pick_voice`. `ToolChat` is always native on the hosted API
  and takes `api_key_env` / `retries` / `timeout`.
- **OpenAI Realtime agent.** `agents.openai_realtime.OpenAIRealtimeAgent`: a `gpt-realtime*` model as the agent (server
  or semantic VAD turns, interruptible, session tools as function tools). Probed first (gpt-realtime-mini): turn
  detection counts received audio, not wall time (4x sending moved no boundary; 6 s send pauses, at a turn's end or
  mid-word, detected nothing; 12 s idle kept the session). So the microphone is real-time paced and the env's stalls
  are simply not sent; a reply starts at the simulated time the server began it plus its first-audio wall latency
  (unaffected by stalls); playback is contiguous (`underrun="wait"` holds the env while a slow stream catches up —
  0.7x real time was measured — or `"silence"`); user speech stops playback and the server's item is truncated to what
  was heard (deleted if nothing was). `usage` from `response.done`, per-response timing in `trace()`;
  `meta.agent.reproducible: false`. **Barriers:** over a WebSocket the server's turn-detection events queue behind
  reply audio already sent (the server produces a reply far faster than real time; an interruption detected at 10.9 s
  of audio reached the client at 29 s), so while the agent is active and the microphone carries sound each step ends
  with an in-order barrier (`conversation.item.retrieve` of a non-existent item) and the env waits for its answer;
  barge-ins are then cut where the server detected them (live: user at 11.0 s, cut at 11.3 s). `trace()` records
  `input_lag` per turn-detection event, `barriers` and `client_events`; a warning fires once when an event lands over
  1 s late (the network is part of the measurement — documented in the module and Getting started).
  `audio_format="pcmu"` (8 kHz mu-law, 8x less to download). Keepalive pongs may be late (they queue too) without
  closing the session. `examples/openai_realtime_demo.py` runs it against an all-OpenAI user;
  `examples/openai_realtime_checks.py` runs live checks (barge-in, backchannel, tools, semantic VAD, silence
  underrun, pcmu — all passed on gpt-realtime-mini, 2026-10-22). Tests against a local stand-in with sample-based VAD,
  a slow stream and a slow link.
- **SOPs: one source format, pluggable presentation.** `interaction_gym.sop`: an SOP as data (actions whose conditions
  combine with `all` / `any` / `chain`, each `ask` or `look_up`, with `on_fail` alternatives), the logic to check an
  agent against it (`holds`, `witnessed`, `refuted`), and formats as plugins: `structured`, `list` (keeps the logic,
  unlike SOPBench's flat list), `code`, `mermaid`, plus `@register_format` and the `interaction_gym.sop_formats` entry
  point. `interaction_gym.sop_task`: spoken SOP tasks for agents without tools (what they would look up is "their
  screen"), judged by an LLM report of what happened plus rules on the SOP tree (`decision_correct`,
  `procedure_followed`, `details_correct`). `examples/sop_calls.py` turns the old service calls (restaurant, clinic,
  shop) into SOP tasks, two to be done and two to be declined, with MiniCPM-o 4.5. The viewer's SOP card also shows the
  agent's screen and the ground truth, and Evaluation shows the judge's report. `OpenAIChat(timeout=)`. docs/SOP.md.
- **Chinese SOPs.** An SOP's `lang` (`en`, `zh`) sets the language of the built-in formats' own words and of the agent's
  frame in `sop_task`. `examples/sop_calls.py` adds four calls in Mandarin: a courier changing a parcel's address and a
  hotel's late checkout, each with a caller to serve and one to decline.
- **Task categories, SOP policy and verifier in the trajectory and viewer.** `meta.categories` tags a task as `chitchat`,
  `sop` and/or `tool_call` (several allowed; from `task.scenario["categories"]`, else inferred by `traj.categories`);
  `meta.policy` holds the procedure the agent had to follow (`sopbench.policy(task)`); `eval.verifier` describes the
  task's own checker (`VERIFIER` in `sopbench`, `colbench`, `browsergym`; `traj.episode(..., verifier=)`). The viewer
  shows category tags in the header, sidebar (with a filter) and run index, an "SOP policy" card (the requested
  action's conditions, then the whole SOP), and splits Evaluation into Content (reward, verifier, each check and what
  it checks; left empty for open conversation) and Duplex timing.
- **Procedures: SOPBench.** `integrations.sopbench` runs SOPBench (Li et al. 2025; code MIT, data CC BY 4.0) as a spoken
  task: the user holds the case's goal and information and gives each item only when asked; the agent gets SOPBench's
  assistant prompt with the SOP in one of `FORMATS` (`structured`, `list`, `structured+order`) plus a phone-call note,
  and the domain's functions as tools (one backend per case: the SOP depends on it). `evaluate` is SOPBench's
  directed-graph verifier on the episode's calls and final database. Function responses keep the `(success, value)`
  tuple, as in SOPBench's released trajectories, which its evaluator needs; replaying those GPT-4o runs gives the same
  verdict on 586 of 593 cases (the rest changed in SOPBench's code since). Read from a checkout
  (`third_party/sopbench` or `SOPBENCH_PATH`), not shipped. `examples/sopbench_demo.py`.
- **Computer use: BrowserGym.** `integrations.browsergym` wraps a BrowserGym task (e.g. MiniWoB++) as a tool backend:
  `read_page`, `click`, `fill`, `select_option`, `press`, `scroll` act on a real Chromium page and return its
  accessibility tree; the page's instruction is what the simulated user says; `evaluate` returns the benchmark's
  reward. Browsers cannot be copied, so these episodes do not fork. `examples/browsergym_demo.py`.
- **Images in tool results.** `ToolResult.images` (PNG bytes, e.g. a screenshot) are stored by the media store
  (`MediaStore.put_image`) and referenced from the call (`tool_calls[].images`, docs/FORMAT.md §4.5); the viewer's state
  panel shows the newest screenshot at the cursor, and `scripts/build_site.py` copies them.
- **Shared screens: screen sharing and co-browsing.** `integrations.screenshare`: the caller fills in a web page themselves
  (the simulated user calls the browser's tools on `user.tool_call`) while the agent watches the page as video
  (`video.SCREEN`, `ToolWorld(screen=...)`) and listens, and has to say so in time when what the caller does differs
  from what they said they wanted. `integrations.cobrowse`: the agent operates the page for the caller on a screen both
  see; *drive* tasks (the caller watches and corrects a misspoken name, a box named by where it is) and *handoff* tasks
  (the caller types their own password; the agent has to see when it is in). Screens: BrowserGym MiniWoB++ pages,
  `integrations.openapps` (OpenApps, Meta FAIR, CC BY-NC 4.0: a desktop of everyday apps, tasks asked by voice, some
  one part at a time or with one value misspoken) and `integrations.autowebworld` (AutoWebWorld, MIT: FSM-synthesized
  sites; a task is a target for the site's state, written per site). Examples: `examples/screenshare_demo.py`,
  `cobrowse_demo.py`, `openapps_demo.py`, `autowebworld_demo.py`; recorded episodes on the site's co-browsing tabs.
- **Collaborative coding: ColBench.** `integrations.colbench` runs ColBench Backend Programming (SWEET-RL) as a spoken
  task: the user says the description and answers from the hidden reference code with ColBench's simulator prompt;
  the agent sees the signature, asks, and hands in the function with `submit_code`; the 10 hidden tests run after the
  episode in a separate process. Original setting: the agent cannot run code. ColBench's prompts and data
  (CC BY-NC) are read from a checkout and a download, not shipped. `examples/colbench_demo.py`.
- **`agents.TranscriptToolAgent`.** An LLM with tools that hears the user's transcript (no ASR) and speaks through a
  TTS: it waits while the user talks, stops speaking when talked over, and sends a round's tool calls as its words start.
- **Recorded background ambience by default.** `Soundscape()`, the `UserSim` default, now uses a sound bank in a
  user cache: `$IG_SOUNDBANK`, else `~/.cache/interaction_gym/soundbank`. If the bank has no ambience yet, the env
  fetches the DEMAND part once (about 80 MB, CC BY-SA 3.0), printing one log line. The new `interaction_gym.noisebank`
  holds this code, shared with `scripts/fetch_noise_banks.py`; `python -m interaction_gym.noisebank` pre-builds the
  bank. If the fetch fails, the env warns once and uses the synthetic stand-ins.
  - To opt out: `IG_SOUNDBANK=synthetic`, or `Soundscape(bank=None)` / `Soundscape(bank="synthetic")`.
  - `IG_SOUNDBANK_FETCH=0` uses an existing bank but never downloads.
  - Noise events are never fetched: MUSAN is 11 GB. They come from the bank if it is a full
    `fetch_noise_banks.py` build, else they are synthetic.
  - Benchmark users (`benchmark_soundscape()`) still use no bank.
  - Clip choice and offset stay seeded by the episode.
  - The tests force `IG_SOUNDBANK=synthetic` (tests/conftest.py).
- **One vLLM-Omni patch for every server feature InteractionGym uses.** `patches/vllm-omni/` has one combined patch
  per supported base, plus its six parts and a README that maps each part to its upstream PR and says when to remove it:
  - `vllm_omni-0.31.0rc1-interactiongym.patch`, for `pip install vllm-omni==0.31.0rc1` with `vllm==0.31.0`;
  - `vllm_omni-main-61cae20d-interactiongym.patch`, for a source checkout of upstream main at `61cae20d`, with the
    upstream tests and docs.

  It contains:
  - input-clocked sessions and `silence_continuation` (vllm-omni#8485, final revision);
  - the token trace, and the MiniCPM-o 4.5 and Qwen3-Omni input-clock opt-ins (follow-ups of #8485);
  - the per-session MiniCPM-o feature extractor (#8638);
  - Thinker-only MiniCPM-o text sessions, ported to the final PR revision.

  vLLM-Omni 0.30.0 is not supported (see the README).
- `scripts/apply_vllm_omni_patch.py`:
  - locates the `vllm_omni` of an environment (`--python`) or a directory (`--target`);
  - checks the version or commit against the supported bases;
  - dry-runs the patch, backs up the touched files and applies it;
  - has `--status` and `--revert` (byte for byte).

### Fixed
- **Words split across a duplex unit are rejoined** (`agents.vllm_omni.rejoin_split`, r12 trajectory review): MiniCPM-o
  decodes each unit's text alone and often opens a unit with a word-initial token mid-word, so the text read by the
  user sim and the judges had "it' s", "garden ing", "£1 0", "9. 30" in 6–8% of agent turns. The adapter drops that
  space only where it is never a real boundary (clitics, suffixes, hyphens, a number continued after a non-space);
  on r12 held-out traces the split patterns fell from 740 to 6. Spelled digits ("6 8 4") are kept.
- `FunctionBackend` returns non-ASCII tool results as the characters themselves (`ensure_ascii=False`), not `\uXXXX`
  escapes: a Chinese tool result read like `\u6d3e\u9001\u4e2d` to the LLM and in the traces.


### Changed
- **vLLM-Omni patch rebuilt on a base that has the lockstep protocol.** [vllm-omni#10788](https://github.com/vllm-project/vllm-omni/pull/10788)
  (MiniCPM-o 4.5 opts into input-clocked sessions, patch part 03) was merged into vLLM-Omni `main` on 2026-11-23
  (`7d0f18e7f`), after #8485 (part 01) on 2026-11-19; no release carries either (0.34.0 was cut before). The new
  `patches/vllm-omni/vllm_omni-main-02895a0b2-interactiongym.patch`, for a source checkout of `main` at `02895a0b2`
  (`vllm==0.34.0`), carries only the three parts that base lacks: 02 token trace, 04 Qwen3-Omni opt-in, 06 Thinker-only
  sessions. Part 04 is now the Qwen3-Omni opt-in alone: the Nemotron VoiceChat, PersonaPlex and AURA hooks, which never
  opted in, are dropped (AURA's does not fit the merged clock, which credits one final segment end per unit). The
  token trace also records empty Talker hand-offs, which the merged code sends for a `<|speak|>` + `<|chunk_eos|>`
  unit and for a unit that opens with the chunk terminator (#10066, #10788), so the trace stays one entry per Talker
  segment. The 0.31.0rc1 patch (six parts) and the `61cae20d` patch are unchanged for the older bases;
  `scripts/apply_vllm_omni_patch.py` knows the new base.
- **vLLM-Omni upstream status.** [vllm-omni#8485](https://github.com/vllm-project/vllm-omni/pull/8485) (input-clocked lockstep sessions, patch part 01) was merged
  into vLLM-Omni `main` on 2026-11-19 (`5363d0b5a`); [#8638](https://github.com/vllm-project/vllm-omni/pull/8638) (part 05) on 2026-10-13, released in 0.32.0. The README
  has a News section; the patch README records both, the differences between the merged #8485 and the `eacc510a`
  revision the patch carries (the adapter works with both), and why the patch is still needed (no release contains
  #8485; the model opt-ins, the token trace and the Thinker-only path are not upstream).
- **Voice packs keep only clips whose labels hold** (r12 trajectory review): a recorded backchannel only if its words
  are a minimal listening token (`user.is_listening_token`: "mm-hmm", "yeah", "嗯嗯", "对对"; clip-bank
  "backchannels" were often replies, "Well said.", "应该没错"); a recorded aside only if marked `"to": "other"`
  (clip-bank "asides" were mostly requests to an assistant, labelled ignore). Others fall back to synthesized lines in
  the pack's voice.
- `pause_p` splits only mid-clause (never right after a full stop) and no longer doubles an ellipsis ("I see....").
- **One-take pauses** (`Behaviors.pause_one_take`, off by default): a user turn said in pieces (a mid-thought
  pause, LLM-placed or `pause_p`) is synthesized once and cut at the quietest point within 250 ms of each piece's
  share of the audio (`user.take_cuts`), instead of one TTS take per piece, which ends each piece like a whole turn.
- The former `examples/serving/reference/patches/{minicpmo_fe_per_session,minicpmo_thinker_only}.patch` are folded
  into the new patch, as parts 05 and 06, and removed. The serving reference, docs/agent_server.md,
  docs/GETTING_STARTED.md and the README now point at `patches/vllm-omni/`.
- `VllmOmniDuplexAgent(trace_tokens=True)` requests the token trace only with `clock="input"`. The patched server refuses
  a traced session without the input clock (`token_trace_requires_input_clock`). A realtime session warns and is not
  traced. `minicpmo_suite.py` traces only its lockstep runs.
- With the patch, lockstep runs on MiniCPM-o 4.5 and Qwen3-Omni only. Nemotron VoiceChat, PersonaPlex and AURA have
  the unit hooks but do not opt in yet: run them in realtime mode. The earlier prototype build enabled them.

## [0.1.0] - 2026-10-09

First public version.

### Added
- **Simulation core.** Event-driven core (`Sim`, `Node`, `Frame`, `Segment` / `Chunk`) and the RL-facing `Env` / `VecEnv`, with `AgentSpec`-driven agent steps on a virtual clock.
- **Simulated users.** `ReplayUser` (open loop) and `UserSim` (closed loop) with `ScriptSource` / `LLMSource`.
  - **Subjective sounds are decided by a model in context.** At the agent's phrase boundaries, `LLMListener` returns LISTEN, BACKCHANNEL or INTERRUPT. When the user interrupts, the user LLM writing the barge-in line also picks its intent (correction / question / stop / other).
  - **Pauses inside a turn are placed by the user LLM.** Their frequency follows the persona's `hesitancy`.
  - **Non-subjective events come from a seeded compound Poisson process.** These are noises by surroundings, remarks to someone nearby (written by the user LLM) and being called away.
  - **A background track is part of the environment context.** It can be silence, white, pink or brown noise, or ambience from a sound bank.
  - **Every behaviour is a user turn.** Each carries the agent behaviour it expects (`respond`, `yield`, `ignore`, `wait`, …).
- **One voice per call.** `Voice` synthesizes the first turn with a neutral delivery and clones every later turn from it (Qwen3-TTS Base). Each turn is trimmed of silence and normalised in level, with one TTS seed per episode.
- **Agents.**
  - `VllmOmniDuplexAgent`, the vLLM-Omni duplex adapter: realtime and input-clocked lockstep, audio or text-only output, token trace.
  - `CascadedAgent`.
  - `CannedAgent`.
  - `meta.agent` records the agent each episode ran.
- **Tools.** `ToolWorld` with stateful backends, simulated latency and discoverable schemas. Adapters for τ²-bench and AutomationBench, with their official evaluators.
- **Trajectory format v1.** It has a JSON Schema (docs/FORMAT.md).
- **Evaluation.**
  - `eval.scores` gives one score per user turn: whether the agent did the expected behaviour, graded by a latency curve when it took the conversation over.
  - Timing metrics, user-turn validity checks, and HTML viewer and agent-trace pages.
- **Benchmarks.** Loaders and metric ports for Full-Duplex-Bench v1.0 / v1.5 / v2 / v3, Easy Turn, HumDial-FDBench and Audio MultiChallenge. FD-Bench v2 / v3 and Audio MultiChallenge run open loop and closed loop, with turn-indexed metrics (pass@N-turn).
- **Release results.** `results/BENCHMARKS.md`: MiniCPM-o 4.5, open vs closed loop.
- **Serving and tooling.**
  - A GPU tuner for serving layouts.
  - A parameterised reference deployment (examples/serving/reference). It includes patches for vLLM-Omni's MiniCPM-o:
    - `minicpmo_fe_per_session.patch`: a per-session audio feature extractor;
    - `minicpmo_thinker_only.patch`: Thinker-only text sessions.
  - `scripts/fetch_noise_banks.py`, which builds a local DEMAND / MUSAN sound bank.

### Defaults worth knowing
- **Benchmark users have no background.** Up to the user's second turn, the closed-loop condition's microphone equals the replayed open-loop condition's (`benchmarks.benchmark_user`).
- **Latency curve.** `eval.latency_score` is `1 / (1 + exp((Δ − 950) / 100))` with Δ in ms: about 1 up to 500 ms, 0.92 at 700 ms, then a fast fall after 800 ms.
- **MiniCPM-o runners.** They default to Thinker-only text output timed at `speech_cps`. `--audio-out` selects the full Thinker + Talker + Code2Wav deployment. The two are not bit-identical, and their results are not directly comparable.

### Notes
- **License.** Apache-2.0, except the Audio MultiChallenge judge prompt (MIT) under `benchmarks/third_party/`; see THIRD_PARTY.md.
- **Full-Duplex-Bench material.** It is CC BY-NC 4.0 (non-commercial) and ships as a separate optional distribution, `interaction-gym-fdbench` in `extras/fdbench/`, which is excluded from the main wheel and sdist.
- **Noise banks.** Only the download / build script is shipped, no audio. DEMAND is labelled CC BY-SA 3.0.
- **Former name.** The project was developed as DuplexInteractionGym. Environment variables use the `IG_` prefix; the former `DIG_` names are still read, with a one-time warning.
