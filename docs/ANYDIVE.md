# AnyDive environments in InteractionGym

The robot bundles use [AnyDive's benchmark API](https://github.com/jd-opensource/AnyDive/tree/1eb2a8045224aa1a4997cc9e496a534b2f72d5ee/benchmarks).
Both keep the agent replaceable. The kernel has no AnyDive dependency.

## Simulator quick start

Run from the IG checkout on Linux with Python 3.12 for the IG process. Use a trusted checkout of the benchmark.
The simulator installer creates a separate Python environment for the physics process.

```bash
git clone https://github.com/jd-opensource/AnyDive.git third_party/AnyDive
export ANYDIVE_ROOT="$PWD/third_party/AnyDive"
git -C "$ANYDIVE_ROOT" checkout 1eb2a8045224aa1a4997cc9e496a534b2f72d5ee
export PYTHONPATH="$ANYDIVE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export ANYDIVE_WORK_DIR="$ANYDIVE_ROOT/.rua_work"
WORK_DIR="$ANYDIVE_WORK_DIR" bash "$ANYDIVE_ROOT/benchmarks/deploy/libero/install_libero.sh"

uv run --with pillow ig run anydive_libero --out runs/libero-smoke
uv run --with pillow ig run anydive_libero --set world.streaming=true --out runs/libero-stream
```

LIBERO uses MuJoCo with CPU rendering. The four smoke episodes can run concurrently.
RoboDojo needs a separately provisioned [Isaac Sim 5.1 bridge](https://github.com/jd-opensource/AnyDive/tree/1eb2a8045224aa1a4997cc9e496a534b2f72d5ee/benchmarks/deploy/robodojo).
Use a trusted, dedicated endpoint. The upstream bridge uses Python pickle over HTTP and keeps one current
episode per server. The IG node locks one bridge for the whole episode. Separate processes must have separate
bridges. The existing IG skill bridge has a different protocol.

```bash
export ROBODOJO_BRIDGE_URL=http://127.0.0.1:18766
uv run --with pillow ig run anydive_robodojo --out runs/robodojo-smoke
```

The default agent sends a 1 cm upward delta for each arm. This checks reset, movement and observations.
A move can reach its requested pose while the benchmark task remains unfinished. Inspect
`episodes.jsonl` under `eval.outcome`. Native termination yields a Boolean success. Idle exit,
truncation and errors before a native verdict yield `success: null`. Use a new output directory when changing modes.

| Bundle | Sources | Smoke | All | Views | Native control |
|---|---|---:|---:|---|---:|
| `anydive_libero` | spatial, object, goal, 10 | 4 | 2,000 | agentview, wrist | 20 Hz |
| `anydive_robodojo` | general_pickup, align_blocks | 2 | 328 | head, left_wrist, right_wrist | 25 Hz |

`--set tasks.split=all` uses the upstream split. LIBERO also has `goal_val` with 100 trials already in
`all`. RoboDojo uses 163 pickup layouts and 165 alignment layouts. The upstream task, trial, layout and
random seed stay in `meta.task.scenario.anydive`. IG seeds control IG participants. A fresh session UID
is allocated for each reset. Live sessions do not support forking.

## Controller and clock

`task/anydive` expands the native split. `node/anydive` publishes the environment prompt, a typed `move`
tool, `robot.instruction`, `robot.state` and one `robot.camera.<name>` stream per view. The node logs
`robot.event` frames with native step deltas, state, rewards and end reasons. The per-move tool result
sums steps and rewards across the completed chunks. `scorer/anydive` reads only delivered outcomes.
Raw per-step rewards in atomic mode and native chunk totals in streaming mode stay in the event log.

Replace `agent/pose_replay` with a policy that reads those streams and sends a `ToolCall` on
`policy.tool_call`. Or set `agent.actions` to a list of relative moves in a patch. For LIBERO, one entry is

```yaml
- arm: {x: 0, y: 0, z: 1, roll: 0, pitch: 0, yaw: 0}
  gripper: {width: 0}
```

Translations use centimetres and rotations use radians in the native frame described in the session.
Positive gripper width opens, negative closes and zero holds. RoboDojo requires all four parts
`left_arm`, `right_arm`, `left_gripper` and `right_gripper` on each move. The native controller
handles the motion. IG applies no additional pose compensation.

Both modes use the paused native clock. Only one motion can be in progress. A controller response with
a future simulation time stays private until its duration has elapsed in IG. The solver never advances
on a guessed action. Increase `driver.concurrency` for independent simulators.

* By default a whole move is atomic. The session advertises `context.robot.interruptible=false`.
* With `world.streaming=true`, the node also offers `stop()`. A stop request during a chunk waits for
  that chunk's actual end and asks the backend to discard remaining motion. Only a native preemption
  acknowledgement produces a stopped result. A move that finished first retains its outcome.
  LIBERO takes at most four 50 ms steps per packet. RoboDojo splits a move into native subcommands whose
  durations vary. To change direction, wait for the old move's receipt and send a fresh relative move.
  The policy owns the decision to interrupt, request scheduling and any replanning.
