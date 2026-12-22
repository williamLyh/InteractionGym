"""IG streams for AnyDive's paused BenchmarkEnv API. One native session per episode."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import sys
from dataclasses import replace

from ..core import REWARD, SESSION, Frame, Node, Task
from ..tools import CALL, RESULT, ToolCall, ToolResult, ToolSpec
from ..video import VideoFrame


def tasks(benchmark, split):
    from benchmarks.core.episodes import load_episodes
    from benchmarks.envs import resolve_split_path

    out = []
    for episode in load_episodes(resolve_split_path(benchmark, split), benchmark=benchmark):
        cfg = episode.to_dict()
        del cfg["uid"]  # generated anew on every reset, including concurrent repeats
        args = episode.env_args
        if benchmark == "libero":
            key = f"{args['task_id']}-{args['trial_id']}"
        else:
            key = "-".join(str(args[k]) for k in ("config_name", "layout_set", "layout_id", "random_seed"))
        out.append(Task(f"{benchmark}-{episode.data_source}-{key}", scenario={"anydive": cfg}))
    return out


def move_tool(spec):
    def obj(fields):
        return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}

    schema = obj({part: obj({q: {"type": "number"} for q in fields}) for part, fields in spec.action_schema.items()})
    return ToolSpec("move", "Relative motion in cm and radians. Gripper width sign: positive opens, negative closes, "
                    "zero holds. Specify every component. Wait for the result before moving again.", schema)


def valid_move(action, schema):
    if not isinstance(action, dict) or action.keys() != schema.keys():
        return False
    for part, fields in schema.items():
        values = action[part]
        if not isinstance(values, dict) or values.keys() != set(fields):
            return False
        for v in values.values():
            if type(v) not in (int, float) or not -sys.float_info.max <= v <= sys.float_info.max:
                return False
    return True


def _png(camera):
    if camera.png_base64 is not None:
        return base64.b64decode(camera.png_base64, validate=True)
    buf = io.BytesIO()
    camera.image.save(buf, format="PNG")
    return buf.getvalue()


class AnyDiveWorld(Node):
    """One native move or streaming chunk at a time. Only publish effects at the end of its duration."""

    reads = (CALL["agent"],)

    def __init__(self, backend, work_dir=None, bridge_url=None, streaming=False):
        self.streaming = streaming
        self.backend, self.work_dir, self.bridge_url = backend, work_dir, bridge_url
        # AnyDive HTTP /call does not send the uid. Hold one lease across open, all steps and close.
        self.lease = asyncio.Lock() if backend == "http" else None

    def init_state(self, task, rng):
        from benchmarks.core.schema import EpisodeSpec
        from benchmarks.envs import create_env, create_streaming_env

        episode = EpisodeSpec(**task.scenario["anydive"])
        kwargs = {"work_dir": self.work_dir, "backend": self.backend}
        if self.backend == "http":
            kwargs["bridge_url"] = self.bridge_url
        elif episode.benchmark == "libero":
            kwargs["keep_process_alive"] = False
        if self.streaming:
            if episode.benchmark == "libero" and self.backend != "local":
                raise ValueError("AnyDive streaming LIBERO requires the local worker")
            env = create_streaming_env(episode.benchmark, **kwargs)
        else:
            env = create_env(episode.benchmark, **kwargs)
        return dict(env=env, episode=episode, started=False, pending=None, last_sim=0.0,
                    stop=None, moves=0, steps=0, success=False, reason=None, hung_up=None)

    def session(self, task, state):
        spec = state["env"].spec
        tools = [move_tool(spec)]
        if self.streaming:
            tools.append(ToolSpec("stop", "Stop the current move at the next controller chunk boundary. "
                                  "Already executed motion is retained."))
        return dict(instructions=spec.environment_prompt, tools=tools,
                    context={"robot": {"cameras": list(spec.cameras), "control_hz": spec.control_hz,
                                       "clock": "paused", "interruptible": self.streaming}})

    @staticmethod
    def _observation(packet):
        from benchmarks.core.schema import Observation

        return Observation(t_sim=packet.t_sim, t_wall=packet.t_wall, state=packet.state,
                           frames=packet.frames, instruction=packet.instruction, done=packet.done,
                           executed_steps=packet.executed_steps_delta, rewards=[packet.reward],
                           outcome=packet.action_phase, env_end_reason=packet.env_end_reason)

    def _publish(self, state, t, obs, call=None, *, progress=False):
        state["last_sim"] = obs.t_sim
        state["steps"] += obs.executed_steps
        if call:
            state["move_steps"] += obs.executed_steps
            state["move_reward"] += sum(obs.rewards)
            if not progress:
                state["moves"] += 1
        if obs.done:
            state.update(hung_up=t, success=obs.is_success,
                         reason=obs.env_end_reason or ("success" if obs.is_success else obs.outcome or "done"))
        info = dict(executed_steps=obs.executed_steps, t_sim=obs.t_sim, done=obs.done,
                    outcome=obs.outcome, rewards=obs.rewards, env_end_reason=obs.env_end_reason)
        event = dict(info, state=obs.state, instruction=obs.instruction, call_id=call.id if call else None)
        out = [Frame("robot.event", t, event)]
        if not call:
            out.append(Frame("robot.instruction", t, obs.instruction))
        if obs.state is not None:
            out.append(Frame("robot.state", t, obs.state))
        for camera in obs.frames or ():
            out.append(Frame(f"robot.camera.{camera.name}", t, VideoFrame(_png(camera), source=camera.name)))
        if call and not progress:
            # Atomic APIs give per-step rewards, streaming APIs give a sum per chunk.
            content = json.dumps(dict(executed_steps=state["move_steps"], reward=state["move_reward"],
                                      t_sim=obs.t_sim, done=obs.done, outcome=obs.outcome,
                                      env_end_reason=obs.env_end_reason))
            out.append(Frame(RESULT["agent"], t, ToolResult(call.id, call.name, content)))
        if obs.done:
            out.append(Frame(REWARD, t, float(obs.is_success)))
        return out

    async def _schedule(self, state, t, call):
        env = state["env"]
        if self.streaming:
            obs = self._observation(await env.tick_frame())
        else:
            obs = await env.step(call.arguments)
        duration = round(1000 * (obs.t_sim - state["last_sim"]))
        if duration < 0 or (self.streaming and duration == 0 and obs.outcome == "executing" and not obs.done):
            raise ValueError("Invalid AnyDive simulation clock delta")
        state["pending"] = (t + duration, obs, call)

    async def _finish_chunk(self, state, t):
        _, obs, call = state["pending"]
        state["pending"] = None
        more = self.streaming and obs.outcome == "executing" and not obs.done
        out = []
        stop = state["stop"]
        if stop:
            state["stop"] = None
            stopped = more and (await state["env"].preempt_action()).status == "preempted"
            if stopped:
                obs = replace(obs, outcome="preempted")
                more = False
            result = ToolResult(stop.id, stop.name, "Stopped" if stopped else "No remaining motion", error=not stopped)
            out.append(Frame(RESULT["agent"], t, result))
        out.extend(self._publish(state, t, obs, call, progress=more))
        if more:
            await self._schedule(state, t, call)
        return out

    async def step(self, state, t, inbox):
        from benchmarks.core.schema import ClockMode

        env = state["env"]
        out = []
        if not state["started"]:
            if self.lease is not None:
                await self.lease.acquire()
            state["started"] = True
            if self.streaming:
                packet = await env.start_stream(state["episode"], clock_mode=ClockMode.PAUSED, stream_hz=5.0)
                obs = self._observation(packet)
            else:
                obs = await env.open(state["episode"], clock_mode=ClockMode.PAUSED)
            out.extend(self._publish(state, t, obs))
        for frame in inbox:
            call = frame.data
            if not isinstance(call, ToolCall):
                continue
            if state["hung_up"] is not None:
                error = "Episode finished"
            elif call.name == "stop" and self.streaming:
                if state["pending"] and not state["stop"] and not call.arguments:
                    state["stop"] = call
                    continue
                error = "Expected stop() during a move without another pending stop"
            elif state["pending"]:
                error = "Move in progress"
            elif call.name != "move" or not valid_move(call.arguments, env.spec.action_schema):
                error = "Expected move with all components as finite numbers"
            else:
                state.update(move_steps=0, move_reward=0.0)
                if self.streaming:
                    await env.submit_action(call.arguments, action_id=call.id)
                await self._schedule(state, t, call)
                continue
            out.append(Frame(RESULT["agent"], t, ToolResult(call.id, call.name, error, error=True)))
        if state["pending"] and t >= state["pending"][0]:
            out.extend(await self._finish_chunk(state, t))
        return out, state["pending"][0] if state["pending"] else None

    def fork(self, state, n):
        raise NotImplementedError("Live AnyDive sessions cannot be forked. Run independent episodes.")

    async def close(self, state):
        if state["started"]:
            state["started"] = False
            try:
                env = state["env"]
                await getattr(env, "shutdown", env.close)()
            finally:
                if self.lease is not None:
                    self.lease.release()


class PoseReplay:
    """Send one move at a time. An omitted script probes each arm by moving up 1 cm."""

    def __init__(self, actions):
        self.actions = actions
        self.index = 0
        self.waiting = None

    def act(self, t, obs):
        for f in obs:
            if f.stream == SESSION and self.actions is None:
                tool = next(tool for tool in f.data.tools if tool.name == "move")
                self.actions = [{k: {q: float(q == "z") for q in v["required"]}
                                 for k, v in tool.parameters["properties"].items()}]
            if f.stream == RESULT["agent"] and f.data.id == self.waiting:
                if f.data.error:
                    raise ValueError(f.data.content)
                self.waiting = None
        if self.waiting or self.index >= len(self.actions):
            return []
        move = self.actions[self.index]
        self.index += 1
        self.waiting = f"move-{self.index}"
        return [Frame(CALL["agent"], t, ToolCall(self.waiting, "move", move))]
