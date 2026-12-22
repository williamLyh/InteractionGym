"""Protocol tests for the optional AnyDive checkout. No simulator or GPU needed."""

import asyncio
import json

import pytest

from interaction_gym import Frame
from interaction_gym.integrations.anydive import tasks, valid_move
from interaction_gym.plugins import Composition, compose
from interaction_gym.plugins.builtin.drivers import run_episode
from interaction_gym.plugins.registry import EpisodeContext
from interaction_gym.tools import CALL, ToolCall


def test_strict_move():
    schema = {"arm": ("x", "y")}
    assert valid_move({"arm": {"x": 1, "y": -0.2}}, schema)
    for bad in [None, {}, {"arm": None}, {"arm": {"x": 1}}, {"arm": {"x": 1, "y": 1, "z": 0}}]:
        assert not valid_move(bad, schema)
    for bad in [float("inf"), float("nan"), 10 ** 400, True, "1"]:
        assert not valid_move({"arm": {"x": bad, "y": 0}}, schema)


def build(name):
    pytest.importorskip("benchmarks.envs")
    return compose(Composition.bundle("anydive_" + name).resolve())


@pytest.mark.parametrize("name,smoke,full", [("libero", 4, 2000), ("robodojo", 2, 328)])
def test_native_split_identity(name, smoke, full):
    run = build(name)
    all_ids = {task.id for task in tasks(name, "all")}
    assert len(run.tasks) == smoke and len(all_ids) == full
    assert all(t.id in all_ids and "uid" not in t.scenario["anydive"] for t in run.tasks)
    if name == "libero":
        assert len(tasks(name, "goal_val")) == 100


class Picture:
    size = (2, 2)

    def save(self, buf, format):
        assert format == "PNG"
        buf.write(b"picture")


class Simulator:
    """Only the simulator is a double. Exercise AnyDive's real episode/clock/observation conversion."""

    def __init__(self):
        self.opened = []
        self.closed = []
        self.moves = []

    def obs(self, action, cameras):
        if action:
            self.moves.append(action)
        return dict(state={"arm": {"z": 5 if action else 4}}, images=[Picture()] * cameras,
                    instruction="Lift", done=bool(action), rewards=[1.0] if action else [],
                    actions=[[0.1] for _ in range(3)] if action else [], outcome="success" if action else None)

    async def rollout(self, args, history, action):
        return self.obs(action, 2)

    async def open(self, uid, args):
        self.opened.append(uid)
        return self.obs(None, 3)

    async def step(self, uid, action):
        assert uid in self.opened
        return self.obs(action, 3)

    async def close_episode(self, uid):
        self.closed.append(uid)


@pytest.mark.parametrize("name,cameras,duration", [("libero", ["agentview", "wrist"], 150),
                                                    ("robodojo", ["head", "left_wrist", "right_wrist"], 120)])
def test_all_smoke_episodes(name, cameras, duration):
    run = build(name)
    sim = Simulator()
    run.nodes["world"].backend = sim

    async def exercise():
        return await asyncio.gather(*(run_episode(run, EpisodeContext(task, 0, None, {}, task.id)) for task in run.tasks))

    records = asyncio.run(exercise())
    assert len(sim.moves) == len(records) == len(run.tasks)
    assert sim.opened == sim.closed
    for record, env, _ in records:
        assert env.sim.reward == 1
        assert record["eval"]["outcome"] == dict(success=True, done=True, reason="success", moves=1,
                                                 steps=3, t_sim=duration / 1000)
        assert [f.data.source for f in env.log if f.stream.startswith("robot.camera.")] == cameras * 2
        assert [f.t for f in env.log if f.stream == "robot.state"] == [0, duration]
        assert [f.t for f in env.log if f.stream == "tool.result"] == [duration]
        assert record["turns"][0]["tool_calls"][0]["result_time"] == duration
        json.dumps(record)


def test_paused_move_no_future_observation_or_credit_on_truncation():
    run = build("libero")
    world = run.nodes["world"]
    sim = world.backend = Simulator()

    async def exercise():
        env = run.make_env()
        env.max_ms = 100
        obs = await env.reset(run.tasks[0])
        session = next(f.data for f in obs if f.stream == "session")
        assert session.context["robot"]["interruptible"] is False
        assert [f.data for f in obs if f.stream == "robot.instruction"] == ["Lift"]
        assert len([f for f in obs if f.stream.startswith("robot.camera.")]) == 2
        move = {k: dict.fromkeys(v["required"], 0) for k, v in session.tools[0].parameters["properties"].items()}
        calls = [ToolCall("bad", "move", {}), ToolCall("1", "move", move), ToolCall("2", "move", move)]
        obs, reward, done = await env.step([Frame(CALL["agent"], 0, c) for c in calls])
        assert not done and reward == 0
        assert [(f.data.id, f.data.error) for f in obs] == [("bad", True), ("2", True)]
        assert await env.step([]) == ([], 0, True)
        assert len(sim.moves) == 1
        score = run.scorers["outcome"]({}, env, None)
        assert score["reason"] == "truncated" and score["success"] is None and score["steps"] == 0
        await world.close(env.sim.states["world"])

    asyncio.run(exercise())


def test_http_bridge_serializes_sessions_and_uses_native_schema(monkeypatch):
    """Use the upstream HTTP client, replacing only its transport. Two runs share a single bridge."""
    import io
    import pickle
    import urllib.request

    run = build("robodojo")
    world = run.nodes["world"]
    world.bridge_url = "http://127.0.0.1:18766"
    operations = []

    class Transport:
        def open(self, req, timeout):
            assert req.full_url == world.bridge_url + "/call"
            payload = pickle.loads(req.data)  # generated by the local AnyDive client
            operations.append(payload["op"])
            if payload["op"] == "open":
                assert payload["env_args"]["task_name"] in ("general_pickup", "align_blocks")
                return io.BytesIO(pickle.dumps({"instruction": "lift"}))
            assert payload["action"]["right_arm"]["z"] == 1
            return io.BytesIO(pickle.dumps(dict(executed=2, done=True, rewards=[0], env_end_reason="step_limit")))

    monkeypatch.setattr(urllib.request, "build_opener", lambda *args: Transport())

    async def exercise():
        return await asyncio.gather(*(run_episode(run, EpisodeContext(task, 0, None, {}, task.id)) for task in run.tasks))

    records = asyncio.run(exercise())
    assert operations == ["open", "step", "open", "step"]
    assert all(r["eval"]["outcome"]["success"] is False and r["eval"]["outcome"]["reason"] == "step_limit"
               for r, _, _ in records)


def test_streaming_stop_keeps_executed_motion_and_discards_remaining_chunks():
    run = build("robodojo")
    world = run.nodes["world"]
    sim = world.backend = Simulator()
    world.streaming = True

    def step_obs(action, cameras):
        if action:
            sim.moves.append(action)
        return dict(instruction="lift", executed=3 if action else 0, state={"z": len(sim.moves) * 4})

    sim.obs = step_obs

    async def exercise():
        env = run.make_env()
        obs = await env.reset(run.tasks[0])
        session = next(f.data for f in obs if f.stream == "session")
        assert session.context["robot"]["interruptible"] is True
        assert [tool.name for tool in session.tools] == ["move", "stop"]
        move = {k: dict.fromkeys(v["required"], 0) for k, v in session.tools[0].parameters["properties"].items()}
        move["left_arm"]["z"] = 12  # three native 4 cm chunks
        assert (await env.step([Frame(CALL["agent"], 0, ToolCall("1", "move", move))]))[0] == []
        assert (await env.step([Frame(CALL["agent"], 40, ToolCall("2", "stop"))]))[0] == []
        obs, reward, done = await env.step([])
        assert not reward and not done
        assert [(f.t, f.data) for f in obs if f.stream == "robot.state"] == [(120, {"z": 4})]
        results = {f.data.id: f.data for f in obs if f.stream == "tool.result"}
        assert not results["2"].error and json.loads(results["1"].content)["outcome"] == "preempted"
        assert len(sim.moves) == 1 and sim.moves[0]["left_arm"]["z"] == 4
        await env.step([Frame(CALL["agent"], 120, ToolCall("3", "move", move))])
        for _ in range(8):
            await env.step([])
        assert len(sim.moves) == 4
        last = next(f.data for f in env.log if f.stream == "tool.result" and f.data.id == "3")
        assert json.loads(last.content)["executed_steps"] == 9
        assert [f.t for f in env.log if f.stream == "robot.state"] == [0, 120, 240, 360, 480]
        assert [f.t for f in env.log if f.stream == "tool.result"] == [120, 120, 480]
        await world.close(env.sim.states["world"])

    asyncio.run(exercise())
    assert len(sim.opened) == 1 and sim.opened == sim.closed
