"""``world.robodojo`` against a stand-in for the IG_Bridge server: the node drives the scene through skills, grasps are
judged from where things are, and the episode's layout must be the task's."""

import asyncio
import math
import random

import pytest

from interaction_gym.core import Task
from interaction_gym.tools import ToolCall
from interaction_gym.world import rd_tasks
from interaction_gym.world.node import RobotWorld
from interaction_gym.world.robodojo import TABLE_Z, RoboDojoScene, from_world


class FakeBridge:
    """Arms move their grasp point 1 cm a step toward the target; a closing gripper takes the object between its
    fingers (``slip``: the object stays behind when the hand lifts)."""

    url = "fake://"

    def __init__(self, task: Task, slip: bool = False, unreachable_y: float = 1.0):
        self.task, self.slip, self.unreachable_y = task, slip, unreachable_y
        self.objects = {o["label"]: [o["pos"][0], o["pos"][1] - 0.50, TABLE_Z + o["height"] / 2] for o in task.initial_state["objects"]}
        self.heights = {o["label"]: o["height"] for o in task.initial_state["objects"]}
        self.arms = {"left": {"p": [-0.3, -0.2, 0.92], "to": None, "grip": 1.0, "goal": 1.0, "held": None},
                     "right": {"p": [0.3, -0.2, 0.92], "to": None, "grip": 1.0, "goal": 1.0, "held": None}}
        self.ended = False

    def _state(self):
        return {"steps": 0, "arms": {a: {"point": list(v["p"]), "grip": v["grip"], "moving": v["to"] is not None or v["grip"] != v["goal"]}
                                    for a, v in self.arms.items()},
                "objects": {k: {"pos": list(p), "rot": [1, 0, 0, 0]} for k, p in self.objects.items()}}

    def call(self, path, body=None):
        if path == "/info":
            return {"ig_task": self.task.id, "objects": [{"label": k, "pos": list(p)} for k, p in self.objects.items()],
                    "arms": {a: {"point": list(v["p"])} for a, v in self.arms.items()}}
        if path == "/move":
            if body["point"][1] > self.unreachable_y:
                return {"ok": False, "status": "Fail"}
            self.arms[body["arm"]]["to"] = list(body["point"])
            return {"ok": True}
        if path == "/grip":
            self.arms[body["arm"]]["goal"] = 1.0 if body["open"] else 0.0
            return {"ok": True}
        if path == "/halt":
            for v in self.arms.values():
                v["to"] = None
            return {"ok": True}
        if path == "/end":
            self.ended = True
            return {"ok": True}
        if path.startswith("/frame"):
            return {}
        if path == "/place":
            if body["label"] in self.objects:
                self.objects[body["label"]] = list(body["pos"])
            return {"ok": True}
        assert path == "/tick", path
        for _ in range(body["n"]):
            for v in self.arms.values():
                if v["to"] is not None:
                    d = math.dist(v["p"], v["to"])
                    v["p"] = list(v["to"]) if d <= 0.01 else [p + (q - p) * 0.01 / d for p, q in zip(v["p"], v["to"])]
                    if v["p"] == v["to"]:
                        v["to"] = None
                if v["grip"] != v["goal"]:
                    v["grip"] = v["goal"]
                    if v["goal"] == 0.0:  # closing: whatever is between the fingers
                        v["held"] = next((k for k, p in self.objects.items() if math.hypot(p[0] - v["p"][0], p[1] - v["p"][1]) < 0.02
                                          and abs(p[2] - v["p"][2]) < 0.03), None)
                    else:
                        if v["held"]:
                            self.objects[v["held"]][2] = TABLE_Z + self.heights[v["held"]] / 2  # it falls onto the table
                        v["held"] = None
                if v["held"] and not (self.slip and v["p"][2] > TABLE_Z + 0.06):
                    k = v["held"]
                    self.objects[k] = [v["p"][0], v["p"][1], v["p"][2]]
                elif v["held"]:
                    self.objects[v["held"]][2] = TABLE_Z + self.heights[v["held"]] / 2
                    v["held"] = None
        return self._state()


def _world(task, **kw):
    scene = RoboDojoScene()
    scene.bridge = FakeBridge(task, **kw)
    return RobotWorld(scene, tick_ms=40, render_every=1000, skills=("put", "pick", "stop", "home")), scene


async def _run(world, st, call, until_ms=40000):
    out = await world._call(st, 0, call)
    t = 0
    while st["skill"] is not None and t < until_ms:
        t += world.tick_ms
        out += await world._tick(st, t)
    return out


def _events(frames):
    return [f.data["type"] for f in frames if f.stream == "world.event"]


def test_put_moves_the_cube_into_the_bowl():
    task = rd_tasks.make_task(0, "color")
    world, scene = _world(task)
    world._publish = lambda st, t, rasters: asyncio.sleep(0, result=[])  # (no pictures here)
    st = world.init_state(task, random.Random(0))
    target = task.criteria["goal"]["object"]
    out = asyncio.run(_run(world, st, ToolCall("c1", "put", {"object": target, "target": "bowl"})))
    ev = _events(out)
    assert ev.index("grasped") < ev.index("released") < ev.index("skill_done")
    assert st["scene"]["objects"][target]["in"] == "bowl"
    asyncio.run(world.close(st))
    assert scene.bridge.ended


def test_a_slip_is_a_dropped_object_and_the_skill_fails():
    task = rd_tasks.make_task(0, "color")
    world, _ = _world(task, slip=True)
    world._publish = lambda st, t, rasters: asyncio.sleep(0, result=[])
    st = world.init_state(task, random.Random(0))
    out = asyncio.run(_run(world, st, ToolCall("c1", "put", {"object": task.criteria["goal"]["object"], "target": "bowl"})))
    ev = _events(out)
    assert "grasped" in ev and "dropped" in ev and "skill_failed" in ev and "skill_done" not in ev


def test_an_unreachable_pose_fails_the_skill():
    task = rd_tasks.make_task(0, "color")
    world, _ = _world(task, unreachable_y=-0.10)  # the bowl stands at world y = -0.06
    world._publish = lambda st, t, rasters: asyncio.sleep(0, result=[])
    st = world.init_state(task, random.Random(0))
    out = asyncio.run(_run(world, st, ToolCall("c1", "put", {"object": task.criteria["goal"]["object"], "target": "bowl"})))
    ev = _events(out)
    assert "blocked" in ev and ev[-1] == "skill_failed"


def test_the_layout_must_be_the_tasks():
    a, b = rd_tasks.make_task(0, "color"), rd_tasks.make_task(1, "sort")
    scene = RoboDojoScene()
    scene.bridge = FakeBridge(a)
    with pytest.raises(RuntimeError, match="serves layout"):
        scene.reset(b, random.Random(0))


def test_layouts_follow_the_tasks():
    tasks = rd_tasks.make_tasks()
    scenes = rd_tasks.layouts(tasks)
    assert [s["task"] for s in scenes] == [t.id for t in tasks]
    for t, s in zip(tasks, scenes):
        labels = {i["label"] for i in s["items"]}
        assert {o["label"] for o in t.initial_state["objects"]} <= labels
        assert {p["id"] for p in t.initial_state["places"]} <= labels
        for i in s["items"]:  # everything within the arms' top-down reach (world y <= -0.06)
            assert i["y"] <= -0.06 + 1e-9
    assert from_world([0.0, -0.5, TABLE_Z]) == [0.0, 0.0, 0.0]


def test_the_person_takes_the_object_the_robot_reaches_for():
    """An act on the robot's first move: the person takes the cube away; the grasp closes on nothing, the skill fails,
    the person says why and now wants the other cube, and the scorer does not count the taken cube against the robot."""
    task = rd_tasks.make_task(0, "color")
    target = task.criteria["goal"]["object"]
    other = next(o["id"] for o in task.initial_state["objects"] if o["id"] != target)
    task.scenario["acts"] = [{"on": {"type": "skill_started", "target": target}, "after_ms": 400, "object": target, "to": [0.0, 0.75],
                              "say": "我自己拿吧。", "goal": {"object": other, "place": "bowl"}, "label": "take_over"}]
    world, scene = _world(task)
    world._publish = lambda st, t, rasters: asyncio.sleep(0, result=[])
    st = world.init_state(task, random.Random(0))
    out, _ = asyncio.run(world._acts(st, 0, asyncio.run(world._call(st, 0, ToolCall("c1", "put", {"object": target, "target": "bowl"}))), None))
    t, nxt = 0, 0
    while st["skill"] is not None and t < 40000:
        t += world.tick_ms
        frames, nxt = asyncio.run(world.step(st, t, []))
        out += frames
    ev = [f.data for f in out if f.stream == "world.event"]
    kinds = [e["type"] for e in ev]
    assert kinds.index("human_act") < kinds.index("human_moved") < kinds.index("grasp_empty")
    act = next(e for e in ev if e["type"] == "human_act")
    assert act["say"] == "我自己拿吧。" and act["goal"]["object"] == other
    assert "grasped" not in kinds and kinds[-1] == "skill_failed"
    assert st["scene"]["objects"][target]["by_human"] and st["scene"]["objects"][target]["pos"][1] == 0.75


def test_restore_puts_an_object_back_where_it_stood():
    task = rd_tasks.make_task(0, "color")
    oid = task.criteria["goal"]["object"]
    world, _ = _world(task)
    world.skills += ("restore",)
    world._publish = lambda st, t, rasters: asyncio.sleep(0, result=[])
    st = world.init_state(task, random.Random(0))
    start = list(st["start"][oid])
    asyncio.run(_run(world, st, ToolCall("c1", "put", {"object": oid, "target": "bowl"})))
    assert st["scene"]["objects"][oid]["in"] == "bowl"
    out = asyncio.run(_run(world, st, ToolCall("c2", "restore", {"object": oid})))
    assert _events(out)[-1] == "skill_done"
    p = st["scene"]["objects"][oid]["pos"]
    assert st["scene"]["objects"][oid]["in"] is None and math.hypot(p[0] - start[0], p[1] - start[1]) < 0.04
