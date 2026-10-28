"""``RobotWorld``: the robot and its scene as one node of the episode (docs/WORLDSIM.md §4.3).

It advertises the robot's skills in the controlled role's session, executes skill calls as cuttable motion segments,
ticks the scene while something moves (idle otherwise), renders a chunk every ``render_every`` ticks and publishes:

| stream          | data                                    | read by                     |
|-----------------|-----------------------------------------|-----------------------------|
| ``tool.result`` | ``ToolResult``: an ack when a skill starts (its call id), the outcome when it ends (``<id>:done``) | the agent |
| ``robot.camera``| ``VideoFrame`` (pixels only)            | the agent                   |
| ``robot.motion``| ``Segment`` (``kind="motion"``) per skill, cut when stopped or pre-empted | scorers |
| ``world.event`` | ``{"type": skill_started / grasped / missed / dropped / released / skill_done / skill_failed / stopped, ...}`` | the user, scorers |
| ``user.view``   | ``refer.view``: what the picture shows, as data | the user, scorers (never the agent) |

A rendered chunk lands ``render_latency`` after the chunk's last tick; the compute time of the renderer never moves the
simulated clock. The camera picture and the user's view of it are published at the same time, from the same raster:
what the user talks about is what the agent can see.
"""

from __future__ import annotations

import copy
import json
import math
import random

from ..core import Frame, Node, Segment, Task
from ..tools import CALL, RESULT, ToolCall, ToolResult, ToolSpec
from ..video import VideoFrame
from . import refer as R
from .render import Camera, NativeRender, RenderBackend, rasterize
from .scene import CARRY_Z, HOME, Scene, TabletopScene

CAMERA, MOTION, EVENT, VIEW = "robot.camera", "robot.motion", "world.event", "user.view"

_OBJ = {"type": "object", "properties": {"object": {"type": "string", "description": "an object id"}}, "required": ["object"]}
SKILLS = {
    "pick": ToolSpec("pick", "Pick up an object (the gripper must be empty).", _OBJ),
    "place": ToolSpec("place", "Put the held object into a place (a place id).",
                      {"type": "object", "properties": {"target": {"type": "string"}}, "required": ["target"]}),
    "put": ToolSpec("put", "Pick up an object and put it into a place.",
                    {"type": "object", "properties": {"object": {"type": "string"}, "target": {"type": "string"}}, "required": ["object", "target"]}),
    "point": ToolSpec("point", "Point the gripper at an object, to show the user which one you mean.", _OBJ),
    "put_back": ToolSpec("put_back", "Put the held object back where it was picked up from."),
    "home": ToolSpec("home", "Move the arm back to its rest pose."),
    "stop": ToolSpec("stop", "Stop the arm at once (cancels the running skill)."),
    "pause": ToolSpec("pause", "Hold the arm still where it is; the running skill waits (resume() continues it)."),
    "resume": ToolSpec("resume", "Continue the paused skill from where it stopped."),
    "look": ToolSpec("look", "List the objects the camera sees now, left to right."),
}
INSTRUCTIONS = ("You control a robot arm at a table and talk with a person who is in the room but not in the picture. "
                "You see the robot's head camera. Skills are tools: a skill call returns at once when the motion starts; "
                "you are told when it finishes or fails (a result with id '<call id>:done'). One skill runs at a time: a new skill "
                "call replaces the running one, and stop() halts the arm. So after a skill starts, wait for its outcome: call "
                "another skill only when the person asks for something else or tells you to stop, or after a failure. If a request could mean several objects, ask "
                "(you may point() at one) before acting.")
PAUSED = (" If the arm was paused while the person spoke, call resume() unless they asked for something else (then call that "
          "skill) or to stop (then call stop()).")


class Latency:
    """Where a rendered chunk lands after its last tick: a ``latency/*`` plugin returns one."""

    def sample(self, rng: random.Random) -> int:
        return 0


class RobotWorld(Node):
    """``scene`` (a ``Scene``; default ``TabletopScene``), ``render`` (a ``RenderBackend``), ``render_latency`` (a
    ``Latency``), ``tick_ms`` (physics), ``render_every`` (ticks per rendered chunk), ``camera``, ``skills`` (the names
    offered), ``objects``: what the session tells the agent about the objects — ``"ids"`` (id, category, colour: where
    they are, it must see), ``"full"`` (also positions), ``"none"``."""

    def __init__(self, scene: Scene | None = None, render: RenderBackend | None = None, render_latency: Latency | None = None,
                 tick_ms: int = 33, render_every: int = 4, camera: Camera = Camera(), skills=("pick", "place", "put", "put_back", "point", "home", "stop"),
                 objects: str = "ids", ack_ms: int = 0, min_px: int = 6):
        assert objects in ("ids", "full", "none"), objects
        unknown = set(skills) - set(SKILLS)
        assert not unknown, f"unknown skills {sorted(unknown)}; the skills are {', '.join(SKILLS)}"
        self.scene = scene or TabletopScene()
        self.render = render or NativeRender()
        self.render_latency = render_latency or Latency()
        self.tick_ms, self.render_every, self.camera = tick_ms, render_every, camera
        self.skills, self.objects, self.ack_ms, self.min_px = tuple(skills), objects, ack_ms, min_px
        self.reads = (CALL["agent"],)
        self._cache: dict = {}  # the static background per camera: deterministic, shared by every episode

    # ---- the session

    def session(self, task: Task, state=None) -> dict:
        """The skills, the instructions and (``objects``) what the agent is told about the objects: as text in the
        instructions and as data in the context (``{"objects": [{id, cls, color, x?, y?}], "places": [...]}``)."""
        lines, ctx = [], {"language": task.scenario.get("language", "en")}
        if state is not None and self.objects != "none":
            spec, objs = state["scene"]["spec"], []
            for oid, o in spec["objects"].items():
                pos = state["scene"]["objects"][oid]["pos"]
                full = self.objects == "full"
                objs.append({"id": oid, "cls": o.cls, "color": o.color, **({"x": round(pos[0], 3), "y": round(pos[1], 3)} if full else {})})
                lines.append(f"- {oid}: a {o.color} {o.cls}" + (f" at x={pos[0]:+.2f} m, y={pos[1]:.2f} m (x < 0: on the left of the picture)" if full else ""))
            places = [{"id": pid, "cls": p.cls, "color": p.color} for pid, p in spec["places"].items()]
            lines += [f"- {p['id']} (place): a {p['color']} {p['cls']}" for p in places]
            ctx |= {"objects": objs, "places": places}
        text = INSTRUCTIONS + (PAUSED if "resume" in self.skills else "") + ("\n\nObjects (ids for the skills):\n" + "\n".join(lines) if lines else "")
        return {"mode": "all", "instructions": text, "tools": [SKILLS[k] for k in self.skills], "context": ctx}

    # ---- the episode

    def init_state(self, task, rng):
        st = {"scene": self.scene.reset(task, rng), "rng": rng, "skill": None, "ticks": 0, "chunk": [], "render": None,
              "camera": {"width": self.camera.width, "height": self.camera.height}, "t": 0, "seed": rng.getrandbits(31),
              "lang": task.scenario.get("language", "en"), "last_view": None, "n_events": 0, "renders": []}
        return st

    async def close(self, st):
        if st.get("render") is not None:
            await self.render.close(st["render"])
            st["render"] = None

    def fork(self, state, n):
        if state["t"] > 0 and not self.render.forkable:
            raise RuntimeError(f"robot_world: the {self.render.name} renderer cannot fork an episode mid-way (t={state['t']}); fork at t=0")
        rng = state.pop("rng")
        try:
            outs = [copy.deepcopy(state) for _ in range(n)]
        finally:
            state["rng"] = rng
        for o in outs:
            o["rng"] = copy.deepcopy(rng)
        return outs

    async def step(self, st, t, inbox):
        out: list[Frame] = []
        st["t"] = t
        if st["render"] is None:  # the first picture, at the start
            st["render"] = await self.render.open({**st["scene"], "camera": st["camera"]}, st["seed"])
            out += await self._publish(st, t, [rasterize(st["scene"], self.camera, self._cache)])
        for f in inbox:
            if isinstance(f.data, ToolCall):
                out += await self._call(st, t, f.data)
        if st["skill"] is not None and st.get("next_tick", t) <= t:
            out += await self._tick(st, t)
        if st["skill"] is None:
            return out, None
        st.setdefault("next_tick", t + self.tick_ms)
        return out, st["next_tick"]

    # ---- skills

    async def _call(self, st, t, call: ToolCall) -> list[Frame]:
        name, args = call.name, call.arguments or {}
        if name not in self.skills:
            return [Frame(RESULT["agent"], t, ToolResult(call.id, name, f"Error: unknown skill {name}", error=True))]
        if name == "look":
            v = st["last_view"] or {"objects": []}
            listing = [{"id": o["id"], "what": f"{o['color']} {o['cls']}", **({"in": o["in"]} if o["in"] else {}), **({"held": True} if o["held"] else {})}
                       for o in v["objects"]]
            return [Frame(RESULT["agent"], t + self.ack_ms, ToolResult(call.id, name, json.dumps(listing)))]
        out = []
        if name == "pause":
            out = self._pause(st, t, call)
            return out + (await self._still(st, t) if st.get("paused") is not None and len(out) > 1 else [])
        if name == "resume":
            return self._resume(st, t, call)
        if st.get("paused") is not None:  # any other call cancels the paused skill
            out += self._drop_paused(st, t, "stopped" if name == "stop" else "preempted", f"cut by {name}()")
        if st["skill"] is not None:  # a new call (or stop) cuts the running skill
            out += self._end(st, t, "stopped" if name == "stop" else "preempted", f"cut by {name}()")
        if name == "stop":
            self.scene.command(st["scene"], None)
            out.append(Frame(RESULT["agent"], t + self.ack_ms, ToolResult(call.id, name, "stopped")))
            out.append(Frame(EVENT, t, {"type": "stopped"}))
            return out + await self._still(st, t)
        plan, err = self._plan(st, name, args)
        if err:
            return out + [Frame(RESULT["agent"], t + self.ack_ms, ToolResult(call.id, name, f"Error: {err}", error=True))]
        if not plan:  # already so (pick of the object in hand, home at home): nothing moves
            return out + [Frame(RESULT["agent"], t + self.ack_ms, ToolResult(call.id, name, f"{name}: nothing to do, already done"))]
        target = args.get("object") or args.get("target") or (st["scene"]["gripper"]["held"] if name == "put_back" else None)
        dur = self._estimate(st, plan)
        sk = {"id": call.id, "name": name, "args": dict(args), "target": target, "dest": args.get("target") if name in ("place", "put") else None,
              "plan": plan, "k": 0, "t0": t, "seg": Segment(call.id, t, dur, f"{name}({', '.join(map(str, args.values()))})", kind="motion", label=name)}
        st["skill"] = sk
        st.pop("next_tick", None)
        st["next_tick"] = t + self.tick_ms
        desc = ", ".join(f"{k}={v}" for k, v in args.items())
        out.append(Frame(RESULT["agent"], t + self.ack_ms, ToolResult(call.id, name, f"started {name}({desc}); the arm is moving now. You will be told when it finishes or fails "
                                                                           f"(a result '{call.id}:done'); calling another skill before that cuts this one")))
        out.append(Frame(MOTION, t, sk["seg"]))
        out.append(Frame(EVENT, t, {"type": "skill_started", "skill": name, "target": target, **({"dest": sk["dest"]} if sk["dest"] else {}),
                                    "call": call.id}))
        return out

    async def _still(self, st, t) -> list[Frame]:
        """Publish the arm as it halted (with the ticks of the chunk in progress)."""
        st["chunk"].append(rasterize(st["scene"], self.camera, self._cache))
        out = await self._publish(st, t, st["chunk"])
        st["chunk"] = []
        return out

    def _pause(self, st, t, call: ToolCall) -> list[Frame]:
        """The running skill waits where it is: its motion segment is cut (a reaction, for the scorers) and its outcome
        comes after ``resume()``; any other call cancels it."""
        sk = st["skill"]
        if sk is None:
            return [Frame(RESULT["agent"], t + self.ack_ms, ToolResult(call.id, "pause", "nothing is moving"))]
        st["skill"], st["paused"] = None, sk
        st.pop("next_tick", None)
        self.scene.command(st["scene"], None)
        seg = sk["seg"]
        out = [Frame(MOTION, t, seg.cut(t) if t < seg.end else Segment(seg.id, seg.t0, t - seg.t0, seg.data, kind="motion", label=seg.label))]
        out.append(Frame(EVENT, t, {"type": "skill_paused", "skill": sk["name"], "target": sk["target"], "call": sk["id"]}))
        out.append(Frame(RESULT["agent"], t + self.ack_ms, ToolResult(call.id, "pause", f"paused {sk['seg'].data}; the arm holds still. "
                                                                           "resume() continues it; another skill or stop() cancels it")))
        return out

    def _resume(self, st, t, call: ToolCall) -> list[Frame]:
        sk = st.pop("paused", None)
        if sk is None:
            return [Frame(RESULT["agent"], t + self.ack_ms, ToolResult(call.id, "resume", "Error: nothing is paused", error=True))]
        if st["skill"] is not None:  # (a skill started since cancelled the paused one; kept for safety)
            st["paused"] = sk
            return [Frame(RESULT["agent"], t + self.ack_ms, ToolResult(call.id, "resume", "Error: another skill is running", error=True))]
        sk["n_resumed"] = sk.get("n_resumed", 0) + 1
        what = sk["seg"].data
        sk["seg"] = Segment(f"{sk['id']}~{sk['n_resumed']}", t, self._estimate(st, sk["plan"][sk["k"]:]), what, kind="motion", label=sk["name"])
        st["skill"] = sk
        st["next_tick"] = t + self.tick_ms
        return [Frame(MOTION, t, sk["seg"]),
                Frame(EVENT, t, {"type": "skill_resumed", "skill": sk["name"], "target": sk["target"], "call": sk["id"]}),
                Frame(RESULT["agent"], t + self.ack_ms, ToolResult(call.id, "resume", f"started {what} again (resumed); the arm is moving now. "
                                                                         f"You will be told when it finishes or fails (a result '{sk['id']}:done')"))]

    def _drop_paused(self, st, t, how: str, why: str) -> list[Frame]:
        sk = st.pop("paused")
        text = {"stopped": f"{sk['name']} was stopped", "preempted": f"{sk['name']} was cancelled ({why})"}[how]
        return [Frame(RESULT["agent"], t + self.ack_ms, ToolResult(f"{sk['id']}:done", sk["name"], text)),
                Frame(EVENT, t, {"type": f"skill_{how}", "skill": sk["name"], "target": sk["target"], "call": sk["id"], "why": why})]

    def _plan(self, st, name, args) -> tuple[list[dict], str | None]:
        sc = st["scene"]
        spec, g = sc["spec"], sc["gripper"]
        oid, dest = args.get("object"), args.get("target")
        if name in ("pick", "put", "point") and oid not in spec["objects"]:
            return [], f"no object {oid!r}" + (f" ({dest!r} is a place)" if oid in spec["places"] else "")
        if name in ("place", "put") and dest not in spec["places"]:
            return [], f"no place {dest!r}"
        if name in ("pick", "put") and g["held"] is not None and g["held"] != oid:
            return [], f"the gripper is holding {g['held']}; place it first"
        if name in ("place", "put_back") and g["held"] is None:
            return [], "the gripper is empty; pick something up first"
        steps = []
        if name in ("pick", "put") and g["held"] != oid:
            o, h = sc["objects"][oid]["pos"], spec["objects"][oid].height
            steps += [{"op": "move", "to": (o[0], o[1], h + 0.10)}, {"op": "move", "to": (o[0], o[1], h)}, {"op": "grasp", "object": oid},
                      {"op": "move", "to": (o[0], o[1], CARRY_Z + h)}]
        if name in ("place", "put"):
            held = oid or g["held"]
            p = self._slot(sc, dest, held)
            h = spec["objects"][held].height
            steps += [{"op": "move", "to": (p[0], p[1], CARRY_Z + h)}, {"op": "move", "to": (p[0], p[1], h + 0.02)}, {"op": "release"},
                      {"op": "move", "to": (p[0], p[1], CARRY_Z + h)}]
        if name == "put_back":
            held = g["held"]
            o, h = sc["objects"][held].get("origin") or sc["objects"][held]["pos"], spec["objects"][held].height
            steps += [{"op": "move", "to": (o[0], o[1], CARRY_Z + h)}, {"op": "move", "to": (o[0], o[1], h + 0.02)}, {"op": "release"},
                      {"op": "move", "to": (o[0], o[1], CARRY_Z + h)}]
        if name == "point":
            o, h = sc["objects"][oid]["pos"], spec["objects"][oid].height
            steps.append({"op": "move", "to": (o[0], o[1], o[2] + h + 0.12)})
        if name == "home":
            steps.append({"op": "move", "to": HOME})
        return steps, None

    @staticmethod
    def _slot(sc, place: str, oid: str) -> tuple[float, float, float]:
        """Where in ``place`` an object goes: the first of a few spots no other object stands on."""
        p = sc["spec"]["places"][place]
        r = p.radius * 0.5
        others = [o["pos"] for k, o in sc["objects"].items() if k != oid and o["in"] == place]
        for dx, dy in ((0, 0), (-r, r), (r, r), (-r, -r), (r, -r), (0, r), (0, -r)):
            spot = (p.pos[0] + dx, p.pos[1] + dy, 0.0)
            if all(math.hypot(spot[0] - q[0], spot[1] - q[1]) > 0.06 for q in others):
                return spot
        return p.pos

    def _estimate(self, st, plan) -> int:
        """The motion's planned length (the segment's ``dur``; the actual end replaces it)."""
        pos, ms = tuple(st["scene"]["gripper"]["pos"]), 0
        speed = getattr(self.scene, "speed", 0.3)
        for s in plan:
            if s["op"] == "move":
                ticks = math.ceil(math.dist(pos, s["to"]) / (speed * self.tick_ms / 1000))
                ms += max(1, ticks) * self.tick_ms
                pos = tuple(s["to"])
            else:
                ms += self.tick_ms
        return ms

    async def _tick(self, st, t) -> list[Frame]:
        sk, sc, out = st["skill"], st["scene"], []
        step = sk["plan"][sk["k"]]
        self.scene.command(sc, step)
        events = self.scene.tick(sc, self.tick_ms)
        st["ticks"] += 1
        failed = None
        for ev in events:
            out.append(Frame(EVENT, t, {**ev, "skill": sk["name"]}))
            if ev["type"] in ("missed", "grasp_empty"):
                failed = f"the grasp missed {ev.get('object', 'the object')}: the gripper is empty"
            elif ev["type"] == "dropped":
                failed = f"dropped {ev['object']}" + (" and it broke" if ev.get("broke") else "")
        if failed is None and (step["op"] != "move" or not self.scene.moving(sc)):
            sk["k"] += 1
        st["chunk"].append(rasterize(sc, self.camera, self._cache))
        done = failed is None and sk["k"] >= len(sk["plan"])
        if done or failed:
            if failed:
                self.scene.command(sc, {"op": "release"})  # open the empty hand
            out += self._end(st, t + self.tick_ms, "failed" if failed else "done", failed)
        if len(st["chunk"]) >= self.render_every or st["skill"] is None:
            out += await self._publish(st, t + self.tick_ms, st["chunk"])
            st["chunk"] = []
        if st["skill"] is not None:
            st["next_tick"] = t + self.tick_ms
        else:
            st.pop("next_tick", None)
        return out

    def _end(self, st, t, how: str, why: str | None = None) -> list[Frame]:
        sk = st["skill"]
        st["skill"] = None
        st.pop("next_tick", None)
        seg = sk["seg"]
        seg = seg.cut(t) if t < seg.end else Segment(seg.id, seg.t0, t - seg.t0, seg.data, kind="motion", label=seg.label)
        out = [Frame(MOTION, t, seg)]
        text = {"done": f"{sk['name']} finished", "failed": f"{sk['name']} failed: {why}", "stopped": f"{sk['name']} was stopped",
                "preempted": f"{sk['name']} was cancelled ({why})"}[how]
        if how == "done" and sk["name"] in ("put", "place"):
            held_in = st["scene"]["objects"]
            obj = sk["args"].get("object") or next((k for k, o in held_in.items() if o["in"] == sk["dest"]), None)
            text += f": {obj} is in {sk['dest']}"
        out.append(Frame(RESULT["agent"], t + self.ack_ms, ToolResult(f"{sk['id']}:done", sk["name"], text, error=how == "failed")))
        out.append(Frame(EVENT, t, {"type": f"skill_{how}" if how != "done" else "skill_done", "skill": sk["name"], "target": sk["target"],
                                    "call": sk["id"], **({"why": why} if why else {})}))
        return out

    # ---- pictures

    async def _publish(self, st, t, rasters) -> list[Frame]:
        if not rasters:
            return []
        frames, info = await self.render.render(st["render"], rasters, {**st["scene"], "camera": st["camera"], "t": t, "tick_ms": self.tick_ms})
        at = t + max(0, int(self.render_latency.sample(st["rng"])))
        v = R.view(st, rasters[-1], self.min_px)
        if info:
            st["renders"].append({"t": t, **info})
        out = [Frame(CAMERA, at, VideoFrame(frames[-1], self.render.name, info.get("note", "")))]
        if v != st["last_view"]:
            st["last_view"] = v
            out.append(Frame(VIEW, at, v))
        return out

    # ---- for scorers

    def report(self, st) -> dict:
        sc = st["scene"]
        return {"where": {k: o["in"] for k, o in sc["objects"].items()}, "held": sc["gripper"]["held"],
                "broken": [k for k, o in sc["objects"].items() if o.get("fallen")], "ticks": st["ticks"],
                "render": self.render.describe(), **({"renders": st["renders"]} if st["renders"] else {})}
