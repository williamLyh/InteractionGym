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
| ``robot.state`` | ``{"pos", "open", "holding"}``: proprioception (``actions: chunk``) | the agent |

Two action interfaces (``actions``), as two granularities of the agent's action stream:

- ``skill``: the agent calls skills (``put(object, target)``); the world expands each into a motion of seconds, as a
  TTS expands a sentence into seconds of audio. Interrupting it takes a call (``stop`` / ``pause`` / another skill).
- ``chunk``: the agent streams ``robot.action`` frames, one per step or whenever it changes: ``{"v": [vx, vy, vz]}``
  (the gripper's velocity in m/s, capped at the scene's speed) and/or ``{"grip": "open" | "close"}``. A frame holds
  until the next one, for at most ``action_hold_ms`` (then the arm stops: a stalled policy does not drive on). No skill
  events exist here, so the world reads intent off the motion as an onlooker would — the gripper coming down on an
  object (``pick``) or, holding one, over a place (``put``) — and reports it as ``skill_started`` (``inferred``).

The person at the table has hands too: a task's ``scenario["acts"]`` are what they do, each once, when the world
reaches a moment (``on``: an event the world publishes, matched on the fields given — ``{"type": "skill_started",
"target": "can"}`` — or ``{"t": ms}``) plus ``after_ms``: move an object or a place (``{"object" | "place": id, "to":
[x, y]}``: ``Scene.human``) and/or say something (``say``, spoken by the user's ``behaviour/human_acts``, which also
takes ``goal``: what the person wants from then on). The world publishes ``{"type": "human_act", ...}`` and the picture
as it is then; the agent learns of it only from the picture and what the person says.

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
from .scene import ARM, CARRY_Z as _CARRY_Z, HOME, Scene, TabletopScene

CAMERA, MOTION, EVENT, VIEW = "robot.camera", "robot.motion", "world.event", "user.view"
START = "@start"  # a goal's place for "back where it stood when the session began" (``restore``)
USER = "@user"  # a goal's place for "with the person" (handed over: they have taken it to their side)
ACTION, PROPRIO = "robot.action", "robot.state"
WORKSPACE = ((-0.5, 0.5), (-0.1, 0.8), (0.0, 0.6))  # x, y, z bounds of the gripper (m)

_OBJ = {"type": "object", "properties": {"object": {"type": "string", "description": "an object id"}}, "required": ["object"]}
SKILLS = {
    "pick": ToolSpec("pick", "Pick up an object (the gripper must be empty).", _OBJ),
    "place": ToolSpec("place", "Put the held object into a place (a place id).",
                      {"type": "object", "properties": {"target": {"type": "string"}}, "required": ["target"]}),
    "put": ToolSpec("put", "Pick up an object and put it into a place.",
                    {"type": "object", "properties": {"object": {"type": "string"}, "target": {"type": "string"}}, "required": ["object", "target"]}),
    "point": ToolSpec("point", "Point the gripper at an object, to show the user which one you mean.", _OBJ),
    "put_back": ToolSpec("put_back", "Put the held object back where it was picked up from."),
    "restore": ToolSpec("restore", "Put an object back where it stood when the session began (from a place, the table or a hand): "
                        "to undo moving it.", _OBJ),
    "home": ToolSpec("home", "Move the arm back to its rest pose."),
    "stop": ToolSpec("stop", "Stop the arm at once (cancels the running skill)."),
    "pause": ToolSpec("pause", "Hold the arm still where it is; the running skill waits (resume() continues it)."),
    "resume": ToolSpec("resume", "Continue the paused skill from where it stopped."),
    "look": ToolSpec("look", "List the objects the camera sees now, left to right."),
    "handover": ToolSpec("handover", "Pass the held object from one hand to the other, over the middle of the table (the other "
                         "hand must be empty)."),
}
HANDED = ("pick", "place", "put", "point", "put_back", "home", "restore")  # the skills that take a hand, on a two-armed robot
BIMANUAL = (" The robot has two arms, a left and a right one, seen from its own head: the left hand is on the left of the "
            "picture. Each hand reaches only its own side of the table and the middle, so to take something from one side "
            "to the other, pick it with the hand on its side, handover() it, and place it with the other hand. A skill "
            "takes a hand (\"left\" / \"right\"); left out, the hand that reaches is used. Use the hand the person asks for.")
HANDOVER_AT = (0.0, 0.34)  # where over the table the hands meet (x, y)
SLOTS = {2: ((-0.46, 0.0), (0.46, 0.0)), 3: ((-0.43, -0.25), (0.43, -0.25), (0.0, 0.5)),  # side by side, in place radii
         4: ((-0.42, -0.42), (0.42, -0.42), (-0.42, 0.42), (0.42, 0.42))}
CLEAR = 0.30  # x clearance between the two hands below which the waiting one moves back to its side first
INSTRUCTIONS = ("You control a robot arm at a table and talk with a person who is in the room but not in the picture. "
                "You see the robot's head camera. Skills are tools: a skill call returns at once when the motion starts; "
                "you are told when it finishes or fails (a result with id '<call id>:done'). One skill runs at a time: a new skill "
                "call replaces the running one, and stop() halts the arm. So after a skill starts, wait for its outcome: call "
                "another skill only when the person asks for something else or tells you to stop, or after a failure. If a request could mean several objects, ask "
                "(you may point() at one) before acting.")
CHUNK_INSTRUCTIONS = ("You control a robot arm at a table and talk with a person who is in the room but not in the picture. "
                      "You see the robot's head camera and feel the arm (robot.state: the gripper's position, whether it is "
                      "open and whether it holds something). You move the arm by streaming actions on robot.action: "
                      "{\"v\": [vx, vy, vz]} sets the gripper's velocity (m/s; x to the robot's right, y away from it, z up) "
                      "and {\"grip\": \"open\" | \"close\"} opens or closes it. An action holds until the next one for "
                      "at most {hold} ms. If a request could mean several objects, ask before acting.")
PAUSED = (" If the arm was paused while the person spoke, call resume() only if they want the same thing done as it was "
          "being done. If they asked for anything different — another object, another place, another hand — call that skill "
          "with the new arguments at once (resume() would carry on with the old ones; no stop() first: the new call cancels "
          "the paused one); if they said to stop, call stop().")
HANDS = (" The person sits across the table and may take, move or put down things themselves at any time: the newest picture "
         "shows how things are now. If they ask you to wait, hold still (keep what you hold) until they say to go on.")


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
                 objects: str = "ids", ack_ms: int = 0, min_px: int = 6, actions: str = "skill", action_hold_ms: int = 300, geometry=None):
        assert objects in ("ids", "full", "none"), objects
        assert actions in ("skill", "chunk"), f"actions is skill | chunk, not {actions!r}"
        unknown = set(skills) - set(SKILLS)
        assert not unknown, f"unknown skills {sorted(unknown)}; the skills are {', '.join(SKILLS)}"
        self.scene = scene or TabletopScene()
        self.bimanual = len(getattr(self.scene, "hands", ())) > 1
        assert self.bimanual or "handover" not in skills, "handover needs a robot with two hands (the scene's hands)"
        assert not (self.bimanual and actions == "chunk"), "the chunk interface drives one arm; a two-armed robot takes skills"
        self.render = render or NativeRender()
        self.render_latency = render_latency or Latency()
        self.tick_ms, self.render_every, self.camera = tick_ms, render_every, camera
        self.skills, self.objects, self.ack_ms, self.min_px = tuple(skills), objects, ack_ms, min_px
        self.actions, self.action_hold_ms = actions, action_hold_ms
        self.geometry = geometry  # None: the native ray-caster (boxes); else e.g. ``mjview.MjView`` (a Franka arm, lathed objects)
        self.reads = (CALL["agent"],) + ((ACTION,) if actions == "chunk" else ())
        self._cache: dict = {}  # the static background per camera: deterministic, shared by every episode

    @property
    def carry_z(self) -> float:
        """How high objects are carried: the scene's, if it says (a physical arm may not reach the default)."""
        return getattr(self.scene, "carry_z", _CARRY_Z)

    # ---- the session

    def _reached(self, state, x: float, when: str = "") -> str:
        """Which hands reach x, as said to the agent (two arms only): so the first call takes the right hand."""
        if not self.bimanual:
            return ""
        by = [h for h, hand in state["scene"]["hands"].items() if hand.reaches(x)]
        return f" ({'both hands reach it' if len(by) > 1 else f'only the {by[0]} hand reaches it' if by else 'no hand reaches it'}" \
               + (f", {when}" if when else "") + ")"

    def session(self, task: Task, state=None) -> dict:
        """The skills, the instructions and (``objects``) what the agent is told about the objects: as text in the
        instructions and as data in the context (``{"objects": [{id, cls, color, x?, y?}], "places": [...]}``)."""
        lines, ctx = [], {"language": task.scenario.get("language", "en")}
        if state is not None and self.objects != "none":
            spec, objs = state["scene"]["spec"], []
            for oid, o in spec["objects"].items():
                pos = state["scene"]["objects"][oid]["pos"]
                full = self.objects == "full"
                objs.append({"id": oid, "cls": o.cls, "color": o.color, **({"x": round(pos[0], 3), "y": round(pos[1], 3), "h": o.height} if full else {})})
                lines.append(f"- {oid}: a {o.color} {o.cls}" + (f" at x={pos[0]:+.2f} m, y={pos[1]:.2f} m (x < 0: on the left of the picture)" if full else "")
                             + self._reached(state, pos[0], "at the start"))
            places = [{"id": pid, "cls": p.cls, "color": p.color, **({"x": p.pos[0], "y": p.pos[1]} if self.objects == "full" else {})}
                      for pid, p in spec["places"].items()]
            lines += [f"- {p['id']} (place): a {p['color']} {p['cls']}" + self._reached(state, spec["places"][p["id"]].pos[0])
                      for p in places]
            ctx |= {"objects": objs, "places": places}
        if self.actions == "chunk":
            ctx["action"] = {"stream": ACTION, "v_max": getattr(self.scene, "speed", 0.3), "hold_ms": self.action_hold_ms,
                             "frame": "x right, y away from the robot, z up (m); the table top is z = 0", "workspace": WORKSPACE,
                             "grip": ["open", "close"], "state": PROPRIO}
            text = CHUNK_INSTRUCTIONS.replace("{hold}", str(self.action_hold_ms)) + ("\n\nObjects:\n" + "\n".join(lines) if lines else "")
            return {"mode": "all", "instructions": text, "tools": [], "context": ctx}
        text = (INSTRUCTIONS + (BIMANUAL if self.bimanual else "") + (PAUSED if "resume" in self.skills else "") + (HANDS if task.scenario.get("acts") else "")
                + ("\n\nObjects (ids for the skills):\n" + "\n".join(lines) if lines else ""))
        tools = [self._tool(k) for k in self.skills]
        if self.bimanual:
            ctx["hands"] = {h: {"reach_x": list(x.reach)} for h, x in self.scene.hands.items()}
        return {"mode": "all", "instructions": text, "tools": tools, "context": ctx}

    def _tool(self, name: str) -> ToolSpec:
        spec = SKILLS[name]
        if not self.bimanual or name not in HANDED:
            return spec
        params = dict(spec.parameters or {"type": "object", "properties": {}})
        hand = {"type": "string", "enum": list(self.scene.hands), "description": "which hand (left out: the one that reaches)"}
        params["properties"] = {**params.get("properties", {}), "hand": hand}
        return ToolSpec(spec.name, spec.description, params)

    # ---- the episode

    def init_state(self, task, rng):
        st = {"scene": self.scene.reset(task, rng), "rng": rng, "skill": None, "ticks": 0, "chunk": [], "render": None,
              "camera": {"width": self.camera.width, "height": self.camera.height}, "t": 0, "seed": rng.getrandbits(31),
              "lang": task.scenario.get("language", "en"), "last_view": None, "n_events": 0, "renders": [],
              "act": None, "seg": None, "intent": None, "n_motions": 0}
        st["start"] = {k: list(o["pos"]) for k, o in st["scene"]["objects"].items()}  # (``@start`` goals: back where it stood)
        st["acts"] = [{**a, "id": a.get("id", f"act{i}")} for i, a in enumerate(task.scenario.get("acts", []))]
        st["acts_due"] = sorted(((a["on"]["t"] + a.get("after_ms", 0), a) for a in st["acts"] if "t" in a.get("on", {})), key=lambda x: x[0])
        st["acts"] = [a for a in st["acts"] if "t" not in a.get("on", {})]
        return st

    async def close(self, st):
        if st.get("render") is not None:
            await self.render.close(st["render"])
            st["render"] = None
        if hasattr(self.scene, "end"):  # a simulator in another process (RoboDojo): its episode ends with ours
            self.scene.end()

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
            st["render"] = await self.render.open({**st["scene"], "camera": st["camera"],
                                                   "geometry": "native" if self.geometry is None else self.geometry.name}, st["seed"])
            out += await self._publish(st, t, [self._raster(st["scene"])])
        if self.actions == "chunk":
            out, nxt = await self._step_chunk(st, t, inbox, out)
            return await self._acts(st, t, out, nxt)
        for f in inbox:
            if isinstance(f.data, ToolCall):
                out += await self._call(st, t, f.data)
        if st["skill"] is not None and st.get("next_tick", t) <= t:
            out += await self._tick(st, t)
        nxt = None
        if st["skill"] is not None:
            st.setdefault("next_tick", t + self.tick_ms)
            nxt = st["next_tick"]
        return await self._acts(st, t, out, nxt)

    # ---- the person's hands

    async def _acts(self, st, t, out, nxt) -> tuple[list[Frame], int | None]:
        """Arm the acts whose moment came in ``out``, do those due now, and wake for the next one."""
        k = 0
        while k < len(out) or any(d <= t for d, _ in st["acts_due"]):
            for f in out[k:]:
                if f.stream == EVENT and isinstance(f.data, dict):
                    for a in [a for a in st["acts"] if all(f.data.get(key) == v for key, v in a["on"].items())]:
                        st["acts"].remove(a)
                        st["acts_due"].append((max(t, f.t) + a.get("after_ms", 0), a))
            k = len(out)
            st["acts_due"].sort(key=lambda x: x[0])
            due = [x for x in st["acts_due"] if x[0] <= t]
            st["acts_due"] = [x for x in st["acts_due"] if x[0] > t]
            for _, a in due:
                out += await self._human(st, t, a)
        wake = [d for d, _ in st["acts_due"]] + ([nxt] if nxt is not None else [])
        return out, min(wake) if wake else None

    async def _human(self, st, t, a: dict) -> list[Frame]:
        out = [Frame(EVENT, t, {"type": "human_act", "act": a["id"], **{k: a[k] for k in ("say", "goal", "intent", "label", "quiet") if k in a},
                                **({"object": a["object"]} if a.get("object") else {}), **({"place": a["place"]} if a.get("place") else {})})]
        if a.get("object") or a.get("place"):
            for ev in self.scene.human(st["scene"], a):
                out.append(Frame(EVENT, t, ev))
            if st["skill"] is None:  # (moving, the next chunk shows it)
                out += await self._still(st, t)
        return out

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
        plan, err, how = self._plan(st, name, args)
        if err:
            return out + [Frame(RESULT["agent"], t + self.ack_ms, ToolResult(call.id, name, f"Error: {err}", error=True))]
        if not plan:  # already so (pick of the object in hand, home at home): nothing moves
            return out + [Frame(RESULT["agent"], t + self.ack_ms, ToolResult(call.id, name, f"{name}: nothing to do, already done"))]
        hand = how.get("hand")
        target = (args.get("object") or args.get("target") or how.get("object")
                  or (st["scene"]["grippers"][hand]["held"] if name == "put_back" else None))
        dur = self._estimate(st, plan)
        sk = {"id": call.id, "name": name, "args": dict(args), "target": target, "dest": args.get("target") if name in ("place", "put") else START if name == "restore" else None,
              "plan": plan, "k": 0, "t0": t, "seg": Segment(call.id, t, dur, f"{name}({', '.join(map(str, args.values()))})", kind="motion", label=name)}
        if self.bimanual:
            sk |= {"hand": hand, **({"to": how["to"]} if "to" in how else {})}
        if name == "place":  # what it puts down: the object in that hand now
            grip = st["scene"]["grippers"][hand] if self.bimanual and hand else st["scene"].get("gripper") or {}
            sk["obj"] = grip.get("held")
        st["skill"] = sk
        st.pop("next_tick", None)
        st["next_tick"] = t + self.tick_ms
        desc = ", ".join(f"{k}={v}" for k, v in args.items())
        first = f" (putting {how['first']} back first)" if how.get("first") else ""
        first += f" (the {how['aside']} hand moves back to its side first, out of the way)" if how.get("aside") else ""
        by = (f" with the {hand} hand" if name != "handover" else f" from the {hand} hand to the {how['to']} hand") if self.bimanual and name != "home" else ""
        out.append(Frame(RESULT["agent"], t + self.ack_ms, ToolResult(call.id, name, f"started {name}({desc}){by}{first}; the arm is moving now. You will be told when it finishes or fails "
                                                                           f"(a result '{call.id}:done'); calling another skill before that cuts this one")))
        out.append(Frame(MOTION, t, sk["seg"]))
        out.append(Frame(EVENT, t, {"type": "skill_started", "skill": name, "target": target, **({"dest": sk["dest"]} if sk["dest"] else {}),
                                    "call": call.id, **({"hand": hand} if self.bimanual else {})}))
        return out

    async def _still(self, st, t) -> list[Frame]:
        """Publish the arm as it halted (with the ticks of the chunk in progress)."""
        st["chunk"].append(self._raster(st["scene"]))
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
                Frame(EVENT, t, {"type": "skill_resumed", "skill": sk["name"], "target": sk["target"], "call": sk["id"],
                                 **({"dest": sk["dest"]} if sk.get("dest") else {}), **({"hand": sk["hand"]} if "hand" in sk else {})}),
                Frame(RESULT["agent"], t + self.ack_ms, ToolResult(call.id, "resume", f"started {what} again (resumed); the arm is moving now. "
                                                                         f"You will be told when it finishes or fails (a result '{sk['id']}:done')"))]

    def _drop_paused(self, st, t, how: str, why: str) -> list[Frame]:
        sk = st.pop("paused")
        text = {"stopped": f"{sk['name']} was stopped", "preempted": f"{sk['name']} was cancelled ({why})"}[how]
        return [Frame(RESULT["agent"], t + self.ack_ms, ToolResult(f"{sk['id']}:done", sk["name"], text)),
                Frame(EVENT, t, {"type": f"skill_{how}", "skill": sk["name"], "target": sk["target"], "call": sk["id"], "why": why})]

    def _plan(self, st, name, args) -> tuple[list[dict], str | None, dict]:
        """The skill as steps (``move`` / ``grasp`` / ``release``, each for a hand), or an error; and what it chose:
        ``{"hand", "first"}`` (the hand, and an object that hand puts back first)."""
        sc = st["scene"]
        spec, gs, hands = sc["spec"], sc["grippers"], sc.get("hands") or {ARM: None}
        oid, dest, hand = args.get("object"), args.get("target"), args.get("hand")
        if name in ("pick", "put", "point", "restore") and oid not in spec["objects"]:
            return [], f"no object {oid!r}" + (f" ({dest!r} is a place)" if oid in spec["places"] else ""), {}
        if name in ("place", "put") and dest not in spec["places"]:
            return [], f"no place {dest!r}", {}
        if hand is not None and hand not in gs:
            return [], f"no hand {hand!r}; the hands are {', '.join(gs)}", {}
        if name == "handover":
            return self._handover(st)
        hand, err = self._choose(st, name, oid, dest, hand)
        if err:
            return [], err, {}
        g = gs[hand]
        if name in ("place", "put_back") and g["held"] is None:
            return [], ("the gripper is empty" if not self.bimanual else f"the {hand} hand is empty") + "; pick something up first", {}
        steps, first = [], None
        if name == "home":
            todo = [hand] if args.get("hand") or not self.bimanual else list(gs)  # (left out, with two arms: both)
            rest = getattr(self.scene, "hands", None)
            return [{"op": "move", "to": {h: rest[h].home if rest else getattr(self.scene, "home", HOME) for h in todo}}], None, {"hand": hand}
        if name in ("pick", "put", "restore") and g["held"] is not None and g["held"] != oid:  # holding another one: put it back first
            first = g["held"]
            o = sc["objects"][first].get("origin") or sc["objects"][first]["pos"]
            if self.bimanual and not hands[hand].reaches(o[0]):
                return [], f"the {hand} hand holds {first}, which came from the other side: place it first", {}
            steps += self._lower(sc, hand, first, o)
        if name in ("pick", "put", "restore") and g["held"] != oid:
            o, h = sc["objects"][oid]["pos"], spec["objects"][oid].height
            steps += [{"op": "move", "hand": hand, "to": (o[0], o[1], h + 0.10)}, {"op": "move", "hand": hand, "to": (o[0], o[1], h)},
                      {"op": "grasp", "hand": hand, "object": oid}, {"op": "move", "hand": hand, "to": (o[0], o[1], self.carry_z + h)}]
        if name in ("place", "put"):
            obj = oid or g["held"]
            steps += self._lower(sc, hand, obj, self._slot(sc, dest, obj))
        if name == "restore":
            steps += self._lower(sc, hand, oid, st["start"][oid])
        if name == "put_back":
            obj = g["held"]
            steps += self._lower(sc, hand, obj, sc["objects"][obj].get("origin") or sc["objects"][obj]["pos"])
        if name == "point":
            o, h = sc["objects"][oid]["pos"], spec["objects"][oid].height
            steps.append({"op": "move", "hand": hand, "to": (o[0], o[1], o[2] + h + 0.12)})
        if self.bimanual and name in ("place", "put", "put_back", "restore"):  # done: the hand goes back to rest, the result in view
            steps.append({"op": "move", "hand": hand, "to": self._rest(sc, hand, low=True)})
        aside = self._make_way(sc, hand, steps) if self.bimanual else None
        if aside:
            steps = [{"op": "move", "hand": aside, "to": self._rest(sc, aside)}] + steps
        return steps, None, {"hand": hand, "first": first, **({"aside": aside} if aside else {})}

    @staticmethod
    def _rest(sc, hand, low: bool = False) -> tuple[float, float, float]:
        """Where a hand waits out of the other's way: its home, no lower than it is (it may hold something; ``low``:
        it is empty, home as it is)."""
        home, g = sc["hands"][hand].home, sc["grippers"][hand]["pos"]
        return home if low else (home[0], home[1], max(home[2], g[2]))

    @staticmethod
    def _make_way(sc, hand, steps) -> str | None:
        """The other hand, if it stands in ``hand``'s way: the arms must not cross or touch (their elbows meet while
        the hands are still ~20 cm apart), so a hand left toward the middle (a skill stopped part-way, e.g. on a change
        of hand) moves back to its side first when this one's path comes within ``CLEAR`` of it."""
        hands, gs = sc["hands"], sc["grippers"]
        other = next(h for h in gs if h != hand)
        ox, side = gs[other]["pos"][0], hands[other].side
        if side * ox >= side * hands[other].home[0] - 0.02:  # at its side already
            return None
        xs = [gs[hand]["pos"][0]] + [s["to"][0] for s in steps if s["op"] == "move" and s.get("hand") == hand]
        near = max(xs) if side > 0 else min(xs)  # the working hand's closest approach to the other's side
        return other if side * (ox - near) < CLEAR else None

    def _lower(self, sc, hand, oid, p) -> list[dict]:
        """Carry ``oid`` (in ``hand``) over ``p``, lower it onto the table there, let go and lift the hand."""
        g, h = sc["grippers"][hand], sc["spec"]["objects"][oid].height
        grip = g.get("grip") if g["held"] == oid and g.get("grip") else (0.0, 0.0, -h)  # the object's base, from the gripper
        x, y = p[0] - grip[0], p[1] - grip[1]
        return [{"op": "move", "hand": hand, "to": (x, y, self.carry_z - grip[2])}, {"op": "move", "hand": hand, "to": (x, y, 0.02 - grip[2])},
                {"op": "release", "hand": hand}, {"op": "move", "hand": hand, "to": (x, y, self.carry_z - grip[2])}]

    def _choose(self, st, name, oid, dest, hand) -> tuple[str | None, str | None]:
        """The hand for a skill: the one asked for, if it can; else the one that can (holding the object; reaching it
        and the place; empty; nearest). One arm: always it."""
        sc = st["scene"]
        gs = sc["grippers"]
        if not self.bimanual:
            return next(iter(gs)), None
        hands, spec = sc["hands"], sc["spec"]
        holder = next((h for h, g in gs.items() if g["held"] is not None and g["held"] == oid), None)
        at = sc["objects"][oid]["pos"][0] if oid in spec["objects"] else None
        to = spec["places"][dest].pos[0] if dest in spec["places"] else st["start"][oid][0] if name == "restore" else None

        def why(h) -> str | None:  # why hand h cannot do it (None: it can)
            if name in ("place", "put_back") and gs[h]["held"] is None:
                return f"the {h} hand is empty"
            if name in ("pick", "put", "restore") and holder is not None and holder != h:
                return f"{oid} is in the {holder} hand; handover() passes it to the {h} hand"
            if name in ("pick", "put", "point", "restore") and holder is None and not hands[h].reaches(at):
                return f"the {h} hand cannot reach {oid} (it is on the {'left' if at < 0 else 'right'} side)"
            if name in ("place", "put") and not hands[h].reaches(to):
                return f"the {h} hand cannot reach {dest} (it is on the {'left' if to < 0 else 'right'} side)"
            if name == "restore" and not hands[h].reaches(to):
                return f"the {h} hand cannot reach where {oid} stood (on the {'left' if to < 0 else 'right'} side)"
            return None

        if hand is not None:
            err = why(hand)
            return (hand, None) if err is None else (None, err)
        if name == "home":
            return next(iter(gs)), None
        ok = [h for h in gs if why(h) is None]
        if not ok:
            if name == "put" and holder is None:
                a = next((h for h in gs if hands[h].reaches(at)), None)
                b = next((h for h in gs if hands[h].reaches(to)), None)
                if a and b and a != b:
                    return None, (f"no one hand reaches both: {oid} is on the {a} hand's side and {dest} on the {b} hand's. "
                                  f"pick it with the {a} hand, handover() it, then place it with the {b} hand")
            return None, "; ".join(why(h) for h in gs)
        if name in ("place", "put_back") and len(ok) > 1:
            return None, "both hands hold something: say which hand"
        x = at if at is not None else to if to is not None else 0.0
        ok.sort(key=lambda h: (holder != h, gs[h]["held"] is not None, abs(gs[h]["pos"][0] - x)))
        return ok[0], None

    def _handover(self, st) -> tuple[list[dict], str | None, dict]:
        """The held object from one hand to the other: the giver brings it over the middle at carrying height, the
        receiver comes from its side and closes on it sideways below the giver's fingers, the giver lets go and
        moves back up, out of the way."""
        sc = st["scene"]
        gs, hands, spec = sc["grippers"], sc["hands"], sc["spec"]["objects"]
        full = [h for h, g in gs.items() if g["held"] is not None]
        if not full:
            return [], "no hand holds anything", {}
        if len(full) > 1:
            return [], "both hands hold something", {}
        giver = full[0]
        to = next(h for h in gs if h != giver)
        oid = gs[giver]["held"]
        o, h = spec[oid], spec[oid].height
        grip = gs[giver].get("grip") or (0.0, 0.0, -h)
        x, y = HANDOVER_AT
        meet = (x - grip[0], y - grip[1], self.carry_z - grip[2])  # the giver's point: the object's base at carrying height
        z = self.carry_z + max(0.4 * h, h - 0.065)  # the receiver closes below the giver's fingers: on a tall object (a bottle) not
        # low down, or its wrist ends up in the object when it puts it down, held from the side, near the table
        side = hands[to].side or (1 if hands[giver].side < 0 else -1)
        near = (x + side * (o.size + 0.10), y, z)
        back = (x - side * 0.16, y - 0.04, meet[2] + 0.06)
        return [{"op": "move", "to": {giver: meet, to: near}, "side": {to: True}},
                {"op": "move", "hand": to, "to": (x, y, z), "side": True},
                {"op": "grasp", "hand": to, "object": oid},
                {"op": "release", "hand": giver},
                {"op": "move", "hand": giver, "to": back}], None, {"hand": giver, "to": to, "object": oid}

    @staticmethod
    def _slot(sc, place: str, oid: str) -> tuple[float, float, float]:
        """Where in ``place`` an object goes: the first of a few spots no other object stands on — for a place that
        takes several (``slots``), the free spot of a layout that fits them all side by side, not one in the middle
        that leaves no room for the rest."""
        p = sc["spec"]["places"][place]
        r = p.radius * 0.5
        others = [o["pos"] for k, o in sc["objects"].items() if k != oid and o["in"] == place]
        for dx, dy in SLOTS.get(getattr(p, "slots", 1), ()):
            spot = (p.pos[0] + dx * p.radius, p.pos[1] + dy * p.radius, 0.0)
            if all(math.hypot(spot[0] - q[0], spot[1] - q[1]) > 0.05 for q in others):
                return spot
        for dx, dy in ((0, 0), (-r, r), (r, r), (-r, -r), (r, -r), (0, r), (0, -r)):
            spot = (p.pos[0] + dx, p.pos[1] + dy, 0.0)
            if all(math.hypot(spot[0] - q[0], spot[1] - q[1]) > 0.06 for q in others):
                return spot
        return p.pos

    def _estimate(self, st, plan) -> int:
        """The motion's planned length (the segment's ``dur``; the actual end replaces it)."""
        gs = st["scene"]["grippers"]
        pos, ms = {h: tuple(g["pos"]) for h, g in gs.items()}, 0
        speed, first = getattr(self.scene, "speed", 0.3), next(iter(gs))
        for s in plan:
            if s["op"] == "move":
                to = s["to"] if isinstance(s["to"], dict) else {s.get("hand") or first: s["to"]}
                d = max(math.dist(pos[h], p) for h, p in to.items())
                ms += max(1, math.ceil(d / (speed * self.tick_ms / 1000))) * self.tick_ms
                pos |= {h: tuple(p) for h, p in to.items()}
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
            elif ev["type"] == "blocked":  # (a physics backend's planner found no way to the pose)
                failed = f"the {ev.get('hand', 'arm')} hand cannot reach that pose"
        if failed is None and not self.scene.moving(sc):  # (a physical gripper takes ticks to close or open, as an arm to move)
            sk["k"] += 1
        st["chunk"].append(self._raster(sc))
        done = failed is None and sk["k"] >= len(sk["plan"])
        if done or failed:
            if failed:
                self.scene.command(sc, {"op": "release", **({"hand": step["hand"]} if step.get("hand") else {})})  # open the empty hand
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
            obj = sk["args"].get("object") or sk.get("obj") or next((k for k, o in held_in.items() if o["in"] == sk["dest"]), None)
            where = held_in.get(obj, {}).get("in")
            text += (f": {obj} is in {sk['dest']}" if where == sk["dest"] else  # (the motion ran, but the place was not where it
                     f", but {obj} did not land in {sk['dest']}: it is " + (f"in {where}" if where else "on the table"))  # was planned)
        elif how == "done" and sk["name"] == "restore":
            text += f": {sk['target']} is back where it stood"
        elif how == "done" and sk["name"] == "handover":
            text += f": {sk['target']} is in the {sk['to']} hand"
        out.append(Frame(RESULT["agent"], t + self.ack_ms, ToolResult(f"{sk['id']}:done", sk["name"], text, error=how == "failed")))
        out.append(Frame(EVENT, t, {"type": f"skill_{how}" if how != "done" else "skill_done", "skill": sk["name"], "target": sk["target"],
                                    "call": sk["id"], **({"why": why} if why else {}), **({"hand": sk["hand"]} if "hand" in sk else {})}))
        return out

    def _raster(self, scene):
        return rasterize(scene, self.camera, self._cache) if self.geometry is None else self.geometry.raster(scene, self.camera)

    # ---- the chunk interface

    async def _step_chunk(self, st, t, inbox, out) -> tuple[list[Frame], int | None]:
        for f in inbox:
            if f.stream == ACTION and isinstance(f.data, dict):
                prev = (st["act"] or {}).get("v", [0.0, 0.0, 0.0])
                v = f.data["v"] if "v" in f.data else prev  # a grip alone keeps the velocity
                st["act"] = {"v": list(v), "grip": f.data.get("grip"), "t": f.t}
                st.setdefault("next_tick", t)
            elif isinstance(f.data, ToolCall):
                out.append(Frame(RESULT["agent"], t + self.ack_ms, ToolResult(f.data.id, f.data.name, f"Error: this robot takes actions on {ACTION}, not skill calls", error=True)))
        if st.get("next_tick") is not None and st["next_tick"] <= t:
            out += await self._tick_chunk(st, t)
        return out, st.get("next_tick")

    def _velocity(self, st, t) -> list[float]:
        a = st["act"]
        if a is None or t - a["t"] > self.action_hold_ms:
            return [0.0, 0.0, 0.0]
        v = [float(x) for x in a["v"]][:3] + [0.0] * (3 - len(a["v"][:3]))
        speed, vmax = math.hypot(*v), getattr(self.scene, "speed", 0.3)
        return [x * vmax / speed for x in v] if speed > vmax else v

    async def _tick_chunk(self, st, t) -> list[Frame]:
        sc, out = st["scene"], []
        g, a = sc["gripper"], st["act"] or {}
        if a.get("grip") == "close" and g["open"]:
            self.scene.command(sc, {"op": "grasp"})
        elif a.get("grip") == "open" and not g["open"]:
            self.scene.command(sc, {"op": "release"})
        a.pop("grip", None)  # a grip is an event, not a hold
        v = self._velocity(st, t)
        to = [min(max(p + x * self.tick_ms / 1000, lo), hi) for p, x, (lo, hi) in zip(g["pos"], v, WORKSPACE)]
        moving = math.dist(to, g["pos"]) > 1e-9
        self.scene.command(sc, {"op": "move", "to": to} if moving else None)
        events = self.scene.tick(sc, self.tick_ms)
        st["ticks"] += 1
        te = t + self.tick_ms
        if moving and st["seg"] is None:
            st["n_motions"] += 1
            st["seg"] = Segment(f"m{st['n_motions']}", t, self.action_hold_ms, "move", kind="motion", label="move")
            out.append(Frame(MOTION, t, st["seg"]))
            held = g["held"]
            out += self._intent(st, t, {"skill": "put", "target": held, "dest": None} if held else {"skill": "move", "target": None})
        for ev in events:
            it = st["intent"] or {}
            out.append(Frame(EVENT, t, {**ev, "skill": it.get("skill", "move")}))
            if ev["type"] == "grasped":
                if it:
                    out.append(Frame(EVENT, t, {"type": "skill_done", **it}))
                out += self._intent(st, t, {"skill": "put", "target": ev["object"], "dest": None})  # carrying it somewhere
            elif ev["type"] == "released" and it.get("skill") == "put":
                out.append(Frame(EVENT, t, {"type": "skill_done", **it, "dest": ev.get("place") or it.get("dest")}))
                st["intent"] = None
            elif ev["type"] in ("missed", "grasp_empty", "dropped") and it:
                out.append(Frame(EVENT, t, {"type": "skill_failed", **it, "why": ev["type"]}))
                st["intent"] = None
        out += self._infer(st, t, v)
        if not moving and st["seg"] is not None:  # the arm came to rest: the motion ends here
            seg = st["seg"]
            st["seg"] = None
            out.append(Frame(MOTION, te, Segment(seg.id, seg.t0, te - seg.t0, seg.data, kind="motion", label=seg.label)))
            out.append(Frame(EVENT, te, {"type": "motion_stopped", "call": seg.id}))
            if st["intent"]:
                out.append(Frame(EVENT, te, {"type": "skill_stopped", **st["intent"]}))
                st["intent"] = None
        st["chunk"].append(self._raster(sc))
        idle = not moving and not events
        if len(st["chunk"]) >= self.render_every or idle:
            out += await self._publish(st, te, st["chunk"])
            st["chunk"] = []
        if idle:
            st.pop("next_tick", None)
        else:
            st["next_tick"] = te
        return out

    def _intent(self, st, t, what: dict, call: str | None = None) -> list[Frame]:
        if call is None:
            st["n_events"] += 1
            call = f"i{st['n_events']}"
        st["intent"] = {**what, "call": call, "inferred": True}
        return [Frame(EVENT, t, {"type": "skill_started", **st["intent"]})]

    def _infer(self, st, t, v) -> list[Frame]:
        """What an onlooker reads off the motion (``skill_started``, ``inferred``): any motion is ``move``; coming down
        on an object, ``pick`` it; holding one, ``put`` it — and where, once it comes down over a place."""
        sc = st["scene"]
        g, spec, it = sc["gripper"], sc["spec"], st["intent"] or {}
        if v[2] >= 0 or -v[2] < math.hypot(v[0], v[1]):  # coming down, not passing by
            return []
        x, y, z = g["pos"]
        if g["held"] is None and g["open"] and it.get("skill") in (None, "move"):
            for k, o in sc["objects"].items():
                top = o["pos"][2] + spec["objects"][k].height
                if spec["objects"][k].movable and math.hypot(x - o["pos"][0], y - o["pos"][1]) < 0.06 and z < top + 0.12:
                    return self._intent(st, t, {"skill": "pick", "target": k})
        elif g["held"] is not None and it.get("skill") == "put" and it.get("dest") is None:
            for k, p in spec["places"].items():
                if math.hypot(x - p.pos[0], y - p.pos[1]) < p.radius:
                    return self._intent(st, t, {"skill": "put", "target": g["held"], "dest": k}, call=it["call"])
        return []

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
        if self.actions == "chunk":
            g = st["scene"]["gripper"]
            out.append(Frame(PROPRIO, t, {"pos": [round(p, 4) for p in g["pos"]], "open": g["open"], "holding": g["held"] is not None}))
        if v != st["last_view"]:
            st["last_view"] = v
            out.append(Frame(VIEW, at, v))
        return out

    # ---- for scorers

    def report(self, st) -> dict:
        sc = st["scene"]
        held = {h: g["held"] for h, g in sc["grippers"].items()}
        return {"where": {k: o["in"] for k, o in sc["objects"].items()}, "held": held if self.bimanual else held[ARM],
                "broken": [k for k, o in sc["objects"].items() if o.get("fallen")], "ticks": st["ticks"],
                "render": self.render.describe(), **({"renders": st["renders"]} if st["renders"] else {}),
                **({"arm_clash": sc.get("arm_clash", 0)} if self.bimanual else {}),  # frames the two arms touched (MuJoCo)
                **({"arm_touch": sc["arm_touch"]} if sc.get("arm_touch") else {})}  # frames an arm link touched an object it did not hold
