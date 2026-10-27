"""Agents for the robot world.

- ``RobotAgent``: the vision LLM with tools (``agents.watcher.ScreenToolAgent``) on the robot's head camera. A
  skill's outcome (a result with id ``<call id>:done``) reaches it as a note in the conversation and starts a round.
- ``CascadedRobotAgent``: the cascaded voice stack (``agents.cascaded``: VAD endpointing, ASR, a tool-calling LLM,
  TTS) with eyes: the newest head-camera frame goes with every LLM call, and a skill's outcome starts a round of its
  own when nothing else is going on (so it can say "done", or that the grasp failed).
- ``RuleRobotAgent``: no model. It parses the user's words against the session's object list (``objects: full``:
  categories, colours, positions), acts, asks when a request fits several objects, stops when told, retries a failed
  grasp. A baseline and the policy the tests and smoke runs use; ``wrong_first`` makes its first pick go to the
  wrong one of two look-alikes, so a run exercises the user's correction.
"""

from __future__ import annotations

import re

from ..agents.cascaded import CascadedAgent
from ..agents.watcher import ScreenToolAgent, _image
from ..core import AgentSpec, Chunk, Frame, Segment
from ..tools import CALL, ToolCall, ToolResult
from ..video import VideoFrame
from .node import CAMERA
from .refer import CLS_ZH, COLOR_ZH


class RobotAgent(ScreenToolAgent):
    def __init__(self, spec: AgentSpec, llm, **kw):
        super().__init__(spec, llm, screen=kw.pop("screen", CAMERA), **kw)

    def describe(self) -> dict:
        return {**super().describe(), "name": "vision LLM + robot skills", "sees": f"{self.screen} (newest frame with each call)"}

    async def act(self, t, obs):
        rest = []
        for f in obs:
            if isinstance(f.data, ToolResult) and f.data.id.endswith(":done"):
                self.inbox.append(f"[robot] {f.data.content}")
            else:
                rest.append(f)
        return await super().act(t, rest)


NOW = "(The image is the robot's head camera now.)"


class CascadedRobotAgent(CascadedAgent):
    """``CascadedAgent`` on the robot: ``screen`` (the head camera) is seen with every LLM call — the newest frame,
    attached to the last user message (earlier pictures are not kept) — and a ``<call id>:done`` result reaches the
    model as a ``[robot]`` note. The note waits while tool acknowledgements are outstanding (it may not split a call
    from its result) and starts a round when the agent is neither listening to a user turn nor in a reply — at most
    ``max_auto`` such rounds per user turn (a model that answers each report with another skill would loop)."""

    def __init__(self, spec: AgentSpec, asr, llm, tts, *, screen: str = CAMERA, max_auto: int = 2, **kw):
        super().__init__(spec, asr, llm, tts, **kw)
        self.screen, self.max_auto = screen, max_auto
        self.auto = 0  # rounds the robot's reports started since the user last spoke
        self.started: set[str] = set()  # calls acknowledged as a motion that started
        self.frame: VideoFrame | None = None
        self.notes: list[tuple[int, str]] = []
        self.suffix = ""  # appended to the session's instructions (how to speak, in which language)

    def _system(self) -> str:
        return super()._system() + self.suffix

    def describe(self) -> dict:
        return {**super().describe(), "name": "cascaded ASR-VLM-TTS + robot skills", "sees": f"{self.screen} (newest frame with each call)"}

    async def act(self, t: int, obs: list[Frame]) -> list[Frame]:
        rest = []
        for f in obs:
            if f.stream == self.screen and isinstance(f.data, VideoFrame):
                self.frame = f.data
            elif isinstance(f.data, ToolResult) and f.data.id.endswith(":done"):
                self.notes.append((f.t, f"[robot] {f.data.content}"))
            else:
                rest.append(f)
        out = await super().act(t, rest)
        if self.notes and not self.awaiting:
            at = max(n[0] for n in self.notes)
            self.history += [{"role": "user", "content": text} for _, text in self.notes]
            self._event(at, "robot", notes=[text for _, text in self.notes])
            self.notes = []
            if self.chain is None and self._turn_start is None and self.auto < self.max_auto:
                self.auto += 1
                self.chain = {"round": 0, "cancelled": False}
                await self._round(max(at, t))
                out += self._release(t)
        return out

    async def _on_result(self, f: Frame) -> None:
        res: ToolResult = f.data
        if res.id in self.awaiting and not res.error and res.content.startswith("started "):
            self.started.add(res.id)
        await super()._on_result(f)

    async def _round(self, t0: int) -> None:
        """A round on the results of the calls just made — unless they only say the motions started: then the reply is
        over, and the outcome comes later as a ``[robot]`` note (errors and answers, e.g. ``look``, go back at once)."""
        results = []
        for m in reversed(self.history):
            if m["role"] != "tool":
                break
            results.append(m["tool_call_id"])
        if results and all(r in self.started for r in results):
            self.chain = None
            return
        await super()._round(t0)

    async def _on_endpoint(self, t_end: int, start: int, last_voiced: int) -> None:
        self.auto = 0
        await super()._on_endpoint(t_end, start, last_voiced)

    async def _complete(self, messages: list[dict]) -> dict:
        if self.frame is not None:
            messages = list(messages)
            last = messages[-1]
            if last["role"] == "user" and isinstance(last["content"], str):
                messages[-1] = {"role": "user", "content": [_image(self.frame.png), {"type": "text", "text": last["content"] + "\n\n" + NOW}]}
            else:
                messages.append({"role": "user", "content": [_image(self.frame.png), {"type": "text", "text": NOW}]})
        return await super()._complete(messages)


_WORDS = {
    "left": ("left", "左"), "right": ("right", "右"), "middle": ("middle", "中间"),
    "no": (r"\bno\b", "not that", "不对", "不是"), "stop": (r"\bstop\b", "停", "别碰"), "thanks": ("thank", "谢谢"),
    "hold": (r"\bwait\b", r"\bno\b", r"\bstop\b", "等一下", "不对", "停"),  # heard mid-sentence: halt the arm, then listen
    "yes": (r"\byes\b", "对，就是", "就是那个"), "never": ("never mind", "算了"),
}


def _has(text: str, key: str) -> bool:
    return any(re.search(w, text, re.I) for w in _WORDS[key])


class RuleRobotAgent:
    """Event-driven: replies ``think_ms`` after a user turn ends, speaks whole segments at ``wps`` words per second."""

    def __init__(self, spec: AgentSpec, think_ms: int = 400, wps: float = 3.0, wrong_first: bool = False, retries: int = 2):
        self.spec, self.think_ms, self.wps, self.wrong_first, self.retries = spec, think_ms, wps, wrong_first, retries
        self.objects: list[dict] = []
        self.places: list[dict] = []
        self.lang = "en"
        self.heard: dict[str, str] = {}
        self.todo: list[str] = []
        self.n = 0
        self.running: ToolCall | None = None
        self.goal: tuple[str, str] | None = None  # (object, place) it is working on
        self.asked: list[str] | None = None  # candidates it asked about
        self.tried_wrong = False
        self.fails = 0
        self.speaking: Segment | None = None
        self.held: set[str] = set()  # user turns it already halted the arm for
        self.trace: list[dict] = []

    def describe(self) -> dict:
        return {"name": "RuleRobotAgent", "kind": "text", "wrong_first": self.wrong_first}

    # ---- helpers

    def _say(self, t: int, text: str) -> Frame:
        self.n += 1
        n_words = len(text) / 3 if re.search(r"[一-鿿]", text) else len(text.split())
        seg = Segment(f"a{self.n}", t, max(400, int(n_words / self.wps * 1000)), text)
        self.speaking = seg
        return Frame(self.spec.out, t, seg)

    def _call(self, t: int, name: str, **args) -> Frame:
        self.n += 1
        call = ToolCall(f"c{self.n}", name, args)
        if name != "stop":
            self.running = call
        self.trace.append({"t": t, "call": name, "args": args})
        return Frame(CALL["agent"], t, call)

    def _match(self, text: str) -> tuple[list[dict], dict | None]:
        """Objects the words fit (category, then colour, then side), and the place named."""
        low = text.lower()

        def named(x, table):
            return x["cls"] in low or table.get(x["cls"], "\0") in text

        objs = [o for o in self.objects if named(o, CLS_ZH)]
        colours = [o for o in objs if o["color"] in low or COLOR_ZH.get(o["color"], "\0") in text]
        objs = colours or objs
        if len(objs) > 1:
            xs = sorted(objs, key=lambda o: o["x"])
            if _has(text, "left"):
                objs = [xs[0]]
            elif _has(text, "right"):
                objs = [xs[-1]]
            elif _has(text, "middle") and len(xs) == 3:
                objs = [xs[1]]
        place = next((p for p in self.places if named(p, CLS_ZH)), None)
        return objs, place

    # ---- the policy

    def act(self, t: int, obs: list[Frame]) -> list[Frame]:
        out = []
        for f in obs:
            d = f.data
            if f.stream == "session":
                ctx = d.context or {}
                self.objects, self.places = ctx.get("objects", []), ctx.get("places", [])
                self.lang = ctx.get("language", "en")
            elif isinstance(d, Chunk) and f.stream in self.spec.obs:
                if self.speaking is not None and t < self.speaking.end:  # talked over: yield
                    out.append(Frame(self.spec.out, t, self.speaking.cut(t)))
                    self.speaking = None
                self.heard[d.id] = self.heard.get(d.id, "") + d.text
                if self.running is not None and not d.last and _has(self.heard[d.id], "hold") and d.id not in self.held:
                    self.held.add(d.id)  # a duplex reflex: halt on "wait" / "no" before the sentence is over
                    out.append(self._call(t + self.think_ms // 2, "stop"))
                    self.running = None
                if d.last:
                    text = self.heard.pop(d.id).strip()
                    if text:
                        self.todo.append(text)
            elif isinstance(d, ToolResult) and d.error and not d.id.endswith(":done") and "holding" in d.content and self.goal:
                self.running = None  # still holding something else (stopped mid-way): put it back, then go on
                out.append(self._call(t + self.think_ms, "put_back"))
            elif isinstance(d, ToolResult) and d.id.endswith(":done"):
                if self.running is not None and d.id == f"{self.running.id}:done":
                    self.running = None
                    if d.content.startswith("put_back finished") and self.goal:
                        out.append(self._call(t + self.think_ms, "put", object=self.goal[0], target=self.goal[1]))
                    elif d.error and self.goal and self.fails < self.retries:
                        self.fails += 1
                        out.append(self._say(t + self.think_ms, "抱歉，没成功，我再试一次。" if self.lang == "zh" else "Sorry, that failed. Trying again."))
                        out.append(self._call(t + self.think_ms, "put", object=self.goal[0], target=self.goal[1]))
                    elif not d.error and self.goal:
                        if not self.heard:  # not over the user
                            out.append(self._say(t + self.think_ms, "放好了。" if self.lang == "zh" else "Done."))
                        self.goal = None
        if self.heard or not self.todo:
            return out
        text, self.todo = " ".join(self.todo), []
        return out + self._respond(t + self.think_ms, text)

    def _respond(self, t: int, text: str) -> list[Frame]:
        zh = self.lang == "zh"
        if _has(text, "stop"):
            self.goal = None
            return [self._call(t, "stop"), self._say(t, "好的，停下了。" if zh else "Stopped.")]
        if _has(text, "thanks") or _has(text, "never"):
            return []
        objs, place = self._match(text)
        if _has(text, "hold") and len(objs) > 1 and self.goal:  # "no, the other one": not the one it was working on
            objs = [o for o in objs if o["id"] != self.goal[0]] or objs
        if _has(text, "yes") and self.asked:
            objs = [o for o in self.objects if o["id"] == self.asked[0]]
        place = place or (next((p for p in self.places if p["id"] == self.goal[1]), None) if self.goal else None)
        if self.wrong_first and not self.tried_wrong and place is not None and objs:  # a slip: the look-alike next to it
            alike = [o for o in self.objects if o["cls"] == objs[0]["cls"] and o["id"] != objs[0]["id"]]
            if alike:
                self.tried_wrong = True
                objs = [alike[0]]
        if len(objs) > 1:
            self.asked = [o["id"] for o in objs]
            what = COLOR_ZH.get(objs[0]["color"], "") + "的" + CLS_ZH.get(objs[0]["cls"], objs[0]["cls"]) if zh else f"{objs[0]['color']} {objs[0]['cls']}"
            return [self._say(t, f"有{len(objs)}个{what}，您要哪一个？左边的还是右边的？" if zh else
                              f"There are {len(objs)} of those {what}s. Which one, the left or the right?")]
        if not objs or place is None:
            return [self._say(t, "抱歉，没听清，您要我拿哪个、放到哪里？" if zh else "Sorry, which object, and where should it go?")]
        out = []
        if self.running is not None and _has(text, "no"):
            out.append(self._call(t, "stop"))
        self.goal, self.asked, self.fails = (objs[0]["id"], place["id"]), None, 0
        out.append(self._say(t, "好的。" if zh else "Okay."))
        out.append(self._call(t, "put", object=objs[0]["id"], target=place["id"]))
        return out
