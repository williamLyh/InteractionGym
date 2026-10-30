"""Agents for the robot world.

- ``RobotAgent``: the vision LLM with tools (``agents.watcher.ScreenToolAgent``) on the robot's head camera. A
  skill's outcome (a result with id ``<call id>:done``) reaches it as a note in the conversation and starts a round.
- ``CascadedRobotAgent``: the cascaded voice stack (``agents.cascaded``: VAD endpointing, ASR, a tool-calling LLM,
  TTS) with eyes: the newest head-camera frame goes with every LLM call, and a skill's outcome starts a round of its
  own when nothing else is going on (so it can say "done", or that the grasp failed). With ``hold_on_speech`` the
  motion is an output stream like its speech: the same barge-in decision that cuts its speech pauses a running motion
  (before the words are understood), and the model then resumes it, changes it or stops it.
- ``ServoRobotAgent``: ``RuleRobotAgent`` on the chunk interface (``actions: chunk``): it expands its own skills into
  a velocity / grip action every step, servoing on the arm's proprioception (``robot.state``) — the expansion the
  world does for skill calls, moved into the agent. A baseline for agents that stream actions.
- ``RuleRobotAgent``: no model. It parses the user's words against the session's object list (``objects: full``:
  categories, colours, positions), acts, asks when a request fits several objects, stops when told, retries a failed
  grasp. A baseline and the policy the tests and smoke runs use; ``wrong_first`` makes its first pick go to the
  wrong one of two look-alikes, so a run exercises the user's correction.
"""

from __future__ import annotations

import json
import math
import re

import time

from ..agents.cascaded import CascadedAgent
from ..agents.watcher import ScreenToolAgent, _image
from ..core import AgentSpec, Chunk, Frame, Segment
from ..tools import CALL, ToolCall, ToolResult
from ..video import VideoFrame
from .node import ACTION, CAMERA, PROPRIO
from .scene import CARRY_Z, HOME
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
    ``max_auto`` such rounds per user turn (a model that answers each report with another skill would loop).

    Skills it replaced or stopped itself (``... was cancelled (cut by x())``; ``... was stopped`` after its own
    ``stop()``) are noted in the history without starting a round
    (the model knows; answering each would chain calls that cut each other), and a call of the skill already running,
    with the same arguments, is dropped. ``silent_retries``: after a failure, that many retries go without a word (a
    person retrying a grasp does not narrate it); the next failure is spoken about. ``quiet_steps``: once it has spoken
    since the person last did, a reply to a step's outcome or a tool result that goes on with another skill goes
    without a word (a request done in several skills is announced once and reported once; a question is still asked)
    — models told so in the instructions still narrate each step. ``min_cps``: a Chinese take
    slower than that many characters a second (the TTS sometimes drawls: 17 characters in 8 s) is synthesized again,
    up to ``slow_retries`` times, and the quickest take kept; 0: off.

    ``hold_on_speech``: a barge-in (the endpointer's ``barge_in_ms`` of voiced audio: the decision that cuts the
    agent's speech) while a motion runs sends a ``pause()`` call ``hold_ms`` later; the model is told with a ``[robot]``
    note and decides after the turn (``resume()``, another skill, ``stop()``). A turn too short to be transcribed (a
    cough) resumes the motion. A better barge-in decision (e.g. semantic, on partial transcripts) serves both streams."""

    def __init__(self, spec: AgentSpec, asr, llm, tts, *, screen: str = CAMERA, max_auto: int = 2, hold_on_speech: bool = False,
                 hold_ms: int = 100, silent_retries: int = 0, min_cps: float = 0.0, slow_retries: int = 2, quiet_steps: bool = False, **kw):
        super().__init__(spec, asr, llm, tts, **kw)
        self.min_cps, self.slow_retries = min_cps, slow_retries
        self._stopping = False  # it called stop() on a running skill: that skill's outcome is quiet
        self.silent_retries = silent_retries  # retries after a failure made without a word (then it says what happened)
        self.quiet_steps = quiet_steps
        self._spoke = False  # it has said something since the person last spoke
        self._t_round = 0  # when the model round in progress started (for its events)
        self.fails = 0  # failures in a row since the person last spoke or a skill finished
        self._after_failure = False
        self.running: tuple | None = None  # (name, arguments) of the motion running
        self._quiet: list[str] = []  # outcomes of skills it cut itself: into the history, but they start no round
        self.screen, self.max_auto, self.hold_on_speech, self.hold_ms = screen, max_auto, hold_on_speech, hold_ms
        self.moving = False  # a motion is running (acknowledged as started, its outcome not yet in)
        self.paused = False
        self._holds: list[Frame] = []  # reflex calls (pause / resume) to send; their results never enter the history
        self._n_holds = 0
        self.auto = 0  # rounds the robot's reports started since the user last spoke
        self.started: set[str] = set()  # calls acknowledged as a motion that started
        self.frame: VideoFrame | None = None
        self.notes: list[tuple[int, str]] = []
        self.suffix = ""  # appended to the session's instructions (how to speak, in which language)

    def _system(self) -> str:
        return super()._system() + self.suffix

    @property
    def busy(self) -> bool:
        return super().busy or bool(self._holds)

    def describe(self) -> dict:
        return {**super().describe(), "name": "cascaded ASR-VLM-TTS + robot skills", "sees": f"{self.screen} (newest frame with each call)"}

    async def act(self, t: int, obs: list[Frame]) -> list[Frame]:
        rest = []
        for f in obs:
            if f.stream == self.screen and isinstance(f.data, VideoFrame):
                self.frame = f.data
            elif isinstance(f.data, ToolResult) and f.data.id.endswith(":done"):
                self.moving = self.paused = False
                self.running = None
                if "was cancelled (cut by" in f.data.content or (self._stopping and f.data.content.endswith(" was stopped")):
                    self._stopping = False
                    self._quiet.append(f"[robot] {f.data.content}")
                    continue
                self.fails = self.fails + 1 if f.data.error else 0
                self._after_failure = bool(f.data.error)
                self.notes.append((f.t, f"[robot] {f.data.content}"))
            elif isinstance(f.data, ToolResult) and f.data.id.startswith("hold_"):
                self._on_hold(f)
            else:
                rest.append(f)
        out = await super().act(t, rest)
        if self._quiet and not self.awaiting:
            self.history += [{"role": "user", "content": text} for text in self._quiet]
            self._quiet = []
        horizon, keep = t + self.spec.chunk_ms, []
        for f in self._holds:
            if f.t >= horizon:
                keep.append(f)
            else:
                out.append(f if f.t >= t else Frame(f.stream, t, f.data))
        self._holds = keep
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
        if res.id in self.awaiting and not res.id.startswith("hold_"):  # (for review: why a call was refused)
            self._event(f.t, "tool_result", call=res.id, name=res.name, error=bool(res.error), content=res.content[:240])
        if res.id in self.awaiting and not res.error and res.content.startswith("started "):
            self.started.add(res.id)
            self.moving, self.paused = True, False
            if res.name != "resume":  # (resumed: still the call it carries on)
                self.running = self._call_of(res.id)
        elif res.id in self.awaiting and not res.error and res.content.startswith(("paused ", "stopped")):
            self.moving, self.paused = False, res.content.startswith("paused ")
        await super()._on_result(f)

    def _release(self, t: int) -> list[Frame]:
        """As ``CascadedAgent``, but speech does not start while the person has begun a turn (the VAD has an onset that
        is not yet a barge-in): it waits, and a barge-in drops it — no "Do-" cut off by the person's "thanks"."""
        if self._turn_start is None:
            return super()._release(t)
        held = [p for p in self.pending if p.kind == "say"]
        self.pending = [p for p in self.pending if p.kind != "say"]
        try:
            return super()._release(t)
        finally:
            self.pending += held

    async def _synth(self, text: str):
        audio, wall = await super()._synth(text)
        n = len(_CJK.findall(text))
        if not self.min_cps or n < 4 or n / (audio.dur_ms / 1000) >= self.min_cps:
            return audio, wall
        k = self._tts_key(text)
        for i in range(self.slow_retries):
            t0 = time.monotonic()
            again = await self.tts.synth(text, self.voice, self.speak, language=self.language)
            if again.sr != self.out_sr:
                again = again.resample(self.out_sr)
            wall += round((time.monotonic() - t0) * 1000)
            self._event(0, "slow_take", text=text, audio_ms=audio.dur_ms, again_ms=again.dur_ms)
            audio = min(audio, again, key=lambda a: a.dur_ms)
            if n / (audio.dur_ms / 1000) >= self.min_cps:
                break
        self.cache[k] = (audio, wall)
        return audio, wall

    def _call_of(self, call_id: str) -> tuple | None:
        for m in reversed(self.history):
            for c in m.get("tool_calls") or []:
                if c["id"] == call_id:
                    return c["function"]["name"], json.loads(c["function"]["arguments"] or "{}")
        return None

    # ---- the reflex

    def _hold(self, t: int, name: str) -> None:
        self._n_holds += 1
        self._holds.append(Frame(CALL["agent"], t, ToolCall(f"hold_{self._n_holds}", name, {})))
        self._event(t, "reflex", name=name)

    def _hear(self, audio):
        events = super()._hear(audio)
        if self.hold_on_speech and self.moving and not self.paused:
            barge = next((e[1] for e in events if e[0] == "barge"), None)
            if barge is not None:
                self._hold(barge + self.hold_ms, "pause")
                self.paused = True
        return events

    def _on_hold(self, f: Frame) -> None:
        res: ToolResult = f.data
        if res.error or res.content == "nothing is moving":
            self.paused = False if res.name == "pause" else self.paused
            return
        if res.name == "pause":
            self.moving, self.paused = False, True
            self.notes.append((f.t, f"[robot] {res.content} (you paused it because the person started to speak: resume() only if they "
                                    "still want exactly this; for a change — object, place or hand — call that skill instead)"))
        else:
            self.moving, self.paused = True, False

    async def _round(self, t0: int) -> None:
        self._t_round = t0
        await self._round_robot(t0)

    async def _round_robot(self, t0: int) -> None:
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
        self.fails, self._after_failure = 0, False
        self._spoke = False
        n = len(self.history)
        await super()._on_endpoint(t_end, start, last_voiced)
        if self.paused and len(self.history) == n:  # nothing understood (too short): carry on
            self._hold(t_end, "resume")

    async def _complete(self, messages: list[dict]) -> dict:
        res = await self._complete_seen(messages)
        calls = res.get("tool_calls") or []
        if len(calls) > 1:  # one skill at a time: a second call would cut the first; the rest waits for its outcome
            self._event(0, "dropped_calls", kept=calls[0].get("name"), dropped=[c.get("name") for c in calls[1:]])
            res = {**res, "tool_calls": calls[:1]}
            calls = calls[:1]
        if calls and self.running is not None and not self.paused and (calls[0].get("name"), calls[0].get("arguments") or {}) == self.running:
            self._event(0, "dropped_calls", kept=None, dropped=[calls[0].get("name")], why="already running")
            res, calls = {**res, "tool_calls": [], "content": ""}, []  # nor said again
        if calls and calls[0].get("name") == "stop" and self.running is not None:  # (its outcome comes with the result)
            self._stopping = True
        if self._after_failure and calls and self.fails <= self.silent_retries:  # retry without a word
            self._event(0, "silent_retry", fails=self.fails, said=res.get("content"))
            res = {**res, "content": ""}
        self._after_failure = False
        last = self.history[-1] if self.history else {}
        step = last.get("role") == "tool" or (last.get("role") == "user" and str(last.get("content", "")).startswith("[robot]"))
        if (self.quiet_steps and calls and self._spoke and step and res.get("content") and not ASK.search(res["content"])
                and calls[0].get("name") not in ("stop", "pause")):
            self._event(self._t_round, "quiet_step", said=res["content"], call=calls[0].get("name"))
            res = {**res, "content": ""}
        self._spoke = self._spoke or bool(res.get("content"))
        return res

    async def _complete_seen(self, messages: list[dict]) -> dict:
        if self.frame is not None:
            messages = list(messages)
            last = messages[-1]
            if last["role"] == "user" and isinstance(last["content"], str):
                messages[-1] = {"role": "user", "content": [_image(self.frame.png), {"type": "text", "text": last["content"] + "\n\n" + NOW}]}
            else:
                messages.append({"role": "user", "content": [_image(self.frame.png), {"type": "text", "text": NOW}]})
        return await super()._complete(messages)


_CJK = re.compile(r"[\u4e00-\u9fff]")
ASK = re.compile(r"[?？]")

_WORDS = {
    "left": ("left", "左"), "right": ("right", "右"), "middle": ("middle", "中间"),
    "no": (r"\bno\b", "not that", "不对", "不是"), "stop": (r"\bstop\b", "停", "别碰"), "thanks": ("thank", "谢谢"),
    "hold": (r"\bwait\b", r"\bno\b", r"\bstop\b", "等一下", "不对", "停"),  # heard mid-sentence: halt the arm, then listen
    "yes": (r"\byes\b", "对，就是", "就是那个"), "never": ("never mind", "算了"),
}
HAND_WORDS = re.compile(r"(left|right) hand|([左右])手", re.IGNORECASE)
CHAIN = re.compile(r"pick it with the (\w+) hand, handover\(\) it, then place it with the (\w+) hand")
CLAUSES = re.compile(r"[，,。；;：:！!]|\band then\b|\bthen\b|\band\b|再")
MANY = re.compile(r"都|东西|\b(things|ones|everything|all)\b", re.IGNORECASE)  # a rule, not one object
ALL = re.compile(r"东西|\beverything\b", re.IGNORECASE)
ALSO = re.compile(r"也|\btoo\b|\bas well\b", re.IGNORECASE)
LEAVE = re.compile(r"不用动|别动|\bleave (that|it)\b", re.IGNORECASE)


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
        self.hands: dict | None = None  # a two-armed robot's hands (the session's context)
        self.hand: str | None = None  # the hand the user asked for
        self.chain: list[tuple[str, dict]] = []  # the calls still to make for the goal (a handover's pick / handover / place)
        self.queue: list[tuple[str, str]] = []  # a multi-object request: the (object, place) goals after this one
        self.multi = False  # working on a multi-object request (a correction re-queues the goal it interrupts)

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
                self.hands = ctx.get("hands")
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
            elif isinstance(d, ToolResult) and d.error and not d.id.endswith(":done") and "handover()" in d.content and self.goal:
                self.running = None  # two hands: the one that has it, or the one that reaches it, must pass it on
                m = CHAIN.search(d.content)
                if m:
                    self.chain = [("handover", {}), ("place", {"target": self.goal[1], "hand": m.group(2)})]
                    out.append(self._call(t + self.think_ms, "pick", object=self.goal[0], hand=m.group(1)))
                else:
                    self.chain = [("put", self._goal_args())]
                    out.append(self._call(t + self.think_ms, "handover"))
            elif isinstance(d, ToolResult) and d.id.endswith(":done"):
                if self.running is not None and d.id == f"{self.running.id}:done":
                    self.running = None
                    if not d.error and self.chain and self.goal:
                        name, args = self.chain.pop(0)
                        out.append(self._call(t + self.think_ms, name, **args))
                    elif d.content.startswith("put_back finished") and self.goal:
                        out.append(self._call(t + self.think_ms, "put", **self._goal_args()))
                    elif d.error and self.goal and self.fails < self.retries:
                        self.fails += 1
                        self.chain = []
                        out.append(self._say(t + self.think_ms, "抱歉，没成功，我再试一次。" if self.lang == "zh" else "Sorry, that failed. Trying again."))
                        out.append(self._call(t + self.think_ms, "put", **self._goal_args()))
                    elif not d.error and self.goal and self.queue:  # the next object of the request, without a word
                        self.goal, self.fails, self.chain = self.queue.pop(0), 0, []
                        out.append(self._call(t + self.think_ms, "put", **self._goal_args()))
                    elif not d.error and self.goal:
                        self.multi = False
                        if not self.heard:  # not over the user
                            out.append(self._say(t + self.think_ms, "放好了。" if self.lang == "zh" else "Done."))
                        self.goal = None
        if self.heard or not self.todo:
            return out
        text, self.todo = " ".join(self.todo), []
        return out + self._respond(t + self.think_ms, text)

    def _goal_args(self) -> dict:
        return {"object": self.goal[0], "target": self.goal[1], **({"hand": self.hand} if self.hand else {})}

    def _respond(self, t: int, text: str) -> list[Frame]:
        zh = self.lang == "zh"
        if _has(text, "stop"):
            self.goal = None
            return [self._call(t, "stop"), self._say(t, "好的，停下了。" if zh else "Stopped.")]
        if _has(text, "thanks") or _has(text, "never"):
            return []
        m = HAND_WORDS.search(text) if self.hands else None
        if m:
            self.hand = (m.group(1) or {"左": "left", "右": "right"}[m.group(2)]).lower()
            text = HAND_WORDS.sub(" ", text)  # (not a side of the table)
        items = self._items(text)
        if items is not None:
            return self._many(t, text, items)
        if self.multi and LEAVE.search(text):  # "no, leave that one": drop it, on with the rest
            out = [self._call(t, "stop")] if self.running is not None else []
            self.running, self.chain = None, []
            self.goal = self.queue.pop(0) if self.queue else None
            out.append(self._say(t, "好的。" if zh else "Okay."))
            if self.goal:
                out.append(self._call(t, "put", **self._goal_args()))
            return out
        objs, place = self._match(text)
        if m and not objs and self.goal:  # "no, the left hand" / "use the right hand instead": the same goal, that hand
            self.chain = []
            return [self._call(t, "stop"), self._say(t, "好，换手。" if zh else "OK, switching hands."),
                    self._call(t, "put", **self._goal_args())]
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
        if self.wrong_first and not self.tried_wrong and self.hand and self.hands and objs and place is not None:  # the other hand
            self.tried_wrong = True
            self.goal, self.asked, self.fails, self.chain = (objs[0]["id"], place["id"]), None, 0, []
            other = next(h for h in self.hands if h != self.hand)
            return [self._say(t, "好的。" if zh else "Okay."), self._call(t, "put", object=objs[0]["id"], target=place["id"], hand=other)]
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
        new = (objs[0]["id"], place["id"])
        if self.multi:  # a correction inside a multi-object request: this one now, the one it interrupts later
            self.queue = [x for x in self.queue if x[0] != new[0]]
            if self.goal and self.goal[0] != new[0]:
                self.queue.insert(0, self.goal)
        self.goal, self.asked, self.fails, self.chain = new, None, 0, []
        out.append(self._say(t, "好的。" if zh else "Okay."))
        out.append(self._call(t, "put", **self._goal_args()))
        return out


    def _items(self, text: str) -> list[tuple[str, str]] | None:
        """A request about several objects, as (object, place) goals in the order said — clause by clause, each naming
        a place and what goes there: a colour and / or a category (all that fit), everything, or one object (as
        ``_match``). None: an ordinary one-object request (one clause, one object, no "all")."""
        plural = {o["cls"]: "glasses" if o["cls"] == "glass" else o["cls"] + "s" for o in self.objects}  # "the apples": a rule
        items = []
        many = bool(MANY.search(text)) or any(re.search(rf"\b{w}\b", text, re.IGNORECASE) for w in plural.values())
        for clause in CLAUSES.split(text):
            low = clause.lower()
            place = next((p for p in self.places if p["cls"] in low or CLS_ZH.get(p["cls"], "\0") in clause), None)
            if place is None:
                continue
            cols = {o["color"] for o in self.objects if o["color"] in low or COLOR_ZH.get(o["color"], "\0") in clause}
            clss = {o["cls"] for o in self.objects if o["cls"] in low or CLS_ZH.get(o["cls"], "\0") in clause}
            if cols or clss:
                objs = [o for o in self.objects if (not cols or o["color"] in cols) and (not clss or o["cls"] in clss)]
            elif ALL.search(clause):
                objs = list(self.objects)
            else:
                continue
            if len(objs) > 1 and not many:  # look-alikes, not a rule: the one-object path asks which
                return None
            objs.sort(key=lambda o: o["x"])
            items += [(o["id"], place["id"]) for o in objs if (o["id"], place["id"]) not in items]
        adds = bool(ALSO.search(text)) and bool(self.queue or self.goal)  # "that one too", while at it
        if not items or (len(items) == 1 and not many and not adds):
            return None
        return items

    def _many(self, t: int, text: str, items: list[tuple[str, str]]) -> list[Frame]:
        """Work through several goals one ``put`` at a time (the queue), saying nothing between them; "that one too"
        adds to the queue and carries on with the goal it was on (a "wait" halted the arm: it starts it again)."""
        zh, out = self.lang == "zh", []
        if ALSO.search(text) and (self.goal or self.queue):
            self.queue += [x for x in items if x != self.goal and x not in self.queue]
            if self.goal and self.running is None:
                out.append(self._call(t, "put", **self._goal_args()))
            return [self._say(t, "好的。" if zh else "Okay.")] + out
        if self.running is not None:
            out.append(self._call(t, "stop"))
        first, *rest = items
        self.goal, self.asked, self.fails, self.chain, self.queue, self.multi = first, None, 0, [], rest, True
        out.append(self._say(t, "好的。" if zh else "Okay."))
        out.append(self._call(t, "put", **self._goal_args()))
        return out


class ServoRobotAgent(RuleRobotAgent):
    """``RuleRobotAgent`` streaming actions: a skill becomes waypoints (above the object, down, close, lift, over the
    place, down, open, lift) that it servos to, one ``robot.action`` per step, on the latest ``robot.state``. A grasp
    that closes on nothing, or a held object that is no longer held, fails the skill (as the world's skill would).
    Needs ``objects: full`` (positions and heights)."""

    def __init__(self, spec: AgentSpec, *a, tol: float = 0.004, **kw):
        super().__init__(spec, *a, **kw)
        self.tol = tol
        self.arm: dict | None = None  # the latest robot.state
        self.plan: list[dict] = []
        self.job: ToolCall | None = None
        self.wait = 0  # steps to let a grip settle
        self.vmax = 0.3
        self.carrying: tuple | None = None  # (id, x, y, h): what it picked, and from where

    def describe(self) -> dict:
        return {**super().describe(), "name": "ServoRobotAgent", "actions": "chunk"}

    def _call(self, t: int, name: str, **args) -> Frame:
        frame = super()._call(t, name, **args)  # (the trace and ``running``)
        self.job, self.plan, self.wait = (None, [], 0) if name == "stop" else (frame.data, self._waypoints(name, args), 0)
        return Frame(ACTION, t, {})  # a placeholder: the step's action is computed from the plan

    def _waypoints(self, name: str, args: dict) -> list[dict]:
        objs = {o["id"]: o for o in self.objects}
        places = {p["id"]: p for p in self.places}
        held = self.carrying[0] if self.carrying and (self.arm or {}).get("holding") else None
        steps, oid = [], args.get("object")
        if self.arm is not None and not self.arm["open"] and held is None:  # closed on nothing (a miss, a slip): open first
            steps.append({"grip": "open"})
        if held is not None and held != oid and name in ("pick", "put", "put_back"):  # holding the wrong one: put it back
            _, x, y, h = self.carrying
            steps += [{"to": (x, y, CARRY_Z + h), "holds": True}, {"to": (x, y, h + 0.02), "holds": True},
                      {"grip": "open", "moved": (held, x, y)}, {"to": (x, y, CARRY_Z + h)}]
            held = None
        if name in ("pick", "put") and oid in objs and held is None:
            o = objs[oid]
            steps += [{"to": (o["x"], o["y"], o["h"] + 0.10)}, {"to": (o["x"], o["y"], o["h"])}, {"grip": "close", "obj": oid},
                      {"to": (o["x"], o["y"], CARRY_Z + o["h"]), "holds": True}]
        if name in ("place", "put") and args.get("target") in places:
            p, h = places[args["target"]], (objs.get(oid) or {}).get("h", 0.1)
            steps += [{"to": (p["x"], p["y"], CARRY_Z + h), "holds": True}, {"to": (p["x"], p["y"], h + 0.02), "holds": True},
                      {"grip": "open", "moved": (oid or held, p["x"], p["y"])}, {"to": (p["x"], p["y"], CARRY_Z + h)}]
        if name == "point" and oid in objs:
            o = objs[oid]
            steps.append({"to": (o["x"], o["y"], o["h"] + 0.12)})
        if name == "home":
            steps.append({"to": HOME})
        return steps

    def act(self, t: int, obs: list[Frame]) -> list[Frame]:
        rest = []
        for f in obs:
            if f.stream == PROPRIO:
                self.arm = f.data
            elif f.stream == "session" and (f.data.context or {}).get("action"):
                self.vmax = f.data.context["action"].get("v_max", self.vmax)
                rest.append(f)
            else:
                rest.append(f)
        done = self._servo(t)
        out = super().act(t, rest + (done or []))
        return [f for f in out if f.stream != ACTION] + [self._action(t)]  # one action a step, from the plan as it now is

    def _servo(self, t: int) -> list[Frame] | None:
        """Advance the plan on the latest state; a finished or failed job comes back as its ``:done`` result."""
        if self.job is None or self.arm is None:
            return None
        if self.plan and self.plan[0].get("holds") and self.wait == 0 and not self.arm["holding"] and "grip" not in self.plan[0]:
            return self._finish(t, f"{self.job.name} failed: the gripper is empty", error=True)
        while self.plan:
            s = self.plan[0]
            if "grip" in s:
                if self.wait == 0:
                    self.wait = 2
                    return None
                self.wait -= 1
                if self.wait > 0:
                    return None
                if s["grip"] == "close" and not self.arm["holding"]:
                    return self._finish(t, f"{self.job.name} failed: the grasp missed", error=True)
                if s["grip"] == "close":
                    o = next(o for o in self.objects if o["id"] == s["obj"])
                    self.carrying = (o["id"], o["x"], o["y"], o["h"])
                if s["grip"] == "open":
                    self.carrying = None
                if "moved" in s:
                    oid, x, y = s["moved"]
                    for o in self.objects:
                        if o["id"] == oid:
                            o["x"], o["y"] = x, y
                self.plan.pop(0)
                continue
            if math.dist(self.arm["pos"], s["to"]) <= self.tol:
                self.plan.pop(0)
                continue
            return None
        return self._finish(t, f"{self.job.name} finished")

    def _finish(self, t: int, text: str, error: bool = False) -> list[Frame]:
        job, self.job, self.plan, self.wait = self.job, None, [], 0
        return [Frame("tool.result", t, ToolResult(f"{job.id}:done", job.name, text, error=error))]

    def _action(self, t: int) -> Frame:
        if self.job is None or not self.plan or self.arm is None:
            return Frame(ACTION, t, {"v": [0.0, 0.0, 0.0]})
        s = self.plan[0]
        if "grip" in s:
            return Frame(ACTION, t, {"v": [0.0, 0.0, 0.0], **({"grip": s["grip"]} if self.wait == 2 else {})})
        e = [b - a for a, b in zip(self.arm["pos"], s["to"])]
        d = math.hypot(*e)
        step_s = self.spec.chunk_ms / 1000
        speed = min(self.vmax, d / step_s)
        return Frame(ACTION, t, {"v": [x / d * speed for x in e] if d > 0 else [0.0, 0.0, 0.0]})
