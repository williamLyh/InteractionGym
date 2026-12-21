"""``ScriptedAgent``: replays an adapter's own ``solution(spec)`` for each task the caller asks for — the plumbing check
of a CUA call without a model (like ``agent/tau_oracle``). It reads the task (an oracle), so it does what the caller
*meant*; it says one line before acting and reports when done, and leaves ``look_ms`` before any irreversible action."""

from __future__ import annotations

from ..core import Chunk, Frame, Segment
from ..tools import CALL, ToolCall, ToolResult
from .adapter import CUAEnv, Obs, TaskSpec


class ScriptedAgent:
    def __init__(self, spec, env: CUAEnv, task, gap_ms: int = 1500, look_ms: int = 4000):
        self.spec, self.env, self.gap_ms, self.look_ms = spec, env, gap_ms, look_ms
        self.steps = task.scenario["steps"]
        self.heard, self.queue, self.n, self.stage, self.trace = {}, [], 0, 0, []

    def describe(self) -> dict:
        return {"name": "scripted CUA oracle (the adapter's own solution)", "kind": "text", "model": None}

    def _plan(self, t: int, stage: int) -> list:
        out, at = [(t + 300, "say", "Sure, I'm on it.")], t + 800
        for step in (s for s in self.steps if s["stage"] == stage):
            for name, args in self.env.solution(TaskSpec.from_dict(step["spec"])):
                if self.env.irreversible(None, name, args, Obs()):
                    at += self.look_ms
                out.append((at, name, args))
                at += self.gap_ms
        out.append((at, "say", "Done."))  # (it reports: a caller who sees only the screen goes by it too)
        return out

    async def act(self, t, obs):
        for f in obs:
            if isinstance(f.data, Chunk):
                self.heard[f.data.id] = self.heard.get(f.data.id, "") + f.data.text
                if f.data.last:
                    text = self.heard.pop(f.data.id)
                    if self.n == 0 or text.startswith("Great. Next"):
                        self.queue += self._plan(t, self.stage)
                        self.stage += 1
        out = []
        while self.queue and self.queue[0][0] <= t:
            at, name, arg = self.queue.pop(0)
            self.n += 1
            self.trace.append({"t": t, "call": name, "args": arg})
            if name == "say":
                out.append(Frame(self.spec.out, t, Segment(f"a{self.n}", t, 1200, arg)))
            else:
                out.append(Frame(CALL["agent"], t, ToolCall(f"c{self.n}", name, arg)))
        return out


class ReactiveAgent:
    """Plays an adapter's own ``policy(spec, text, memo)`` from the machine's screens — the model-free baseline of a
    real-time task (``catch``, ``juggle``), as ``ScriptedAgent`` is of a form-filling one. It starts acting from the
    caller's first words (``start="words"``: watching for a throw) or once the request is over (``"request"``);
    every decision reads the text of the last tool result and lands ``think_ms`` of simulated time after that result
    arrived, so it acts on what it saw ``think_ms`` ago (0: a model whose thinking does not cost simulated time — IG's
    data mode; a model's real round time: eval mode)."""

    def __init__(self, spec, env: CUAEnv, task, think_ms: int = 0, start_ms: int = 300, start: str = "words"):
        assert start in ("words", "request"), start
        self.spec, self.env, self.think_ms, self.start_ms, self.start = spec, env, think_ms, start_ms, start
        self.task_spec = TaskSpec.from_dict(task.scenario["steps"][0]["spec"])
        self.started, self.pending, self.ready_at, self.text, self.memo = False, None, None, "", {}
        self.n, self.trace, self.done, self.answered = 0, [], False, False

    def describe(self) -> dict:
        return {"name": f"reactive policy (the adapter's own), {self.think_ms} ms per decision", "kind": "text", "model": None}

    async def act(self, t, obs):
        out = []
        for f in obs:
            if isinstance(f.data, Chunk) and not self.started and (self.start == "words" or f.data.last):
                self.started, self.ready_at = True, t + self.start_ms  # from the caller's first words, or once asked
            if isinstance(f.data, Chunk) and f.data.last and not self.answered:
                self.answered = True
                self.n += 1
                out.append(Frame(self.spec.out, t, Segment(f"a{self.n}", t, 700, "Ready.")))
            elif isinstance(f.data, ToolResult) and f.data.id == self.pending:
                self.pending, self.text, self.ready_at = None, f.data.content, t + self.think_ms
        if self.done or not self.started or self.pending is not None or self.ready_at is None or t < self.ready_at:
            return out
        acts = self.env.policy(self.task_spec, self.text, self.memo)
        if not acts:
            self.done = True
        for name, args in acts:
            self.n += 1
            self.trace.append({"t": t, "call": name, "args": args})
            if name == "say":
                out.append(Frame(self.spec.out, t, Segment(f"a{self.n}", t, 900, args)))
                self.ready_at = t + 1000
            else:
                self.pending = f"c{self.n}"
                out.append(Frame(CALL["agent"], t, ToolCall(self.pending, name, args)))
                break
        return out
