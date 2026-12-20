"""``ScriptedAgent``: replays an adapter's own ``solution(spec)`` for each task the caller asks for — the plumbing check
of a CUA call without a model (like ``agent/tau_oracle``). It reads the task (an oracle), so it does what the caller
*meant*; it says one line before acting and reports when done, and leaves ``look_ms`` before any irreversible action."""

from __future__ import annotations

from ..core import Chunk, Frame, Segment
from ..tools import CALL, ToolCall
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
