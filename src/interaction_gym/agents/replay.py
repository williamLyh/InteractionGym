"""Timed speech and calls for open-loop policies and tool fixtures."""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, field

from ..core import Frame
from ..tools import CALL, ToolBackend, ToolCall, ToolResult, ToolSpec
from ..user import as_turn


@dataclass(frozen=True)
class Call:
    t: int
    name: str
    arguments: dict = field(default_factory=dict)
    result: object = None  # only read by the replay backend
    ms: int = 0
    error: bool = False

    def __post_init__(self):
        if any(type(v) is not int or v < 0 for v in (self.t, self.ms)):
            raise ValueError("t and ms must be non-negative integer milliseconds")
        if not isinstance(self.name, str) or not self.name or not isinstance(self.arguments, dict):
            raise ValueError("each call needs a name and a mapping of arguments")


class ReplayAgent:
    """Release only events falling in this policy step. Model and tool time stay independent."""

    def __init__(self, spec, task, voice, turns, calls):
        self.spec, self.task, self.voice = spec, task, voice
        self.turns = turns
        self.calls = [Frame(CALL["agent"], c.t, ToolCall(f"call-{i}", c.name, c.arguments))
                      for i, c in enumerate(calls)]
        self.pending = None

    def describe(self):
        return {"name": "ReplayAgent", "kind": "audio" if self.voice.speech else "text", "mode": "open_loop"}

    @property
    def busy(self):
        return bool(self.pending)

    async def _schedule(self):
        frames = list(self.calls)
        ref = None
        for i, row in enumerate(self.turns):
            turn = as_turn(row)
            segment = await self.voice.render(f"a{i}", turn.t, turn, self.task, ref)
            ref = self.voice.reference(segment, ref)
            frames.append(Frame(self.spec.out, turn.t, segment))
            cut = row.get("cut_ms")
            if cut is not None and cut < segment.end:
                frames.append(Frame(self.spec.out, cut, segment.cut(cut)))
        return deque(sorted(frames, key=lambda f: f.t))

    async def act(self, t, obs):
        if self.pending is None:
            self.pending = await self._schedule()
        out = []
        while self.pending and self.pending[0].t < t + self.spec.chunk_ms:
            out.append(self.pending.popleft())
        return out


class ReplayTools(ToolBackend):
    """Ordered, exact-match tool fixture. A different input never gets a recorded success."""

    def __init__(self, calls, schemas=None):
        self.calls = calls
        self.schemas = schemas or {}

    def tools(self, caller="agent"):
        return [ToolSpec(name, **self.schemas.get(name, {"description": "Scripted replay"}))
                for name in dict.fromkeys(c.name for c in self.calls)]

    def reset(self, task, rng):
        return deque(self.calls)

    async def call(self, state, caller, call):
        if not state or (state[0].name, state[0].arguments) != (call.name, call.arguments):
            return ToolResult(call.id, call.name, "Unexpected call in replay", error=True)
        step = state.popleft()
        result = step.result if isinstance(step.result, str) else json.dumps(step.result, ensure_ascii=False)
        return ToolResult(call.id, call.name, result, error=step.error, ms=step.ms)
