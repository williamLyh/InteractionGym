"""Any CUA adapter as a ``ToolBackend``: the agent's tools are the environment's actions, its picture goes on the shared
screen, and its ``view`` is the checker's verdict on every config the caller's eyes watch (``cua.caller``).

After each action the backend asks the adapter to check the state against each step's true config and its variants
(the misspoken one, decoys): ``view["steps"][k] = {"want": score, "variants": {name: score}}``. That is all the caller
reads from the screen, so what they notice is decided by the world. Checks cost real time, not simulated time.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from ..core import Task
from ..tools import ToolBackend, ToolCall, ToolResult, ToolWorld
from ..video import SCREEN
from .adapter import CUAEnv, Obs, TaskSpec

INSTRUCTIONS = (
    "You operate the caller's {device} for them on a voice call. The screen is shared: the caller sees everything you do, "
    "and you see it too, as an image with each message. Each tool acts on the {device} and returns the screen afterwards. "
    "Do what the caller asks; tell them briefly what you are doing, in plain words (never mention tools or element ids). "
    "If something you need is missing or unclear, ask the caller instead of guessing. Before an action that cannot be "
    "undone (sending, paying, deleting), make sure it is what the caller wants. Keep everything you say to one short sentence.\n\n{actions}"
)


class _Handle:
    """One open environment and the thread all its calls run on."""

    def __init__(self, env: CUAEnv, specs: list[TaskSpec], seed: int):
        self.env, self.specs = env, specs
        self.pool = ThreadPoolExecutor(1, thread_name_prefix=f"cua-{env.name}")
        self.h = self.pool.submit(env.open, specs, seed).result()

    async def run(self, fn, *args):
        return await asyncio.get_running_loop().run_in_executor(self.pool, fn, *args)

    def close(self) -> None:
        try:
            self.pool.submit(self.env.close, self.h).result()
        finally:
            self.pool.shutdown(wait=False)


class CUABackend(ToolBackend):
    """``adapter``: a ``CUAEnv``. ``text``: pass the screen's text (accessibility tree / UI dump) in tool results (else
    only the picture). ``check_every``: check the variants after every n-th action (the true config after every one)."""

    def __init__(self, adapter: CUAEnv, text: bool = True, check_every: int = 1, max_text: int = 6000):
        self.adapter, self.text, self.check_every, self.max_text = adapter, text, check_every, max_text
        self.name = adapter.name
        self.description = f"The caller's {adapter.device}"

    def tools(self, caller="agent"):
        return self.adapter.tools() if caller == "agent" else []

    def instructions(self, caller="agent"):
        return INSTRUCTIONS.format(device=self.adapter.device, actions=self.adapter.instructions_text).strip()

    def reset(self, task: Task, rng) -> dict:
        steps = task.scenario["steps"]
        specs = [TaskSpec.from_dict(s["spec"]) for s in steps]
        h = _Handle(self.adapter, specs, task.scenario["cua"].get("seed", 0))
        st = {"backend": self, "h": h, "steps": steps, "specs": specs, "obs": h.pool.submit(self.adapter.observe, h.h).result(), "n": 0,
              "irreversible": [], "checks": []}
        st["view"] = h.pool.submit(self._check, st, True).result()
        return st

    def _check(self, st: dict, variants: bool, final: bool = False) -> dict:
        out = []
        for step, spec in zip(st["steps"], st["specs"]):
            row = {"want": float(self.adapter.check(st["h"].h, spec, final)), "variants": {}}
            if variants:
                for name, v in step["variants"].items():
                    row["variants"][name] = float(self.adapter.check(st["h"].h, spec.variant({tuple(v["path"]): v["value"]}), final))
            elif st.get("view"):
                row["variants"] = dict(st["view"]["steps"][len(out)]["variants"])
            out.append(row)
        return {"steps": out, "ended": st["obs"].ended, "irreversible": list(st["irreversible"]), "n": st["n"]}

    async def call(self, st: dict, caller: str, call: ToolCall) -> ToolResult:
        h = st["h"]
        obs: Obs = await h.run(self.adapter.act, h.h, call.name, dict(call.arguments))
        st["obs"], st["n"] = obs, st["n"] + 1
        if await h.run(self.adapter.irreversible, h.h, call.name, dict(call.arguments), obs):
            st["irreversible"].append({"n": st["n"], "name": call.name, "args": dict(call.arguments)})
        st["view"] = await h.run(self._check, st, st["n"] % self.check_every == 0)
        st["checks"].append({"n": st["n"], "steps": st["view"]["steps"]})
        body = (f"Error: {obs.error}\n" if obs.error else "") + (obs.text[: self.max_text] if self.text else "")
        if obs.ended:
            body += "\n(The task has ended.)"
        return ToolResult(call.id, call.name, body.strip() or "done", error=bool(obs.error), images=(obs.png,) if obs.png else ())

    def finish(self, st: dict) -> dict:
        """The final check (``CUAEnv.check(final=True)``) of every task and variant, once the call is over."""
        if st.get("h") is None:
            return st["view"]
        if "final" not in st:
            st["final"] = st["h"].pool.submit(self._check, st, True, True).result()
        return st["final"]

    def render(self, st):
        return st["obs"].png

    def view(self, st):
        return st["view"]

    def fork(self, st, n):
        raise NotImplementedError("a live machine cannot be copied")

    @staticmethod
    def close(st) -> None:
        if st and st.get("h"):
            st["h"].close()
            st["h"] = None


def tool_world(adapter: CUAEnv, latency_ms=600, **kw) -> ToolWorld:
    """The machine on the shared screen: the agent's actions one after the other (one pair of hands), each taking
    ``latency_ms`` of simulated time; every change of the picture goes to ``video.SCREEN`` with the checker's view."""
    return ToolWorld({adapter.name: CUABackend(adapter, **kw)}, latency_ms=latency_ms, screen=SCREEN, serial=("agent",))


def backend_state(env, node: str = "tools") -> dict:
    """The backend's state in a finished (or running) ``Env``."""
    world = env.sim.states[node]
    return next(iter(world["services"].values()))
