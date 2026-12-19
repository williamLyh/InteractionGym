"""Any CUA adapter as a ``ToolBackend``: the agent's tools are the environment's actions, its picture goes on the shared
screen, and its ``view`` is the checker's verdict on every config the caller's eyes watch (``cua.caller``).

After each action the backend asks the adapter to check the state against each step's true config and its variants
(the misspoken one, decoys): ``view["steps"][k] = {"want": score, "variants": {name: score}}``. That is all the caller
reads from the screen, so what they notice is decided by the world. Checks cost real time, not simulated time.

The machine is live: its clock runs in real time while the episode's runs in simulated time. ``clock="lockstep"`` keeps
them in step: the machine is paused (``CUAEnv.pause``) except while it acts, is checked, or catches up, and before each
action it runs until it has run as long as the simulated time since the start (sleeping the difference). So whatever
the episode charges for the agent's thinking (a fixed ``llm_ms``, or what it really took), the machine has run exactly
that long when the next action lands. What it cannot hold back (a check needs the machine running; a machine that
cannot be paused) shows as ``ahead_ms``: how far its clock was past the simulated time at an action.
"""

from __future__ import annotations

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from ..core import Task
from ..tools import ToolBackend, ToolCall, ToolResult, ToolWorld
from ..video import SCREEN
from .adapter import CUAEnv, Obs, TaskSpec

INSTRUCTIONS = (
    "You operate the caller's {device} for them on a voice call. The screen is shared: the caller sees everything you do, "
    "and you see it too, as an image with each message. Each tool acts on the {device} and returns the screen afterwards. "
    "Do what the caller asks. Work quietly: an action needs no words, and the caller watches the screen. Speak only when "
    "you have something for the caller: an answer, a question, a problem, that their request is done, or what they asked "
    "you to tell them; in plain words (never mention tools, coordinates or element ids). "
    "If something you need is missing or unclear, ask the caller instead of guessing. Before an action that cannot be "
    "undone (sending, paying, deleting), make sure it is what the caller wants. When the caller asks you something, answer as soon as you know; do not redo steps "
    "you have already done. Before you say a request is done, check its result (for a file: that it is saved where and as "
    "asked, with what was asked in it); if you cannot check it, say so instead. To set an exact value, type it into its "
    "field rather than clicking small up/down arrows. If an action has not changed the screen after a few tries, try "
    "another way. When you finish what they asked, tell them briefly. Keep everything you say to one short sentence.\n\n{actions}"
)


class _Handle:
    """One open environment and the thread all its calls run on."""

    def __init__(self, env: CUAEnv, specs: list[TaskSpec], seed: int):
        self.env, self.specs = env, specs
        self.pool = ThreadPoolExecutor(1, thread_name_prefix=f"cua-{env.name}")
        self.h = self.pool.submit(env.open, specs, seed).result()
        self.ran_ms, self.since = 0.0, time.monotonic()  # the machine's own clock: time run while paused, and since when it runs

    def machine_ms(self) -> float:
        return self.ran_ms + ((time.monotonic() - self.since) * 1000 if self.since is not None else 0.0)

    def hold(self) -> None:
        if self.since is not None and self.env.pause(self.h):
            self.ran_ms, self.since = self.machine_ms(), None

    def go(self) -> None:
        if self.since is None:
            self.env.resume(self.h)
            self.since = time.monotonic()

    async def run(self, fn, *args):
        return await asyncio.get_running_loop().run_in_executor(self.pool, fn, *args)

    def close(self) -> None:
        try:
            self.pool.submit(self.go).result()
            self.pool.submit(self.env.close, self.h).result()
        finally:
            self.pool.shutdown(wait=False)


class CUABackend(ToolBackend):
    """``adapter``: a ``CUAEnv``. ``text``: pass the screen's text (accessibility tree / UI dump) in tool results (else
    only the picture). ``check_every``: check the variants after every n-th action (the true config after every one).
    ``clock``: ``"lockstep"`` (the machine runs as long as the simulated time, see the module docstring) or ``"free"``
    (it runs in real time, whatever the episode's clock says). ``check_ms``: check at most this often in simulated time
    (an action within it leaves the check for the next refresh): checks need the machine running, so with actions every
    few hundred ms a check per action would run the machine well ahead of the simulated time."""

    def __init__(self, adapter: CUAEnv, text: bool = True, check_every: int = 1, max_text: int = 6000, clock: str = "free",
                 check_ms: int | None = None, recheck_ms: int | None = None):
        assert clock in ("free", "lockstep"), clock
        self.adapter, self.text, self.check_every, self.max_text, self.clock_mode = adapter, text, check_every, max_text, clock
        self.check_ms, self.recheck_ms = check_ms, recheck_ms  # recheck: also check this often with nobody acting (an app
        # may write its state a few seconds after the change: Chrome saves its preferences late)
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
              "irreversible": [], "checks": [], "t": 0, "timing": [],
              "cues": [dict(c) for c in task.scenario.get("screen_cues") or []]}  # shown: when it was on the screen (None: could not)
        st["view"] = h.pool.submit(self._check, st, True).result()
        if self.clock_mode == "lockstep":
            h.pool.submit(h.hold).result()
        return st

    def clock(self, st: dict, t: int) -> None:
        st["t"] = t

    def _catch_up(self, st: dict) -> float:
        """Run the machine until its clock is at the simulated time; how far it was ahead (> 0) or behind."""
        h = st["h"]
        h.go()
        ahead = h.machine_ms() - st["t"]
        if ahead < 0:
            time.sleep(-ahead / 1000)
        return ahead

    def _check_now(self, st: dict) -> None:
        st["view"] = self._check(st, st["n"] % self.check_every == 0)
        st["checks"].append({"n": st["n"], "steps": st["view"]["steps"]})
        st["checked_t"], st["unchecked"] = st["t"], False

    def _check(self, st: dict, variants: bool, final: bool = False) -> dict:
        todo = []  # (step, variant name or None, spec): all checked against the one state, in one call
        for k, (step, spec) in enumerate(zip(st["steps"], st["specs"])):
            todo.append((k, None, spec))
            if variants:
                todo += [(k, name, spec.variant({tuple(v["path"]): v["value"]})) for name, v in step["variants"].items()]
        scores = self.adapter.check_all(st["h"].h, [s for _, _, s in todo], final)
        out = [{"want": 0.0, "variants": {}} for _ in st["steps"]]
        for (k, name, _), x in zip(todo, scores):
            if name is None:
                out[k]["want"] = float(x)
            else:
                out[k]["variants"][name] = float(x)
        if not variants and st.get("view"):
            for k, row in enumerate(out):
                row["variants"] = dict(st["view"]["steps"][k]["variants"])
        since = st.setdefault("since", {})  # (step, variant) -> the action after which it first showed (and still shows)
        for k, row in enumerate(out):
            for name, x in row["variants"].items():
                if x >= 1:
                    since.setdefault(f"{k}:{name}", st["n"])
                else:
                    since.pop(f"{k}:{name}", None)
            row["since"] = {name: since[f"{k}:{name}"] for name in row["variants"] if f"{k}:{name}" in since}
        return {"steps": out, "ended": st["obs"].ended, "irreversible": list(st["irreversible"]), "n": st["n"]}

    async def call(self, st: dict, caller: str, call: ToolCall) -> ToolResult:
        h = st["h"]
        lock = self.clock_mode == "lockstep"
        ahead = await h.run(self._catch_up, st) if lock else h.machine_ms() - st["t"]
        t0 = time.monotonic()
        obs: Obs = await h.run(self.adapter.act, h.h, call.name, dict(call.arguments))
        ms = obs.ms if obs.ms is not None else (time.monotonic() - t0) * 1000
        st["obs"], st["n"] = obs, st["n"] + 1
        if await h.run(self.adapter.irreversible, h.h, call.name, dict(call.arguments), obs):
            st["irreversible"].append({"n": st["n"], "name": call.name, "args": dict(call.arguments)})
        if self.check_ms is None or st["t"] - st.get("checked_t", -10**9) >= self.check_ms:
            await h.run(self._check_now, st)
        else:
            st["unchecked"] = True  # (done at the next refresh that is due)
        if lock:
            await h.run(h.hold)
        st["timing"].append({"n": st["n"], "t": st["t"], "ahead_ms": round(ahead), "act_ms": round(ms)})
        body = (f"Error: {obs.error}\n" if obs.error else "") + (obs.text[: self.max_text] if self.text else "")
        if obs.ended:
            body += "\n(The task has ended.)"
        return ToolResult(call.id, call.name, body.strip() or "done", error=bool(obs.error), images=(obs.png,) if obs.png else (), ms=ms)

    async def refresh(self, st: dict, t: int) -> None:
        """The machine at time ``t`` with nobody acting: the task's screen cues that are due arrive, and the screen is
        taken again (``ToolWorld(refresh_ms=...)``). A cue due while an action runs arrives once it is over (the action
        is done on the machine when it starts, its picture shown when it ends): ``shown`` is when it really did."""
        h, lock = st["h"], self.clock_mode == "lockstep"
        st["t"] = t
        if lock:
            await h.run(self._catch_up, st)
        for c in st["cues"]:
            if "shown" not in c and c["at_ms"] <= t:
                c["shown"] = t if await h.run(self.adapter.notify, h.h, c["sender"], c.get("number", ""), c["text"]) else None
        since = t - st.get("checked_t", -10**9)
        if (st.get("unchecked") and (self.check_ms is None or since >= self.check_ms)) or (self.recheck_ms and since >= self.recheck_ms):
            await h.run(self._check_now, st)
        png = await h.run(self.adapter.snapshot, h.h)
        if png is not None:  # (the text, and what the agent's actions refer to, stay the last action's)
            st["obs"] = Obs(st["obs"].text, png, st["obs"].ended, st["obs"].error, st["obs"].ms)
        if lock:
            await h.run(h.hold)

    def next_event(self, st: dict) -> int | None:
        return min((c["at_ms"] for c in st["cues"] if "shown" not in c), default=None)

    def finish(self, st: dict) -> dict:
        """The final check (``CUAEnv.check(final=True)``) of every task and variant, once the call is over."""
        if st.get("h") is None:
            return st["view"]
        if "final" not in st:
            st["h"].pool.submit(st["h"].go).result()  # (the final check needs the machine running)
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


def tool_world(adapter: CUAEnv, latency_ms=600, refresh_ms: int | None = None, quiet_ms: int | None = 15_000, **kw) -> ToolWorld:
    """The machine on the shared screen: the agent's actions one after the other (one pair of hands), each taking
    ``latency_ms`` of simulated time (``"measured"``: as long as it took on the machine); every change of the picture
    goes to ``video.SCREEN`` with the checker's view; ``refresh_ms``: the screen is also taken that often while nobody
    acts (and when a screen cue is due), so what happens on its own shows, until ``quiet_ms`` without activity (None:
    for the whole call — the screen as a continuous stream; cheap when the adapter's ``snapshot`` costs the machine
    nothing, e.g. OSWorld's screendump). ``kw``: ``CUABackend``'s (e.g. ``clock="lockstep"``)."""
    return ToolWorld({adapter.name: CUABackend(adapter, **kw)}, latency_ms=latency_ms, screen=SCREEN, serial=("agent",),
                     refresh_ms=refresh_ms, quiet_ms=quiet_ms)


def backend_state(env, node: str = "tools") -> dict:
    """The backend's state in a finished (or running) ``Env``."""
    world = env.sim.states[node]
    return next(iter(world["services"].values()))
