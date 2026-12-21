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

INSTRUCTIONS = (  # what is operated and how; the assistant's manners are its own (agents.watcher.RULES)
    "The screen is the caller's {device}, shared on the call: the caller sees everything you do, and you see it too, as an "
    "image with each message. Each tool acts on the {device} and returns the screen afterwards.\n\n{actions}"
)


class _Handle:
    """One open environment and the thread all its calls run on."""

    def __init__(self, env: CUAEnv, specs: list[TaskSpec], seed: int, release=None):
        self.env, self.specs, self.release = env, specs, release
        self.pool = ThreadPoolExecutor(1, thread_name_prefix=f"cua-{env.name}")
        self.h = self.pool.submit(env.open, specs, seed).result()
        self.ran_ms, self.since = 0.0, time.monotonic()  # the machine's own clock: time run while paused, and since when it runs

    def machine_ms(self) -> float:
        run = self.ran_ms + ((time.monotonic() - self.since) * 1000 if self.since is not None else 0.0)
        return run - self.env.held_ms(self.h)

    def hold(self) -> None:
        if self.since is not None and self.env.pause(self.h):
            self.ran_ms, self.since = self.machine_ms() + self.env.held_ms(self.h), None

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
            if self.release is not None:
                self.release(self.env)


class CUABackend(ToolBackend):
    """``adapter``: a ``CUAEnv``, or several of the same kind (machines: an episode takes a free one and gives it back
    when closed, so as many calls as machines run at once). ``text``: pass the screen's text (accessibility tree / UI dump) in tool results (else
    only the picture). ``check_every``: check the variants after every n-th action (the true config after every one).
    ``clock``: ``"lockstep"`` (the machine runs as long as the simulated time, see the module docstring) or ``"free"``
    (it runs in real time, whatever the episode's clock says). ``check_ms``: check at most this often in simulated time
    (an action within it leaves the check for the next refresh): checks need the machine running, so with actions every
    few hundred ms a check per action would run the machine well ahead of the simulated time. ``python``: also offer a
    ``python`` tool (``cua.calc``) with ``{"ms": "measured" | n, "timeout_s": s}``: each run takes as long as it really
    took, or n ms (0 in data mode, where the world waits for the agent's thinking); it never touches the machine."""

    def __init__(self, adapter: CUAEnv, text: bool = True, check_every: int = 1, max_text: int = 6000, clock: str = "free",
                 check_ms: int | None = None, recheck_ms: int | None = None, live_check: bool = True, python: dict | None = None):
        assert clock in ("free", "lockstep"), clock
        self.python = python
        self.live_check = live_check  # False: no checks during the call (a caller with ScreenEyes needs none), the final one only
        self.machines = list(adapter) if isinstance(adapter, (list, tuple)) else [adapter]
        self.free = list(self.machines)
        adapter = self.machines[0]
        self.adapter, self.text, self.check_every, self.max_text, self.clock_mode = adapter, text, check_every, max_text, clock
        self.check_ms, self.recheck_ms = check_ms, recheck_ms  # recheck: also check this often with nobody acting (an app
        # may write its state a few seconds after the change: Chrome saves its preferences late)
        self.name = adapter.name
        self.description = f"The caller's {adapter.device}"

    def tools(self, caller="agent"):
        if caller != "agent":
            return []
        from .calc import SPEC
        return self.adapter.tools() + ([SPEC] if self.python is not None else [])

    def instructions(self, caller="agent"):
        return INSTRUCTIONS.format(device=self.adapter.device, actions=self.adapter.instructions_text).strip()

    def reset(self, task: Task, rng) -> dict:
        steps = task.scenario["steps"]
        specs = [TaskSpec.from_dict(s["spec"]) for s in steps]
        if not self.free:
            raise RuntimeError(f"cua: all {len(self.machines)} machines are busy (run at most that many calls at once)")
        h = _Handle(self.free.pop(0), specs, task.scenario["cua"].get("seed", 0), release=self.free.append)
        st = {"backend": self, "h": h, "steps": steps, "specs": specs, "obs": h.pool.submit(h.env.observe, h.h).result(), "n": 0,
              "irreversible": [], "checks": [], "t": 0, "timing": [],
              "cues": [dict(c) for c in task.scenario.get("screen_cues") or []]}  # shown: when it was on the screen (None: could not)
        st["view"] = (h.pool.submit(self._check, st, True).result() if self.live_check else
                      {"steps": [{"want": 0.0, "variants": {}, "since": {}} for _ in steps], "ended": False, "irreversible": [], "n": 0})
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
        scores = st["h"].env.check_all(st["h"].h, [s for _, _, s in todo], final)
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
        if self.python is not None and call.name == "python":
            from . import calc
            out, failed, took = await asyncio.to_thread(calc.run, str(call.arguments.get("code", "")), self.python.get("timeout_s", 5.0))
            ms = self.python.get("ms", "measured")
            return ToolResult(call.id, call.name, out, error=failed, ms=took if ms == "measured" else float(ms))
        lock = self.clock_mode == "lockstep"
        ahead = await h.run(self._catch_up, st) if lock else h.machine_ms() - st["t"]
        t0 = time.monotonic()
        obs: Obs = await h.run(h.env.act, h.h, call.name, dict(call.arguments))
        ms = obs.ms if obs.ms is not None else (time.monotonic() - t0) * 1000
        st["obs"], st["n"] = obs, st["n"] + 1
        if await h.run(h.env.irreversible, h.h, call.name, dict(call.arguments), obs):
            st["irreversible"].append({"n": st["n"], "name": call.name, "args": dict(call.arguments)})
        if not self.live_check:
            pass
        elif self.check_ms is None or st["t"] - st.get("checked_t", -10**9) >= self.check_ms:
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
                c["shown"] = t if await h.run(h.env.notify, h.h, c["sender"], c.get("number", ""), c["text"]) else None
        since = t - st.get("checked_t", -10**9)
        if self.live_check and ((st.get("unchecked") and (self.check_ms is None or since >= self.check_ms)) or (self.recheck_ms and since >= self.recheck_ms)):
            if not st.get("unchecked"):  # (a recheck with nobody acting: a game can end on its own, so its ended flag is read again)
                o = await h.run(h.env.observe, h.h)
                st["obs"] = Obs(st["obs"].text, st["obs"].png, o.ended, st["obs"].error, st["obs"].ms)
            await h.run(self._check_now, st)
        early = lock and getattr(h.env, "dump_paused", False)
        if early:  # (the picture taken and carried back while the machine is held: 2026-12-21, a phone whose screen was
            await h.run(h.hold)  # sent back while it ran gained ~0.2 s on the simulated time at every refresh)
        png = await h.run(h.env.snapshot, h.h)
        if png is not None:  # (the text, and what the agent's actions refer to, stay the last action's)
            st["obs"] = Obs(st["obs"].text, png, st["obs"].ended, st["obs"].error, st["obs"].ms)
        if lock and not early:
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
