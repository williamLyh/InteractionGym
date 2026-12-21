"""Tool-use environments behind one interface.

The env only knows ``ToolSpec`` / ``ToolCall`` / ``ToolResult`` and the ``ToolWorld``
node, which routes calls by caller, applies simulated latency and forks with the
episode. Any external tool environment (τ-bench domains, MCP servers, plain Python
functions, a robot skill API, ...) plugs in by implementing a ``ToolBackend`` adapter.

Streams: the agent calls on ``policy.tool_call`` and hears back on ``tool.result``;
a simulated user calls on ``user.tool_call`` and hears back on ``tool.user_result``.
A world that can be seen (a browser page) can also publish its picture as a video stream (``ToolWorld(screen=...)``).
"""

from __future__ import annotations

import copy
import dataclasses
import inspect
import json
from dataclasses import dataclass, field
from typing import Any, Callable

from .core import Frame, Node, Task

CALL = {"agent": "policy.tool_call", "user": "user.tool_call"}
RESULT = {"agent": "tool.result", "user": "tool.user_result"}
CALLER = {stream: caller for caller, stream in CALL.items()}


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str = ""
    parameters: dict = field(default_factory=lambda: {"type": "object", "properties": {}})  # JSON schema
    service: str = ""  # the backend (service) the tool belongs to

    def openai(self) -> dict:
        return {"type": "function", "function": {"name": self.name, "description": self.description, "parameters": self.parameters}}


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ToolResult:
    id: str
    name: str
    content: str  # what the caller reads (JSON text for structured results)
    error: bool = False
    images: tuple = ()  # PNG bytes the result also shows, e.g. a screenshot after a computer-use action
    ms: float | None = None  # how long the call took, wall clock, when the backend measured it (``latency_ms="measured"``)


class ToolBackend:
    """Adapter base class. Per-episode state comes from ``reset`` and is passed back to
    ``call``; keep everything mutable in it so that episodes fork cleanly. ``name`` and
    ``description`` identify the backend as a service in the discover-mode catalog."""

    name: str = "tools"
    description: str = ""
    state_group: str | None = None  # backends (services) with the same group share one per-episode state

    def tools(self, caller: str = "agent") -> list[ToolSpec]:
        return []

    def instructions(self, caller: str = "agent") -> str:
        """Text the caller needs in its prompt (e.g. a domain policy)."""
        return ""

    def context(self, caller: str, state: Any) -> dict:
        """What this environment chooses to reveal to ``caller`` when its tools are loaded (e.g. an
        account overview). The backend decides: anything secret, or meant to be obtained by calling
        a tool, simply stays out. Default: nothing."""
        return {}

    def reset(self, task: Task, rng) -> Any:
        return None

    async def call(self, state: Any, caller: str, call: ToolCall) -> ToolResult:
        raise NotImplementedError

    def fork(self, state: Any, n: int) -> list[Any]:
        return [copy.deepcopy(state) for _ in range(n)]

    def clock(self, state: Any, t: int) -> None:
        """The simulated time now, given at every step before that step's calls: a backend whose world runs in real
        time (a live machine) keeps it in step. Default: nothing."""

    def render(self, state: Any) -> bytes | None:
        """The world's current picture (PNG), for backends that can be seen (e.g. a browser page); None: nothing to show."""
        return None

    async def refresh(self, state: Any, t: int) -> None:
        """Bring the world up to time ``t`` without anyone acting on it (a live machine's clock, a message arriving,
        a page still loading), so that ``render`` shows it then (``ToolWorld(refresh_ms=...)``). Default: nothing."""

    def next_event(self, state: Any) -> int | None:
        """When the world will next change on its own (a scheduled event), so it is refreshed then. Default: never."""
        return None

    def view(self, state: Any) -> dict | None:
        """What the picture shows, as data (e.g. the values in a form's fields): carried with each frame, for simulated
        people who look at it. None: nothing."""
        return None

    def evaluate(self, task: Task, log: list[Frame], truncated: bool = False) -> dict | None:
        """Optional outcome reward computed by the backend from the episode log."""
        return None


META_TOOLS = [
    ToolSpec("list_services", "List the services whose tools can be loaded, with a short description of each."),
    ToolSpec("search_tools", "Search all services for tools matching a query; returns tool names, services and descriptions.",
             {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}),
    ToolSpec("load_tools", "Load every tool of a service so that it can be called; returns their schemas and the service's instructions.",
             {"type": "object", "properties": {"service": {"type": "string"}}, "required": ["service"]}),
]
DISCOVER_INSTRUCTIONS = (
    "Tools are organised in services. Only the services' names and descriptions are known at first: "
    "use list_services or search_tools to find what you need, then load_tools(service) before calling a tool."
)


class ToolWorld(Node):
    """Executes tool calls through one or more backends (services); results arrive after
    ``latency_ms`` (a number, or a function of the call, e.g. slow search vs. instant lookup, or ``"measured"``: as
    long as the backend says the call took, ``ToolResult.ms``, in real time).

    How the agent learns what it can call (``mode``):

    - ``"all"``: every tool schema is in the session from the start (benchmark setting).
    - ``"discover"``: the session holds only a catalog of services and three meta-tools
      (``list_services``, ``search_tools``, ``load_tools``); a service's tools become callable
      once loaded, which also sends the agent a session update. Simulated users always see
      all of their own tools.

    With several services, tool names are qualified as ``<service>__<tool>``. Services whose
    backends set the same ``state_group`` operate on one shared world (reset once, forked together).

    ``screen`` (a stream name, e.g. ``video.SCREEN``): the picture of every backend that can ``render`` it is published
    on that stream as ``VideoFrame``s, at the start of the episode and after each call that changed it (whoever made it),
    at the time the call's result arrives.

    ``serial`` (callers): each of these callers' calls start only when its previous call has finished, like one pair
    of hands (several calls sent at once run one after the other); otherwise they all start when sent.

    ``refresh_ms``: the screen is also re-rendered every ``refresh_ms`` (``ToolBackend.refresh``), so what changes on
    its own shows (a notification, a page still loading) — not while one of the service's calls is still running (its
    result shows when the call ends), and only until ``quiet_ms`` passed without a call or a change (so a finished call
    can end); each backend's ``next_event`` is refreshed on time whatever the quiet.
    """

    SESSION = "session"

    def __init__(self, backends: ToolBackend | dict[str, ToolBackend], latency_ms: int | str | Callable[[ToolCall], int] = 0,
                 callers=("agent", "user"), mode: str = "all", screen: str | None = None, serial=(),
                 refresh_ms: int | None = None, quiet_ms: int | None = 15_000):
        if isinstance(backends, ToolBackend):
            backends = {backends.name: backends}
        assert mode in ("all", "discover"), mode
        self.backends = backends
        self.latency_ms = latency_ms
        self.mode = mode
        self.screen = screen
        self.serial = tuple(serial)
        self.refresh_ms, self.quiet_ms = refresh_ms, quiet_ms
        assert refresh_ms is None or (screen and refresh_ms > 0), "refresh_ms re-renders the screen: set screen"
        self.reads = tuple(CALL[c] for c in callers)
        qualify = len(backends) > 1
        self.specs: dict[str, dict[str, ToolSpec]] = {}  # caller -> exposed name -> spec
        self.route: dict[str, dict[str, tuple[str, str]]] = {}  # caller -> exposed name -> (service, backend's name)
        for caller in ("agent", "user"):
            self.specs[caller], self.route[caller] = {}, {}
            for svc, backend in backends.items():
                for spec in backend.tools(caller):
                    exposed = f"{svc}__{spec.name}" if qualify else spec.name
                    assert exposed not in self.specs[caller], f"duplicate tool {exposed}"
                    self.specs[caller][exposed] = dataclasses.replace(spec, name=exposed, service=svc)
                    self.route[caller][exposed] = (svc, spec.name)

    # ---- what the agent is told at the start of the episode

    def catalog(self) -> list[dict]:
        return [{"service": svc, "description": b.description, "tools": len(b.tools("agent"))} for svc, b in self.backends.items()]

    def instructions(self, services=None) -> str:
        parts = [b.instructions("agent") for svc, b in self.backends.items() if services is None or svc in services]
        return "\n\n".join(p for p in parts if p)

    def context(self, state, services) -> dict:
        """What the given services choose to reveal to the agent (namespaced by service when there are several)."""
        ctx = {svc: self.backends[svc].context("agent", state["services"][svc]) for svc in services}
        ctx = {svc: c for svc, c in ctx.items() if c}
        if len(self.backends) == 1:
            return next(iter(ctx.values()), {})
        return ctx

    def session(self, task: Task, state=None) -> dict:
        """This node's contribution to the agent's initial session. In discover mode a service's
        context is revealed only once it is loaded."""
        if self.mode == "all":
            ctx = self.context(state, self.backends) if state is not None else {}
            return {"mode": "all", "instructions": self.instructions(), "tools": list(self.specs["agent"].values()), "context": ctx}
        return {"mode": "discover", "instructions": DISCOVER_INSTRUCTIONS, "tools": list(META_TOOLS), "services": self.catalog()}

    # ---- episode

    def abort(self, state) -> None:
        """The episode failed and will not be scored: each backend that holds something per episode (a machine)
        lets it go (``close``)."""
        for svc, b in self.backends.items():
            close = getattr(b, "close", None)
            if close is not None and state and svc in state.get("services", {}):
                try:
                    close(state["services"][svc])
                except Exception:  # noqa: BLE001
                    pass

    def init_state(self, task, rng):
        services, groups = {}, {}
        for svc, b in self.backends.items():
            if b.state_group is None:
                services[svc] = b.reset(task, rng)
            else:  # one world for the whole group, reset by its first backend
                if b.state_group not in groups:
                    groups[b.state_group] = b.reset(task, rng)
                services[svc] = groups[b.state_group]
        return {"services": services, "loaded": [], "shown": {}, "free": {}, "busy": {}, "active": 0}

    def _frames(self, state, t: int, services, note: str = "") -> list[Frame]:
        """A new frame on the screen stream for each of ``services`` whose picture changed."""
        from .video import VideoFrame

        out = []
        ended = state.setdefault("shown_ended", {})
        for svc in services if self.screen else ():
            png = self.backends[svc].render(state["services"][svc])
            view = self.backends[svc].view(state["services"][svc])
            # also when the task has just ended on a picture that stays (a game over): the viewer must hear of it
            # (Tyrian r14, 2026-12-21: the frozen game-over screen was never sent again, and the caller never hung up)
            now_ended = bool(view.get("ended")) if isinstance(view, dict) else False
            if png is not None and (png != state["shown"].get(svc) or now_ended != ended.get(svc, False)):
                state["shown"][svc], state["active"] = png, max(state.get("active", 0), t)
                ended[svc] = now_ended
                out.append(Frame(self.screen, t, VideoFrame(png, svc, note, view)))
        return out

    async def step(self, state, t, inbox):
        out = []
        if self.screen and not state["shown"]:  # the first picture, at the start
            out += self._frames(state, t, self.backends)
        if inbox:
            seen = set()
            for svc, b in self.backends.items():  # (a state shared by several services hears the time once)
                if id(state["services"][svc]) not in seen:
                    seen.add(id(state["services"][svc]))
                    b.clock(state["services"][svc], t)
        if self.refresh_ms is not None:
            out += await self._refresh(state, t)
        for f in inbox:
            caller, call = CALLER[f.stream], f.data
            wait = max(0, state["free"].get(caller, t) - t) if caller in self.serial else 0  # one pair of hands: after the previous call
            if caller == "agent" and self.mode == "discover" and call.name in {m.name for m in META_TOOLS}:
                res, update = self._meta(state, call)
                lat = wait + self._latency(call, res)
                out.append(Frame(RESULT[caller], t + lat, res))
                if update is not None:
                    out.append(Frame(self.SESSION, t + lat, update))
            else:
                svc = None
                if call.name not in self.route[caller]:
                    res = ToolResult(call.id, call.name, f"Error: unknown tool {call.name}", error=True)
                elif caller == "agent" and self.mode == "discover" and self.route[caller][call.name][0] not in state["loaded"]:
                    s = self.route[caller][call.name][0]
                    res = ToolResult(call.id, call.name, f"Error: tool {call.name} is not loaded; call load_tools(service={s!r}) first", error=True)
                else:
                    svc, inner = self.route[caller][call.name]
                    res = await self.backends[svc].call(state["services"][svc], caller, dataclasses.replace(call, name=inner))
                    res = dataclasses.replace(res, name=call.name)
                lat = wait + self._latency(call, res)
                if svc is not None:
                    out += self._frames(state, t + lat, [svc], f"{caller}: {inner}")
                    busy = state.setdefault("busy", {})
                    busy[svc] = max(busy.get(svc, 0), t + lat)
                out.append(Frame(RESULT[caller], t + lat, res))
            state["active"] = max(state.get("active", 0), t + lat)
            if caller in self.serial:
                state["free"][caller] = t + lat
        return out, self._wake(state, t)

    async def _refresh(self, state, t: int) -> list[Frame]:
        """Re-render every service not in the middle of a call, after bringing its world up to ``t``."""
        seen, ready = set(), []
        for svc, b in self.backends.items():
            if state.get("busy", {}).get(svc, 0) > t:
                continue
            ready.append(svc)
            if id(state["services"][svc]) not in seen:
                seen.add(id(state["services"][svc]))
                await b.refresh(state["services"][svc], t)
        return self._frames(state, t, ready, "on its own")

    def _wake(self, state, t: int) -> int | None:
        if self.refresh_ms is None:
            return None
        times = [max(e, t + 1 if e > t else t + self.refresh_ms) for svc, b in self.backends.items()
                 if (e := b.next_event(state["services"][svc])) is not None]  # (one held up by a running call: the next refresh)
        if self.quiet_ms is None or t - state.get("active", 0) < self.quiet_ms:
            times.append(t + self.refresh_ms)
        return min(times) if times else None

    def _latency(self, call: ToolCall, res: ToolResult) -> int:
        if self.latency_ms == "measured":
            return round(res.ms or 0)
        return self.latency_ms(call) if callable(self.latency_ms) else self.latency_ms

    def _meta(self, state, call: ToolCall):
        name, args = call.name, call.arguments
        if name == "list_services":
            return ToolResult(call.id, name, json.dumps(self.catalog())), None
        if name == "search_tools":
            words = [w for w in str(args.get("query", "")).lower().replace("_", " ").split() if w]
            scored = []
            for spec in self.specs["agent"].values():
                hay = f"{spec.name.replace('_', ' ')} {spec.description} {spec.service}".lower()
                score = sum(w in hay for w in words)
                if score:
                    scored.append((score, spec))
            hits = [{"service": s.service, "name": s.name, "description": s.description} for _, s in sorted(scored, key=lambda x: -x[0])[:10]]
            return ToolResult(call.id, name, json.dumps(hits)), None
        svc = args.get("service")
        if svc not in self.backends:
            return ToolResult(call.id, name, f"Error: unknown service {svc!r}", error=True), None
        if svc not in state["loaded"]:
            state["loaded"].append(svc)
        tools = [s for s in self.specs["agent"].values() if s.service == svc]
        body = {"service": svc, "instructions": self.backends[svc].instructions("agent"), "tools": [s.openai() for s in tools]}
        own = self.backends[svc].context("agent", state["services"][svc])
        if own:
            body["context"] = own
        ctx = self.context(state, [svc])  # as merged into the session (namespaced when there are several services)
        loaded = [s for s in self.specs["agent"].values() if s.service in state["loaded"]]
        update = {"mode": "discover", "instructions": self.instructions(state["loaded"]), "tools": list(META_TOOLS) + loaded,
                  "services": self.catalog(), "context": ctx}
        return ToolResult(call.id, name, json.dumps(body)), update

    def fork(self, state, n):
        copies = {}  # id(state) -> its n copies: a state shared by several services is forked once and stays shared
        for svc, b in self.backends.items():
            s = state["services"][svc]
            if id(s) not in copies:
                copies[id(s)] = b.fork(s, n)
        return [{"services": {svc: copies[id(state["services"][svc])][i] for svc in self.backends}, "loaded": list(state["loaded"]),
                 "shown": dict(state["shown"]), "free": dict(state.get("free", {}))} for i in range(n)]


def tool_log(log: list[Frame]) -> list[tuple[int, str, ToolCall, ToolResult | None]]:
    """(call time, caller, call, result) for every tool call in a log — for backend evaluators."""
    caller_of = {stream: caller for caller, stream in RESULT.items()}
    results = {(caller_of[f.stream], f.data.id): f.data for f in log if f.stream in caller_of}  # ids are per caller
    return [(f.t, CALLER[f.stream], f.data, results.get((CALLER[f.stream], f.data.id))) for f in log if f.stream in CALLER]


# ---------------------------------------------------------------- plain Python functions


def _spec_from_function(name: str, fn: Callable) -> ToolSpec:
    types = {int: "integer", float: "number", str: "string", bool: "boolean", list: "array", dict: "object"}
    params = [p for p in inspect.signature(fn).parameters.values() if p.name != "state"]
    props = {p.name: {"type": types.get(p.annotation, "string")} for p in params}
    required = [p.name for p in params if p.default is inspect.Parameter.empty]
    return ToolSpec(name, inspect.getdoc(fn) or "", {"type": "object", "properties": props, "required": required})


class FunctionBackend(ToolBackend):
    """Tools from Python functions. A function may take a ``state`` argument (the episode's
    dict, from ``initial_state`` or ``task.initial_state``) to keep a mutable world."""

    def __init__(self, functions: dict[str, Callable], initial_state: dict | None = None, instructions: str = "",
                 name: str = "tools", description: str = "", context: Callable[[dict], dict] | None = None):
        """``context(state)`` returns what to reveal to the agent up front (default: nothing)."""
        self.functions = functions
        self.initial_state = initial_state
        self._instructions = instructions
        self.name, self.description = name, description
        self._context = context

    def context(self, caller, state):
        return self._context(state) if self._context is not None and caller == "agent" else {}

    def tools(self, caller="agent"):
        return [_spec_from_function(name, fn) for name, fn in self.functions.items()]

    def instructions(self, caller="agent"):
        return self._instructions

    def reset(self, task, rng):
        return copy.deepcopy(self.initial_state if self.initial_state is not None else task.initial_state)

    async def call(self, state, caller, call):
        fn = self.functions.get(call.name)
        if fn is None:
            return ToolResult(call.id, call.name, f"Error: unknown tool {call.name}", error=True)
        try:
            kwargs = dict(call.arguments)
            if "state" in inspect.signature(fn).parameters:
                kwargs["state"] = state
            out = fn(**kwargs)
            if inspect.isawaitable(out):
                out = await out
            return ToolResult(call.id, call.name, out if isinstance(out, str) else json.dumps(out, ensure_ascii=False, default=str))
        except Exception as e:  # tool errors are part of the interaction, not crashes
            return ToolResult(call.id, call.name, f"Error: {e}", error=True)
