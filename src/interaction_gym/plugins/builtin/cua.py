"""Any CUA environment as a duplex call, as plugins (``interaction_gym.cua``): name the adapter, get the tasks, the
machine on the shared screen, the caller who watches it and the scoring — the same rows for every adapter.

- ``task/cua``: an adapter's tasks as calls (``cua.make_task``), for each cue and seed; a chain of ids is one staged call;
- ``tool/cua``: the adapter's machine (``cua.CUABackend``) — put it in ``node/tool_world`` with ``screen: user.screen``;
- ``role/cua_caller``: the caller (``cua.CUACaller``) on an LLM row, with a voice;
- ``agent/cua_script``: replays the adapter's own solution of each task when it is asked (adapters that have one: the
  plumbing check, no model); ``agent/screen_tool``: a vision LLM with the machine's tools (``agents.watcher``);
- ``scorer/cua``: the checker on the end state against what the caller meant (``cua.evaluate``) → ``eval.reward``.

Bundle ``cua`` wires them on the toy phone; ``--set`` the adapter (``env``) and the model rows to run a real one.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..registry import PluginError, plugin
from .agents import Factory
from .roles import VOICE_REFS, _voice


def _adapter(name: str, kw: dict):
    from ... import cua
    try:
        return cua.get(name, **kw)
    except KeyError as e:
        raise PluginError(f"cua: {e}") from None


@dataclass
class CuaTasksConfig:
    env: str = "toy"
    ids: list | None = None  # task ids; an item that is a list is a chain on one machine (staged); None: every task
    cues: list = field(default_factory=lambda: ["none"])
    seeds: list = field(default_factory=lambda: [0])
    env_kw: dict = field(default_factory=dict)
    skip_unfit: bool = True  # leave out (id, cue) pairs the task cannot take (no slot to misspeak, ...)
    notify: bool = False  # events on the screen too: an advert, then a code the caller waits for (cua.spoken)
    caller: bool = False  # a persona per task (cua.spoken.CALLERS): voice, profile, surroundings


@plugin("task", "cua", config=CuaTasksConfig)
def cua_tasks(ctx, cfg: CuaTasksConfig) -> list:
    """Calls about an adapter's tasks: each id (or chain) × cue × seed."""
    from ... import cua

    env = _adapter(cfg.env, cfg.env_kw)
    ids = cfg.ids if cfg.ids is not None else env.task_ids()
    out = []
    for i in ids:
        for cue in cfg.cues:
            if cue in ("staged", "session") and not isinstance(i, list):
                continue
            for seed in cfg.seeds:
                try:
                    out.append(cua.make_task(env, i, cue, seed, notify=cfg.notify, caller=cfg.caller))
                except ValueError:
                    if not cfg.skip_unfit:
                        raise
    if not out:
        raise PluginError(f"task/cua: no task fits ({cfg.env}: ids {ids}, cues {cfg.cues})")
    return out


@dataclass
class CuaToolConfig:
    env: str = "toy"
    env_kw: dict = field(default_factory=dict)
    text: bool = True  # pass the screen's text in tool results (else only the picture)
    check_every: int = 1
    clock: str = "free"  # "lockstep": the machine runs only as long as the simulated time (paused otherwise; cua.backend)


@plugin("tool", "cua", config=CuaToolConfig)
def cua_tool(ctx, cfg: CuaToolConfig):
    """The adapter's machine: its actions as tools, its picture on the shared screen, the checker's verdicts as the view."""
    from ... import cua

    return cua.CUABackend(_adapter(cfg.env, cfg.env_kw), text=cfg.text, check_every=cfg.check_every, clock=cfg.clock)


@dataclass
class CuaCallerConfig:
    llm: str = "user_llm"  # row id of a backend/chat
    voice: dict = field(default_factory=dict)  # VoiceConfig
    timing: dict = field(default_factory=lambda: {"respond_after_ms": 600, "nudge_after_ms": 12000})
    notice_ms: int = 900  # from the screen showing a mistake to the caller saying so
    think_ms: int = 1500  # staged: from the screen showing a step done to asking for the next
    idle_ms: int = 6000


@plugin("role", "cua_caller", config=CuaCallerConfig, refs={"llm": (), **VOICE_REFS})
def cua_caller(ctx, cfg: CuaCallerConfig):
    """The caller watching the machine (``cua.CUACaller``): asks, corrects what the checker shows wrong, asks for the
    next step of a staged call; per episode."""
    from ... import cua
    from ...integrations import cobrowse as co
    from ...user import TurnTaking

    voice, llm = _voice(ctx, cfg.voice), ctx[cfg.llm]
    try:
        tt = TurnTaking(**cfg.timing)
    except TypeError as e:
        raise PluginError(f"role/cua_caller: {e}") from None
    return lambda ep: cua.CUACaller(cua.CUASource(llm), voice=voice, timing=tt, notice_ms=cfg.notice_ms, think_ms=cfg.think_ms, idle_ms=cfg.idle_ms)


@plugin("backend", "cua_rule_caller")
def cua_rule_caller(ctx, kw: dict):
    """A caller "LLM" without a model (``cua.RuleCaller``): corrects what the screen shows wrong, gives a held-back
    value when asked, thanks when all is done — for plumbing runs."""
    from ... import cua

    return cua.RuleCaller()


@dataclass
class CuaScriptConfig:
    env: str = "toy"
    env_kw: dict = field(default_factory=dict)
    gap_ms: int = 1500  # between its actions
    look_ms: int = 4000  # before an irreversible action, the caller gets this long to look


@plugin("agent", "cua_script", requires=("controlled",), config=CuaScriptConfig)
def cua_script(ctx, cfg: CuaScriptConfig):
    """Replays the adapter's ``solution(spec)`` for every task the caller has asked for (the plumbing check)."""
    from ... import cua

    env = _adapter(cfg.env, cfg.env_kw)
    if not hasattr(env, "solution"):
        raise PluginError(f"agent/cua_script: adapter {cfg.env!r} has no solution(spec)")
    spec = ctx["controlled"].spec
    return Factory(lambda ep: cua.ScriptedAgent(spec, env, ep.task, cfg.gap_ms, cfg.look_ms))


@dataclass
class ScreenToolConfig:
    llm: str = "agent_llm"  # row id of a backend/tool_chat that takes images
    tts: str | None = None
    voice: str = "aiden"
    language: str = "English"
    llm_ms: int | str = 800  # "measured": each round takes as long as it really took
    look_ms: int = 1000
    max_rounds: int = 40
    keep_results: int | None = 3


@plugin("agent", "screen_tool", requires=("controlled",), config=ScreenToolConfig, refs=("llm", "tts"))
def screen_tool(ctx, cfg: ScreenToolConfig):
    """A vision LLM that operates the shared screen with the session's tools and talks (``agents.watcher.ScreenToolAgent``)."""
    from ...agents.watcher import ScreenToolAgent

    spec, llm, tts = ctx["controlled"].spec, ctx[cfg.llm], ctx[cfg.tts] if cfg.tts else None
    return Factory(lambda ep: ScreenToolAgent(spec, llm, cfg.llm_ms, cfg.look_ms, cfg.max_rounds, tts=tts, voice=cfg.voice,
                                              language=cfg.language, keep_results=cfg.keep_results), audio_out=tts is not None)


@dataclass
class CuaScorerConfig:
    node: str = "user"
    tools: str = "tools"
    close: bool = True  # close the machine once scored (the driver keeps no other handle on it)


@plugin("scorer", "cua", config=CuaScorerConfig)
def cua_scorer(ctx, cfg: CuaScorerConfig):
    """``cua.evaluate`` → ``eval.reward`` (total = success; parts: as meant, late correction, asked / guessed)."""
    from ... import cua

    def score(ep, env, agent) -> dict:
        try:
            res = cua.evaluate(env, env.sim.task, cfg.node, cfg.tools)
        finally:
            if cfg.close:
                cua.CUABackend.close(cua.backend_state(env, cfg.tools))
        parts = {"as_meant": float(res["as_meant"]), "late_correction": float(res["late_correction"])}
        for k in ("asked", "guessed"):
            if k in res:
                parts[k] = float(res[k])
        ep["eval"]["reward"] = {"total": float(res["success"]), "parts": parts}
        ep["meta"]["verifier"] = cua.VERIFIER
        return {k: v for k, v in res.items() if k != "user_llm"}
    return score
