"""Any CUA environment as a duplex call, as plugins (``interaction_gym.cua``): name the adapter, get the tasks, the
machine on the shared screen, the caller who watches it and the scoring — the same rows for every adapter.

- ``task/cua``: an adapter's tasks as calls (``cua.make_task``), for each cue and seed; a chain of ids is one staged call;
- ``tool/cua``: the adapter's machine (``cua.CUABackend``) — put it in ``node/tool_world`` with ``screen: user.screen``;
- ``role/cua_caller``: the caller (``cua.CUACaller``) on an LLM row, with a voice;
- ``agent/cua_script``: replays the adapter's own solution of each task when it is asked (adapters that have one: the
  plumbing check, no model); ``agent/cua_reactive``: plays the adapter's own policy on its screens, a fixed time per
  decision (real-time tasks: ``catch``, ``juggle``); ``agent/screen_tool``: a vision LLM with the machine's tools (``agents.watcher``);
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
    hold_kind: str | None = None  # session cue: e.g. person or file
    values: dict = field(default_factory=dict)  # task ID -> named slot overrides
    skip_unfit: bool = True  # leave out (id, cue) pairs the task cannot take (no slot to misspeak, ...)
    notify: bool = False  # events on the screen too: an advert, then a code the caller waits for (cua.spoken)
    caller: bool = False  # a persona per task (cua.spoken.CALLERS): voice, profile, surroundings


@plugin("task", "cua", config=CuaTasksConfig)
def cua_tasks(ctx, cfg: CuaTasksConfig) -> list:
    """Calls about an adapter's tasks: each id (or chain) × cue × seed."""
    from ... import cua

    env = _adapter(cfg.env, cfg.env_kw)
    ids = cfg.ids if cfg.ids is not None else env.task_ids()
    requested = {key for item in ids for key in (item if isinstance(item, list) else [item])}
    if unknown := cfg.values.keys() - requested:
        raise PluginError(f"task/cua: values provided for unselected tasks {sorted(unknown)}")
    out = []
    for i in ids:
        for cue in cfg.cues:
            if cue in ("staged", "session") and not isinstance(i, list):
                continue
            for seed in cfg.seeds:
                try:
                    out.append(cua.make_task(env, i, cue, seed, notify=cfg.notify, caller=cfg.caller,
                                             values=cfg.values, hold_kind=cfg.hold_kind))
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
    urls: list | None = None  # env remote: several machines (cua.remote servers); as many calls run at once (driver.concurrency)
    copies: int = 1  # an in-process adapter (catch, juggle): this many machines, as many calls at once
    text: bool = True  # pass the screen's text in tool results (else only the picture)
    check_every: int = 1
    clock: str = "free"  # "lockstep": the machine runs only as long as the simulated time (paused otherwise; cua.backend)
    check_ms: int | None = None  # check at most this often (simulated ms); None: after every action
    recheck_ms: int | None = None  # also check this often while nobody acts
    live_check: bool = True  # False: no checks during the call (a caller with eyes: screen needs none), the final one only
    python: dict | None = None  # also a python tool for the agent (cua.calc): {ms: "measured" | n, timeout_s: s}


@plugin("tool", "cua", config=CuaToolConfig)
def cua_tool(ctx, cfg: CuaToolConfig):
    """The adapter's machine(s): its actions as tools, its picture on the shared screen, the checker's verdicts as the view."""
    from ... import cua

    if cfg.urls:
        machines = [_adapter(cfg.env, {**cfg.env_kw, "url": u}) for u in cfg.urls]
    else:
        machines = [_adapter(cfg.env, cfg.env_kw) for _ in range(cfg.copies)] if cfg.copies > 1 else _adapter(cfg.env, cfg.env_kw)
    return cua.CUABackend(machines, text=cfg.text, check_every=cfg.check_every, clock=cfg.clock, check_ms=cfg.check_ms,
                          recheck_ms=cfg.recheck_ms, live_check=cfg.live_check, python=cfg.python)


@dataclass
class CuaCallerConfig:
    tick_system: str | None = None  # format with {persona}
    tick_ask: str | None = None  # format with {now}, {state}, {asked}, {note}
    instructions: str = ""  # extra caller guidance, appended to the task persona
    llm: str = "user_llm"  # row id of a backend/chat (the caller's words)
    see: bool = False  # the LLM also gets the screen as an image each time it decides (a vision model)
    spoken_first: bool = False  # the first request in the caller's own spoken words (cua.CUASource)
    voice: dict = field(default_factory=dict)  # VoiceConfig; voice.clone a backend/clone_fallback with voice: null keeps the persona's preset as the fallback
    voice_packs: str | None = None  # a JSON list of real speakers' voice packs (user.VoicePack): each call's caller cloned from one
    listener: str | None = None  # row id of a backend/chat deciding LISTEN / BACKCHANNEL / INTERRUPT while the agent talks
    listener_params: dict | None = None  # its request fields (e.g. a reasoning model's max_tokens)
    timing: dict = field(default_factory=lambda: {"respond_after_ms": 600, "nudge_after_ms": 12000})  # TurnTaking (role/user's)
    behaviors: dict | str | None = None  # Behaviors fields, or "persona" (the persona's surroundings, asides, backchannels)
    soundscape: dict | None = None  # Soundscape(**dict) (e.g. {bank: <path>}); None: none
    plan: dict | None = None  # when each next request comes: {after, over, working} probabilities (openapps.AppUser)
    notice_ms: int = 900  # from the screen showing a mistake to the caller saying so
    think_ms: int = 1500  # staged: from the screen showing a step done to asking for the next
    idle_ms: int = 6000
    lag_ms: int = 10_000  # a step not shown done may be the check lagging this long after the agent spoke
    bye_ms: int | None = None  # hangs up this long after the last words once they have said goodbye (None: never)
    quiet_ms: int | None = None  # hangs up after this long with nobody speaking or acting, every request asked
    end_on_ended_ms: int | None = None  # hangs up this long after the machine says the task has ended (needs tool/cua live_check)
    eyes: str = "screen"  # "screen": judges from the screen's picture and what it heard, as a person would (cua.ScreenEyes);
    # "check": the checker's verdicts (needs tool/cua live_check)
    look_ms: int = 3000  # eyes: screen — looks at most this often, when the screen changed or someone spoke
    look_llm: str | None = None  # eyes: screen — row id of a backend/tool_chat for the looks, with a short-term memory of
    # what it saw and heard (look_memory_ms, dropped look_step_ms at a time; prompt caching); None: each look alone, on llm
    look_memory_ms: int = 10_000
    look_step_ms: int = 5000
    turns: str = "events"  # "tick": every tick_ms one look_llm call judges the screen and decides whether to speak now
    # (an answer, a correction, a cut-in), instead of a line written whenever the agent's line ends (cua.CUACaller)
    tick_ms: int = 1000


@plugin("role", "cua_caller", config=CuaCallerConfig, refs={"llm": (), "listener": (), "look_llm": (), **VOICE_REFS})
def cua_caller(ctx, cfg: CuaCallerConfig):
    """The caller watching the machine (``cua.CUACaller``): asks, corrects what it sees wrong, asks for the
    next step of a staged call, changes their mind when the session plans it, hangs up; per episode."""
    import json
    from pathlib import Path

    from ... import cua
    from ...soundscape import Soundscape
    from ...user import LLMListener, VoicePack
    from .roles import behaviors, turn_taking

    from ...cua.caller import TICK_ASK, TICK_SYSTEM

    voice, llm = _voice(ctx, cfg.voice), ctx[cfg.llm]
    tt = turn_taking(cfg.timing, "role/cua_caller")
    packs = json.loads(Path(cfg.voice_packs).read_text()) if cfg.voice_packs else None
    listener = LLMListener(ctx[cfg.listener], params=cfg.listener_params) if cfg.listener else None
    plan = {"over_ms": (400, 2500), "working_ms": (3000, 9000), **cfg.plan} if cfg.plan else None
    kw = {k: v for k, v in (("behaviors", behaviors(cfg.behaviors) if cfg.behaviors is not None else None), ("listener", listener)) if v is not None}

    def make(ep):
        if packs and ep is not None:
            ep.task.scenario["voice_pack"] = VoicePack.choose(packs, ep.task)
        scape = Soundscape(**cfg.soundscape) if cfg.soundscape is not None else None
        source = cua.CUASource(llm, see=cfg.see, spoken_first=cfg.spoken_first, instructions=cfg.instructions)
        return cua.CUACaller(source, voice=voice, timing=tt,
                             tick_system=cfg.tick_system or TICK_SYSTEM, tick_ask=cfg.tick_ask or TICK_ASK,
                             notice_ms=cfg.notice_ms, think_ms=cfg.think_ms, idle_ms=cfg.idle_ms, lag_ms=cfg.lag_ms, plan=plan,
                             bye_ms=cfg.bye_ms, quiet_ms=cfg.quiet_ms, eyes=cfg.eyes, look_ms=cfg.look_ms,
                             look_llm=ctx[cfg.look_llm] if cfg.look_llm else None, look_memory_ms=cfg.look_memory_ms, look_step_ms=cfg.look_step_ms,
                             turns=cfg.turns, tick_ms=cfg.tick_ms, end_on_ended_ms=cfg.end_on_ended_ms,
                             **({"soundscape": scape} if scape else {}), **kw)
    return make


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
class CuaReactiveConfig:
    env: str = "catch"
    env_kw: dict = field(default_factory=dict)
    think_ms: int = 0  # simulated time per decision (0: thinking stops the world — data mode)
    start_ms: int = 300  # after it starts
    start: str = "words"  # "words": from the caller's first words (watching); "request": once the request is over


@plugin("agent", "cua_reactive", requires=("controlled",), config=CuaReactiveConfig)
def cua_reactive(ctx, cfg: CuaReactiveConfig):
    """Plays the adapter's ``policy(spec, text, memo)`` on the machine's screens, ``think_ms`` per decision (adapters
    that have one: ``catch``) — the model-free baseline of a real-time task (``cua.ReactiveAgent``)."""
    from ... import cua

    env = _adapter(cfg.env, cfg.env_kw)
    if not hasattr(env, "policy"):
        raise PluginError(f"agent/cua_reactive: adapter {cfg.env!r} has no policy(spec, text, memo)")
    spec = ctx["controlled"].spec
    return Factory(lambda ep: cua.ReactiveAgent(spec, env, ep.task, cfg.think_ms, cfg.start_ms, cfg.start))


@dataclass
class ScreenToolConfig:
    llm: str = "agent_llm"  # row id of a backend/tool_chat that takes images
    tts: str | None = None
    steady: bool = False  # one steady preset voice for the whole call (agents.speech.SteadySpeech), seeded per episode
    voice: str = "aiden"
    language: str = "English"
    llm_ms: int | str = 800  # "measured": each round takes as long as it really took
    look_ms: int = 1000
    max_rounds: int = 40
    keep_results: int | None = 3
    max_frames: int = 6  # pictures per model call (the stream since its last call)
    narrate: bool = False  # also say the words that come with tool calls (else only what is for the caller)
    early: bool = False  # act (tools only, silent) on a request while the caller still talks
    endpoint_ms: list | None = None  # speak this long after the caller stops: [mean, sd, min] ms
    hold_unfinished: bool = False  # say nothing when the caller paused mid-sentence
    asr_like: bool = False  # hear the words as a streaming ASR gives them
    extra_rules: str = ""  # additional instructions after the standard or custom rules
    rules: str | None = None  # its manners (None: agents.watcher.RULES); "@<path>": read from that file
    memory_ms: int | None = None  # a short-term memory: every picture kept this long, dropped step_ms at a time (prompt caching)
    step_ms: int = 5000
    memory_frames: int | None = None  # at most this many pictures in memory (older ones go a step at a time): the model's context
    wait_for_ask: bool = False  # no glances before the caller's first words: it starts on the request, not on the screen
    tick_ms: int | None = None  # woken at this fixed rate (simulated ms) with the readout and picture, instead of waiting itself
    tick_tool: str = "wait"  # the look the harness calls for a tick (called with ms: 0); not offered to the agent
    tick_wakes: list = field(default_factory=list)  # tools whose results wake it at once (e.g. [python])
    act_while_listening: bool = False  # its work rounds go on while the caller talks (a game: a player keeps the stick)


@plugin("agent", "screen_tool", requires=("controlled",), config=ScreenToolConfig, refs=("llm", "tts"))
def screen_tool(ctx, cfg: ScreenToolConfig):
    """A vision LLM that operates the shared screen with the session's tools and talks (``agents.watcher.ScreenToolAgent``)."""
    from ...agents.speech import SteadySpeech
    from ...agents.watcher import RULES, ScreenToolAgent

    spec, llm, tts = ctx["controlled"].spec, ctx[cfg.llm], ctx[cfg.tts] if cfg.tts else None
    rules = RULES if cfg.rules is None else cfg.rules
    if rules.startswith("@"):
        from pathlib import Path
        rules = Path(rules[1:]).read_text().strip()

    if cfg.extra_rules:
        rules += "\n" + cfg.extra_rules

    def make(ep):
        seed = ep.seed if ep is not None else 0
        voice = SteadySpeech(tts, seed=seed) if tts is not None and cfg.steady else tts
        return ScreenToolAgent(spec, llm, cfg.llm_ms, cfg.look_ms, cfg.max_rounds, tts=voice, voice=cfg.voice, language=cfg.language,
                               keep_results=cfg.keep_results, max_frames=cfg.max_frames, quiet=not cfg.narrate, early=cfg.early,
                               endpoint_ms=tuple(cfg.endpoint_ms) if cfg.endpoint_ms else None, hold_unfinished=cfg.hold_unfinished,
                               asr_like=cfg.asr_like, seed=seed, rules=rules,
                               memory_ms=cfg.memory_ms, step_ms=cfg.step_ms, memory_frames=cfg.memory_frames,
                               wait_for_ask=cfg.wait_for_ask, tick_ms=cfg.tick_ms, tick_tool=cfg.tick_tool,
                               tick_wakes=tuple(cfg.tick_wakes), act_while_listening=cfg.act_while_listening)
    return Factory(make, audio_out=tts is not None)


@dataclass
class CuaScorerConfig:
    node: str = "user"
    tools: str = "tools"
    close: bool = True  # close the machine once scored (the driver keeps no other handle on it; frees it for the next call)


@plugin("scorer", "cua", config=CuaScorerConfig)
def cua_scorer(ctx, cfg: CuaScorerConfig):
    """``cua.evaluate`` → ``eval.reward`` (total = success; parts: as meant, late correction, asked / guessed); the
    call's record (``meta.cua``), one line on it (``meta.note``, ``cua.summary``) and what the replay page reads
    (``meta.agent_rounds``, ``coords``, ``goal``)."""
    from ... import cua

    def score(ep, env, agent) -> dict:
        world = cua.backend_state(env, cfg.tools)
        machine = world["h"].env if world.get("h") else None
        try:
            res = cua.evaluate(env, env.sim.task, cfg.node, cfg.tools)
        finally:
            if cfg.close:
                cua.CUABackend.close(world)
        parts = {"as_meant": float(res["as_meant"]), "late_correction": float(res["late_correction"])}
        for k in ("asked", "guessed"):
            if k in res:
                parts[k] = float(res[k])
        sc = env.sim.task.scenario
        ep["eval"]["reward"] = {"total": float(res["success"]), "parts": parts}
        ep["meta"].update(verifier=cua.VERIFIER, cua=res, note=cua.summary(res), goal=sc["steps"][0]["want"],
                          benchmark=f"cua.{sc['cua']['env']}.{'+'.join(sc['cua']['ids']) if isinstance(sc['cua']['ids'], list) else sc['cua']['ids']}",
                          coords=getattr(machine, "coords", "pixels"), hung_up=env.sim.states[cfg.node].get("hung_up"))
        if hasattr(agent, "trace"):
            ep["meta"]["agent_rounds"] = agent.trace
        return {k: v for k, v in res.items() if k != "user_llm"}
    return score


@dataclass
class CuaLogConfig:
    usage: list = field(default_factory=list)  # row ids of model backends whose token usage is printed at the end
    turns: bool = True  # print each call's words too


@plugin("sink", "cua_log", config=CuaLogConfig)
def cua_log(ctx, cfg: CuaLogConfig):
    """Prints ``== <episode>: <meta.note>`` per call (and its words), and the models' usage when the run ends."""
    import json

    from .sinks import Sink

    class Log(Sink):
        def write(self, ep, env, agent) -> None:
            print(f"\n== {ep['meta']['episode_id']}: {ep['meta'].get('note', '')}", flush=True)
            if cfg.turns:
                for t in ep["turns"]:
                    if t["text"]:
                        print(f"   {t['start_time'] / 1000:6.1f}s {t['role']:5s} {t['text']}", flush=True)

        def close(self) -> None:
            for rid in cfg.usage:
                try:
                    client = ctx[rid]
                except PluginError:  # (a row this composition removed)
                    continue
                usage = getattr(client, "usage", None) or getattr(getattr(client, "inner", None), "usage", None) or {}
                print(f"{rid} usage: {json.dumps(usage)}", flush=True)
    return Log()
