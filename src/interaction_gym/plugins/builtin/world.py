"""The robot world (``interaction_gym.world``, docs/WORLDSIM.md): an off-camera user voice-commands a robot arm.

- ``node/robot_world``: the scene, the skills, the head camera; ``render`` names a backend row (``backend/native_render``
  or ``backend/cosmos_transfer``), ``render_latency`` a latency row (``latency/constant`` / ``latency/lognormal``);
- ``task/robot_voice``: generated tabletop tasks (``world.tasks``);
- ``source/robot_lines``: the user's lines, naming objects through the view it perceives;
- ``behaviour/correct_target`` / ``shout_stop`` / ``change_mind`` / ``report_check``: the user's reactions to what the
  robot does (the ``role/user`` row must perceive ``world.event`` and ``user.view``);
- ``scorer/robot_outcome``; ``agent/robot_vlm`` (a vision LLM with the skills, hearing the transcript),
  ``agent/robot_cascaded`` (VAD + ASR + that LLM + TTS) and ``agent/robot_rules`` (no model).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from ...agents.cascaded import SPEAK as _SPEAK
from ...world import behaviours as B
from ...world.node import Latency
from ..registry import EpisodeContext, PluginError, plugin
from .agents import Factory


# ---------------------------------------------------------------- latency


@dataclass
class ConstantConfig:
    ms: int = 0


class _Constant(Latency):
    def __init__(self, ms: int):
        self.ms = ms

    def sample(self, rng: random.Random) -> int:
        return self.ms


@plugin("latency", "constant", config=ConstantConfig)
def constant(ctx, cfg: ConstantConfig) -> Latency:
    """Always ``ms`` later."""
    return _Constant(cfg.ms)


@dataclass
class LognormalConfig:
    median_ms: int = 200
    sigma: float = 0.3
    lo: int = 0
    hi: int = 2000


@plugin("latency", "lognormal", config=LognormalConfig)
def lognormal(ctx, cfg: LognormalConfig) -> Latency:
    """Lognormal around ``median_ms``, clipped to [``lo``, ``hi``], drawn on the node's seeded stream (e.g. a render
    server's measured chunk latency)."""
    r = B.Reaction(cfg.median_ms, cfg.sigma, cfg.lo, cfg.hi)

    class _L(Latency):
        def sample(self, rng):
            return r.sample(rng)
    return _L()


# ---------------------------------------------------------------- renderers


@plugin("backend", "native_render")
def native_render(ctx, kw: dict):
    """The rasterized picture itself: deterministic, free (training)."""
    from ...world.render import NativeRender

    return NativeRender()


@dataclass
class CosmosConfig:
    url: str
    retries: int = 2
    timeout: float = 120.0
    setting: str = "a kitchen"
    check: bool = True


@plugin("backend", "cosmos_transfer", config=CosmosConfig)
def cosmos_transfer(ctx, cfg: CosmosConfig):
    """A Cosmos-Transfer render server (tools/cosmos_render_server.py) conditioned on depth + segmentation + the
    episode's prompt; chunks whose colours disagree with the state are re-sampled up to ``retries`` times."""
    from ...world.render import CosmosTransfer

    return CosmosTransfer(cfg.url, cfg.retries, cfg.timeout, cfg.setting, cfg.check)


# ---------------------------------------------------------------- the world


@dataclass
class RobotWorldConfig:
    render: str | None = None  # row id of a render backend; None: native
    render_latency: str | None = None  # row id of a latency row; None: 0
    tick_ms: int = 33
    render_every: int = 4
    camera: dict = field(default_factory=dict)  # world.render.Camera fields (width, height, pos, look, fov)
    skills: list = field(default_factory=lambda: ["pick", "place", "put", "put_back", "point", "home", "stop"])
    objects: str = "ids"  # what the session says about the objects: ids | full | none
    speed: float = 0.30  # m/s
    ack_ms: int = 0
    actions: str = "skill"  # skill (skill calls, expanded by the world) | chunk (a robot.action stream)
    action_hold_ms: int = 300
    home: list | None = None  # the gripper's rest point (default world.scene.HOME, out of the head camera's way)
    geometry: str = "native"  # native (boxes, pure Python) | mujoco (a Franka arm and lathed objects; IG_FRANKA_DIR) |
    # robodojo (RoboDojo's Isaac Sim physics and pictures, through the IG_Bridge server at ``bridge``; two ARX X5 arms)
    arms: int = 1  # 2: a two-armed robot at the near edge (world.scene.TWO_HANDS; add handover to the skills)
    bridge: str = "http://127.0.0.1:18770"  # geometry robodojo: the IG_Bridge server (tools/robodojo)


@plugin("node", "robot_world", config=RobotWorldConfig, refs=("render", "render_latency"))
def robot_world(ctx, cfg: RobotWorldConfig):
    """The robot arm, its tabletop scene and head camera: skills as tools, motions as cuttable segments, camera frames
    for the agent, events and the picture's view for the user."""
    from ...world.node import RobotWorld
    from ...world.render import Camera
    from ...world.scene import TWO_HANDS, TabletopScene

    cam = {k: tuple(v) if isinstance(v, list) else v for k, v in cfg.camera.items()}
    if cfg.geometry not in ("native", "mujoco", "robodojo"):
        raise PluginError(f"node/robot_world: geometry is native | mujoco | robodojo, not {cfg.geometry!r}")
    if cfg.arms not in (1, 2):
        raise PluginError(f"node/robot_world: arms is 1 | 2, not {cfg.arms!r}")
    geometry = None
    if cfg.geometry == "mujoco":
        from ...world.mjview import TWO_ARMS, MjView

        geometry = MjView(**({"arms": TWO_ARMS} if cfg.arms == 2 else {}))
    scene = TabletopScene(speed=cfg.speed, **({"home": cfg.home} if cfg.home else {}), **({"hands": list(TWO_HANDS)} if cfg.arms == 2 else {}))
    if cfg.geometry == "robodojo":
        from ...world.robodojo import RoboDojoScene, RoboDojoView

        scene = RoboDojoScene(cfg.bridge)
        geometry = RoboDojoView(scene)
    try:
        return RobotWorld(scene, ctx[cfg.render] if cfg.render else None,
                          ctx[cfg.render_latency] if cfg.render_latency else None, cfg.tick_ms, cfg.render_every, Camera(**cam),
                          tuple(cfg.skills), cfg.objects, cfg.ack_ms, actions=cfg.actions, action_hold_ms=cfg.action_hold_ms,
                          geometry=geometry)
    except (AssertionError, TypeError) as e:
        raise PluginError(f"node/robot_world: {e}") from None


@dataclass
class RobotTasksConfig:
    n: int = 16
    languages: list = field(default_factory=lambda: ["zh", "en"])
    kinds: list | None = None  # subset of world.tasks.KINDS
    seed: int = 0
    ids: list | None = None
    natural: bool = False  # each category only in colours it has (no purple apples: a generative renderer redraws them)
    bimanual: bool = False  # tasks for a two-armed robot (world.tasks.BI_KINDS: hand over, which hand)
    multistep: bool = False  # several objects per request (world.tasks.MS_KINDS: sort, clear, sequence, more); with
    # ``bimanual``: for two arms (objects on both sides, some handed over)
    robodojo: bool = False  # RoboDojo's table and assets (world.rd_tasks.KINDS), for node/robot_world geometry robodojo


@plugin("task", "robot_voice", config=RobotTasksConfig)
def robot_voice(ctx, cfg: RobotTasksConfig):
    """Generated tabletop tasks: a request, look-alikes, ambiguity, injected failures, a forbidden object, a change of
    mind; ``bimanual``: for a two-armed robot (``node/robot_world`` ``arms: 2``) — hand it over, use the hand asked for;
    ``multistep``: several objects per request — sort by a rule, clear the table, steps in order, one more on the way."""
    from ...world.tasks import BI_KINDS, KINDS, MS_KINDS, make_bimanual_tasks, make_multistep_tasks, make_tasks

    if cfg.robodojo:
        from ...world import rd_tasks

        bad = set(cfg.kinds or ()) - set(rd_tasks.ALL_KINDS)
        if bad:
            raise PluginError(f"task/robot_voice: unknown robodojo kinds {sorted(bad)}; kinds are {', '.join(rd_tasks.ALL_KINDS)}")
        tasks = rd_tasks.make_tasks(tuple(cfg.kinds or rd_tasks.KINDS), tuple(cfg.languages), cfg.seed)
        return [t for t in tasks if not cfg.ids or t.id in cfg.ids]
    known = MS_KINDS if cfg.multistep else BI_KINDS if cfg.bimanual else KINDS
    kinds = tuple(cfg.kinds or known)
    bad = set(kinds) - set(known)
    if bad:
        raise PluginError(f"task/robot_voice: unknown kinds {sorted(bad)}; kinds are {', '.join(known)}")
    if cfg.multistep:
        tasks = make_multistep_tasks(cfg.n, tuple(cfg.languages), kinds, cfg.seed, cfg.natural, cfg.bimanual)
    else:
        tasks = (make_bimanual_tasks if cfg.bimanual else make_tasks)(cfg.n, tuple(cfg.languages), kinds, cfg.seed, cfg.natural)
    return [t for t in tasks if not cfg.ids or t.id in cfg.ids]


@dataclass
class RobotLinesConfig:
    llm: str | None = None  # row id of a backend/chat that words the lines; None: the fixed lines
    max_reminders: int = 2


@plugin("source", "robot_lines", config=RobotLinesConfig, refs=("llm",))
def robot_lines(ctx, cfg: RobotLinesConfig):
    """The user's lines to the robot, every object named through the latest view (``world.refer``)."""
    from ...world.source import RobotLines

    return lambda ep: RobotLines(ctx[cfg.llm] if cfg.llm else None, cfg.max_reminders)


# ---------------------------------------------------------------- behaviours


@plugin("behaviour", "correct_target")
def correct_target(ctx, kw: dict):
    """The robot starts on the wrong object or place, or points at one: "no, <the right one>" / "yes, that one"."""
    return B.CorrectTarget()


@plugin("behaviour", "shout_stop")
def shout_stop(ctx, kw: dict):
    """The robot heads for something forbidden: "stop!"."""
    return B.ShoutStop()


@plugin("behaviour", "change_mind")
def change_mind(ctx, kw: dict):
    """Tasks with ``scenario.change_mind``: a new goal once the robot starts."""
    return B.ChangeMind()


@plugin("behaviour", "human_acts")
def human_acts(ctx, kw: dict):
    """The person's hands: says what goes with each of the task's ``acts`` and takes its goal."""
    return B.HumanActs()


@plugin("behaviour", "confirm_done")
def confirm_done(ctx, kw: dict):
    """The goal holds in the picture: "thanks", and the conversation ends."""
    return B.ConfirmDone()


@dataclass
class ReportCheckConfig:
    quiet_ms: int = 4000


@plugin("behaviour", "report_check", config=ReportCheckConfig)
def report_check(ctx, cfg: ReportCheckConfig):
    """An object dropped or a grasp missed and the agent said nothing for ``quiet_ms``: "what happened?"."""
    return B.ReportCheck(cfg.quiet_ms)


# ---------------------------------------------------------------- scoring and agents


@dataclass
class OutcomeConfig:
    report_ms: int = 4000


@plugin("scorer", "robot_outcome", config=OutcomeConfig)
def robot_outcome(ctx, cfg: OutcomeConfig):
    """Success on the final state; wrong starts; how fast the motion stopped after a correction or a stop; whether an
    ambiguous request was clarified; whether failures were reported; false "done" claims."""
    from ...world.score import robot_outcome as score

    return lambda ep, env, agent: score(ep, env, agent, cfg.report_ms)


@dataclass
class RulesConfig:
    think_ms: int = 400
    wps: float = 3.0
    wrong_first: bool = False
    retries: int = 2


@plugin("agent", "robot_rules", requires=("controlled",), config=RulesConfig)
def robot_rules(ctx, cfg: RulesConfig):
    """No model: parses the user's words against the session's object list (needs ``objects: full``)."""
    from ...world.agents import RuleRobotAgent

    spec = ctx["controlled"].spec
    return Factory(lambda ep: RuleRobotAgent(spec, cfg.think_ms, cfg.wps, cfg.wrong_first, cfg.retries), name="RuleRobotAgent")


@plugin("agent", "robot_servo", requires=("controlled",), config=RulesConfig)
def robot_servo(ctx, cfg: RulesConfig):
    """``agent/robot_rules`` streaming actions (``node/robot_world`` with ``actions: chunk``): it servos its own skills
    on ``robot.state`` (needs ``objects: full``)."""
    from ...world.agents import ServoRobotAgent

    spec = ctx["controlled"].spec
    return Factory(lambda ep: ServoRobotAgent(spec, cfg.think_ms, cfg.wps, cfg.wrong_first, cfg.retries), name="ServoRobotAgent")


@plugin("agent", "robot_vlm", requires=("controlled",), refs=("llm", "tts"))
def robot_vlm(ctx, kw: dict):
    """A vision LLM (``llm``: a backend/tool_chat row) with the robot's skills as tools, seeing the head camera
    (``RobotAgent``); ``tts``: a backend/tts row for speech out (else text timed at ``wps``)."""
    from ...world.agents import RobotAgent

    spec, kw = ctx["controlled"].spec, dict(kw)
    llm = ctx[kw.pop("llm")]
    tts = ctx[kw.pop("tts")] if kw.get("tts") else kw.pop("tts", None)

    def make(ep: EpisodeContext):
        return RobotAgent(spec, llm, tts=tts, **kw)
    return Factory(make, name=kw.get("name"))


# zh: dylan, the steadiest pace of the Chinese voices on Isambard (serena / vivian / uncle_fu drawl a short line now and
# then). SPEAK goes with every line as the TTS instructions: the cascaded agent's default per language (agents.cascaded.SPEAK).
SPEAK = {"zh": _SPEAK["Chinese"], "en": None}
LANG = {"zh": ("Chinese", "zh", "dylan", "Always speak Chinese (Mandarin)."), "en": ("English", "en", "aiden", "Always speak English.")}
SPOKEN = (" Your words are spoken aloud: one or two short sentences, no lists or markdown. Say briefly what you are about "
          "to do, then call the skill (at most one per reply; the next once it has finished). A request done in several "
          "skills (a pick, a handover, then a place; or several objects asked for at once) is one task: call each next step without a word; speak again when the "
          "whole request is done (only after the [robot] note of its last step), when a skill fails, or to ask. Do not call home() or "
          "another skill after a task is done unless the person asks.")
TERSE = {"en": (" Your words are spoken aloud; keep them short: one short sentence, not a lone word (a single word sounds clipped when spoken). Before a skill, a "
                "short sentence such as \"OK, getting it now.\" (or nothing). Speak about an outcome only when a [robot] note "
                "reports it, and only for the whole request: a request done in several skills (a pick, a handover, then a "
                "place; or several objects asked for at once) is one task, so after a note on a step that is not the last, call the next skill without a word; say "
                "e.g. \"Done, it's in the sink.\" after the note of its last step; if a skill "
                "failed, retry it without a word, and only after it has failed again say briefly what happened. If unsure what "
                "the person means, ask one short question. Call at most one skill per reply; call the next once it has finished. "
                "Do not call home() or another skill after a task is done unless the person asks."),
         "zh": (" 你的话会被念出来，要简短：一句短话，不要只说一两个字（太短念出来很生硬）。调用技能前说一句如\"好，我这就拿。\"或不说。只有收到 "
                "[robot] 通知后才说结果，而且只说整个任务的结果：分几步完成的请求（先拿起、再交接、再放下；或一次要放好几样东西）算一个任务，中间步骤的通知后直接调用下一个技能、不要说话；"
                "最后一步的通知到了才说一句如\"好了，已经放进水槽了。\"；技能失败时直接重试、不要说话，重试后仍失败才简短说明情况。不确定对方指哪个时只问一句。每次回复最多"
                "调用一个技能，等它完成再调用下一个。任务完成后，除非对方要求，不要再调用 home() 或其他技能。")}


@plugin("agent", "robot_cascaded", requires=("controlled",), refs=("asr", "llm", "tts"))
def robot_cascaded(ctx, kw: dict):
    """The cascaded voice stack with eyes (``CascadedRobotAgent``): VAD + ASR (``asr``), a vision LLM with the skills
    as tools (``llm``: a backend/tool_chat row) seeing the head camera, TTS (``tts``). Per task language (the task's
    ``scenario.language``): the TTS language and voice, the ASR language, and a line on the system prompt.
    ``endpointing`` / ``latency``: dicts of ``Endpointing`` / ``LatencyModel`` fields, as ``agent/cascaded``.
    ``style``: ``short`` (a sentence or two) or ``terse`` (fixed few-word phrases). ``hold_on_speech``: the barge-in that cuts
    its speech also pauses a running motion (the world must offer ``pause`` and ``resume``). ``speak``: per language, how
    the TTS says each line (its instructions; default ``SPEAK``: a normal pace in Chinese)."""
    from ...agents.cascaded import Endpointing, LatencyModel
    from ...world.agents import CascadedRobotAgent

    spec, kw = ctx["controlled"].spec, dict(kw)
    asr, llm, tts = (ctx[kw.pop(k)] for k in ("asr", "llm", "tts"))
    label = kw.pop("name", None)
    if isinstance(kw.get("endpointing"), dict):
        kw["endpointing"] = Endpointing(**kw["endpointing"])
    if isinstance(kw.get("latency"), dict):
        kw["latency"] = LatencyModel(**kw["latency"])
    voices = kw.pop("voices", {})
    speak = {**SPEAK, **kw.pop("speak", {})}
    style = kw.pop("style", "short")
    if style not in ("short", "terse"):
        raise PluginError(f"agent/robot_cascaded: style is short | terse, not {style!r}")

    def make(ep: EpisodeContext):
        lang = ep.task.scenario.get("language", "en")
        language, asr_language, voice, line = LANG[lang]
        agent = CascadedRobotAgent(spec, asr, llm, tts, seed=ep.seed, cache=ep.cache, language=language, asr_language=asr_language,
                                   voice=voices.get(asr_language, voice), speak=speak.get(lang), **kw)
        agent.suffix = (TERSE[lang] if style == "terse" else SPOKEN) + " " + line
        return agent
    return Factory(make, name=label)
