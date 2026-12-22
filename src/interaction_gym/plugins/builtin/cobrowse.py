"""Shared-screen calls on integrations with make_task, tool_world and evaluate."""

from dataclasses import dataclass, field

from ...integrations import browsergym, cobrowse
from ..registry import PluginError, plugin
from .roles import VOICE_REFS, _voice, turn_taking


@dataclass
class Cases:
    env: str
    cases: list  # [task or site, cue, task seed]


@plugin("task", "cobrowse", config=Cases, provides="browser_suite")
def suite(ctx, cfg):
    """Select the task builder, caller and end-state checker together."""
    if cfg.env == "openapps":
        from ...integrations import openapps as integration
        user = integration.AppUser
    elif cfg.env == "autowebworld":
        from ...integrations import autowebworld as integration
        user = integration.SiteUser
    else:
        raise PluginError(f"task/cobrowse: unknown environment {cfg.env!r}")
    if not cfg.cases or not all(isinstance(c, list) and len(c) == 3 for c in cfg.cases):
        raise PluginError("task/cobrowse: expected cases of [task, cue, seed]")
    return BrowserSuite(integration, user, cfg.cases)


@dataclass
class BrowserSuite:
    integration: object
    user: type
    cases: list

    def tasks(self):
        return [self.integration.make_task(*case) for case in self.cases]


@dataclass
class Caller:
    llm: str
    system: str
    voice: dict = field(default_factory=dict)
    timing: dict = field(default_factory=dict)
    see: bool = False


@plugin("role", "cobrowse", requires=("browser_suite",), config=Caller, refs={"llm": (), **VOICE_REFS})
def caller(ctx, cfg):
    """The caller gets the integration's screen facts and optionally the image."""
    source = cobrowse.CoSource(ctx[cfg.llm], see=cfg.see, system=cfg.system)
    return ctx["browser_suite"].user(source, voice=_voice(ctx, cfg.voice), timing=turn_taking(cfg.timing, "role/cobrowse"))


@plugin("node", "cobrowse", requires=("browser_suite",))
def world(ctx, kw):
    """Browser tools and the shared screen, using the integration's action latency."""
    return ctx["browser_suite"].integration.tool_world(**kw)


@dataclass
class Check:
    user: str = "user"
    tools: str = "tools"


@plugin("scorer", "cobrowse", config=Check, requires=("browser_suite",), refs=("user", "tools"))
def checker(ctx, cfg):
    """Score the intended state and release the browser even if its checker fails."""
    integration = ctx["browser_suite"].integration

    def score(ep, env, agent):
        try:
            result = integration.evaluate(env, env.sim.task, node=cfg.user, tools=cfg.tools)
        finally:
            browsergym.BrowserGymBackend.close(browsergym.browser_state(env, cfg.tools))
        parts = {k: float(result[k]) for k in ("reward", "as_meant", "late_correction")}
        ep["eval"]["reward"] = {"total": float(result["success"]), "parts": parts}
        ep["meta"].update(verifier=integration.VERIFIER, cobrowse=result, agent_rounds=getattr(agent, "trace", []))
        return {"success": result["success"], **parts}

    return score
