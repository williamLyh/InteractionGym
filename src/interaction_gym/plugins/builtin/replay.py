"""Plugin bindings for independent timed policies and scripted tool backends."""

from dataclasses import dataclass, field

from ...agents.replay import Call, ReplayAgent, ReplayTools
from ..registry import PluginError, plugin
from .agents import Factory
from .roles import VOICE_REFS, _voice


def _calls(rows):
    try:
        calls = [Call(**row) for row in rows]
    except (TypeError, ValueError) as exc:
        raise PluginError(f"invalid replay call: {exc}") from exc
    if any(a.t > b.t for a, b in zip(calls, calls[1:])):
        raise PluginError("replay calls must be in chronological order")
    return calls


@dataclass
class AgentConfig:
    turns: list = field(default_factory=list)
    calls: list = field(default_factory=list)
    voice: dict = field(default_factory=dict)


@plugin("agent", "replay", requires=("controlled",), config=AgentConfig, refs=VOICE_REFS)
def agent(ctx, cfg):
    """Timed assistant turns (optional absolute cut_ms) and tool calls. May drive a real or a replayed backend."""
    spec = ctx["controlled"].spec
    calls = _calls(cfg.calls)
    for row in cfg.turns:
        if not isinstance(row, dict) or type(row.get("t")) is not int or row["t"] < 0:
            raise PluginError("agent/replay: every turn needs a non-negative integer t")
        if "cut_ms" in row and (type(row["cut_ms"]) is not int or row["cut_ms"] < row["t"]):
            raise PluginError("agent/replay: cut_ms must be an absolute timestamp at or after t")
    voice = _voice(ctx, cfg.voice)
    return Factory(lambda ep: ReplayAgent(spec, ep.task, voice, cfg.turns, calls), audio_out=bool(voice.speech))


@dataclass
class ToolsConfig:
    calls: list
    schemas: dict = field(default_factory=dict)


@plugin("tool", "replay", config=ToolsConfig)
def tools(ctx, cfg):
    """Match calls in order by name and arguments, returning the configured result and latency in ms."""
    return ReplayTools(_calls(cfg.calls), cfg.schemas)
