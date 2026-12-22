"""Optional AnyDive robot benchmarks. The SDK is loaded only when the benchmark is used."""

from dataclasses import dataclass

from ...integrations.anydive import AnyDiveWorld, PoseReplay, tasks
from ..registry import PluginError, plugin
from .agents import Factory


@dataclass
class TaskConfig:
    benchmark: str
    split: str = "smoke"
    ids: list[str] | None = None


@plugin("task", "anydive", config=TaskConfig)
def benchmark_tasks(ctx, cfg):
    """AnyDive native LIBERO or RoboDojo split. See docs/ANYDIVE.md for the checkout and simulator setup."""
    if cfg.benchmark not in ("libero", "robodojo"):
        raise PluginError("Expected libero or robodojo")
    try:
        available = tasks(cfg.benchmark, cfg.split)
        if cfg.ids is None:
            return available
        selected = {t.id: t for t in available}
        missing = set(cfg.ids) - selected.keys()
        if missing or not cfg.ids:
            raise PluginError(f"task/anydive: expected task IDs in {cfg.split}, unknown: {sorted(missing)}")
        return [selected[i] for i in cfg.ids]
    except ImportError as e:
        raise PluginError(f"Add the AnyDive checkout to PYTHONPATH and install its controller dependencies "
                          f"(docs/ANYDIVE.md): {e}") from e


@dataclass
class WorldConfig:
    backend: str
    work_dir: str | None = None
    bridge_url: str | None = None
    streaming: bool = False  # expose stop() at native chunk boundaries


@plugin("node", "anydive", config=WorldConfig)
def world(ctx, cfg):
    """Paused macroscopic moves with native state, goal, cameras and success. One simulator per episode."""
    return AnyDiveWorld(cfg.backend, cfg.work_dir, cfg.bridge_url, cfg.streaming)


@dataclass
class ReplayConfig:
    actions: list | None = None


@plugin("agent", "pose_replay", requires=("controlled",), config=ReplayConfig)
def replay(ctx, cfg):
    """Replay nested pose deltas, waiting for each completion. The default is one small simulator probe."""
    return Factory(lambda ep: PoseReplay(cfg.actions))


@plugin("scorer", "anydive")
def outcome(ctx, kw):
    """Native success, completed moves and controller steps. Distinguish a stopped probe from a native failure."""
    def score(ep, env, agent):
        state = next(env.sim.states[k] for k, node in env.nodes.items() if isinstance(node, AnyDiveWorld))
        done = state["hung_up"] is not None
        reason = "error" if env.error else "truncated" if env.truncated else "idle"
        return dict(success=state["success"] if done else None, done=done, reason=state["reason"] or reason,
                    moves=state["moves"], steps=state["steps"], t_sim=state["last_sim"])
    return score
