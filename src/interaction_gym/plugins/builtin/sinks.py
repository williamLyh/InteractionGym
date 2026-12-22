"""Sinks: where finished episodes go. Paths are relative to the run's output directory (``ig run --out``), which the
driver sets on every sink as ``sink.out`` before the first episode; with ``grouped`` (the driver's ``group_by``), each
episode goes under ``<out>/<meta.group>/`` (a benchmark's subsets)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ...traj import save
from ..registry import plugin


class Sink:
    out: Path = Path(".")
    grouped: bool = False  # set by the driver with group_by: files under <out>/<meta.group>/

    def where(self, ep: dict | None = None) -> Path:
        group = (ep or {}).get("meta", {}).get("group") if self.grouped else None
        return self.out / group if group else self.out

    def write(self, ep: dict, env, agent) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def close(self) -> None:
        pass


@dataclass
class JsonlSinkConfig:
    path: str = "episodes.jsonl"


class JsonlSink(Sink):
    def __init__(self, cfg: JsonlSinkConfig):
        self.cfg = cfg

    @property
    def path(self) -> Path:
        return self.out / self.cfg.path

    def paths(self) -> list[Path]:
        """The files of this run: one, or one per group."""
        if self.grouped:
            return sorted(p for p in self.out.glob(f"*/{self.cfg.path}")) + sorted(self.out.glob(f"*/*/{self.cfg.path}"))
        return [self.path] if self.path.exists() else []

    def done(self) -> set[str]:
        """Episode ids already in the file(s) (a resumed run skips them)."""
        out = set()
        for p in self.paths():
            out |= {json.loads(line)["meta"]["episode_id"] for line in p.read_text().splitlines() if line.strip()}
        return out

    def write(self, ep, env, agent) -> None:
        d = self.where(ep)
        d.mkdir(parents=True, exist_ok=True)
        save([ep], d / self.cfg.path, append=True)


@plugin("sink", "jsonl", config=JsonlSinkConfig)
def jsonl(ctx, cfg: JsonlSinkConfig) -> JsonlSink:
    """Appends each episode to a JSON-lines file (docs/FORMAT.md); a rerun with the same output resumes from it."""
    return JsonlSink(cfg)


@dataclass
class HtmlSinkConfig:
    path: str = "index.html"


class HtmlSink(Sink):
    def __init__(self, cfg: HtmlSinkConfig):
        self.cfg = cfg
        self.episodes: list[dict] = []

    def write(self, ep, env, agent) -> None:
        self.episodes.append(ep)

    def close(self) -> None:
        if self.episodes:
            from ...viewer import export_html

            export_html(self.episodes, self.out / self.cfg.path)


@plugin("sink", "html", config=HtmlSinkConfig)
def html(ctx, cfg: HtmlSinkConfig) -> HtmlSink:
    """Writes the viewer page of the run's episodes when the run ends."""
    return HtmlSink(cfg)


@dataclass
class RoomPlansSinkConfig:
    dir: str = "rooms"


class RoomPlansSink(Sink):
    def __init__(self, cfg: RoomPlansSinkConfig):
        self.cfg = cfg

    def write(self, ep, env, agent) -> None:
        room = ep.get("meta", {}).get("env", {}).get("acoustics")
        if not room or not room.get("plan"):
            return
        from realecho.draw import plan_svg

        d = self.where(ep) / self.cfg.dir
        d.mkdir(parents=True, exist_ok=True)
        (d / (ep["meta"]["episode_id"].replace("/", "__") + ".svg")).write_text(plan_svg(room))


@plugin("sink", "room_plans", config=RoomPlansSinkConfig)
def room_plans(ctx, cfg: RoomPlansSinkConfig) -> RoomPlansSink:
    """Draws the room of each episode that has one (``env.acoustics``) as ``<dir>/<episode id>.svg``: the plan, the
    device, the user and its path, the noise source, RT60 / DRR / C50 and the energy decay. The viewer page shows the
    same drawing in its "Room acoustics" card."""
    return RoomPlansSink(cfg)


@dataclass
class TracesSinkConfig:
    path: str = "agent_traces.jsonl"


class TracesSink(Sink):
    """The agent adapter's own trace of each episode (docs/AGENT_TRACE.md), when it has one."""

    def __init__(self, cfg: TracesSinkConfig):
        self.cfg = cfg

    def write(self, ep, env, agent) -> None:
        trace = getattr(agent, "trace", None)
        tr = trace(ep["meta"]["episode_id"]) if callable(trace) else None
        if tr:
            d = self.where(ep)
            d.mkdir(parents=True, exist_ok=True)
            save([tr], d / self.cfg.path, append=True)


@plugin("sink", "agent_traces", config=TracesSinkConfig)
def agent_traces(ctx, cfg: TracesSinkConfig) -> TracesSink:
    """Appends ``agent.trace(episode_id)`` (unit-level internals of a server adapter) to a JSON-lines file."""
    return TracesSink(cfg)


@dataclass
class PagesSinkConfig:
    title: str = "Run"
    note: str = "{meta.task.id} · {meta.duration_ms} ms"  # one line per episode on the index, fields by dotted path into the episode


def _field(ep: dict, path: str):
    cur = ep
    for part in path.split("."):
        cur = cur.get(part) if isinstance(cur, dict) else getattr(cur, part, None)
        if cur is None:
            return ""
    return cur


class PagesSink(Sink):
    """``viewer.export_run`` over the run's episodes when it ends: ``index.html`` (one row per episode with its note),
    ``env.html``, the agent trace pages; ``notes.json``."""

    def __init__(self, cfg: PagesSinkConfig):
        self.cfg, self.episodes, self.traces, self.notes = cfg, [], [], {}

    def write(self, ep, env, agent) -> None:
        eid = ep["meta"]["episode_id"]
        self.episodes.append(ep)
        trace = getattr(agent, "trace", None)
        tr = trace(eid) if callable(trace) else None
        if tr:
            self.traces.append(tr)
        import re

        self.notes[eid] = re.sub(r"\{([a-zA-Z0-9_.]+)\}", lambda m: str(_field(ep, m.group(1))), self.cfg.note) + f" · {ep['meta']['duration_ms'] / 1000:.1f}s in {ep['meta'].get('wall_s', 0):.1f}s wall"

    def close(self) -> None:
        if not self.episodes:
            return
        from ...viewer import export_run

        (self.out / "notes.json").write_text(json.dumps(self.notes, indent=1, ensure_ascii=False))
        export_run(self.episodes, self.out, self.notes, title=self.cfg.title, traces=self.traces)


@plugin("sink", "pages", config=PagesSinkConfig)
def pages(ctx, cfg: PagesSinkConfig) -> PagesSink:
    """A browsable run (``viewer.export_run``) with one note per episode, plus notes.json."""
    return PagesSink(cfg)


class StdoutSink(Sink):
    def write(self, ep, env, agent) -> None:
        print(f"== {ep['meta']['episode_id']}  reward {ep['eval']['reward']['total']}  scores {ep['eval']['scores']['total']}")
        for t in ep["turns"]:
            cut = " [cut]" if "unsaid" in t else ""
            kind = f" ({t['kind']})" if t.get("kind") else ""
            print(f"  {t['start_time']:6d}-{t['end_time']:6d} {t['role']:6s}{kind} {t['text'][:100]!r}{cut}")


@plugin("sink", "stdout")
def stdout(ctx, kw: dict) -> StdoutSink:
    """Prints each episode's turns."""
    return StdoutSink()


@dataclass
class DecisionConfig:
    clocks: dict  # {role: {start_ms, every_ms, until_ms, results?}}
    path: str = "decisions.jsonl"


@plugin("sink", "decisions", config=DecisionConfig)
def decisions(ctx, cfg):
    """Sample the shared speech timeline at role-specific ticks. Keep later calls separate from observations."""
    from ...core import Segment
    from ...tools import ToolResult
    from ...traj import role_of
    from ..registry import PluginError

    for role, clock in cfg.clocks.items():
        if not isinstance(clock, dict) or any(type(clock.get(k)) is not int for k in ("start_ms", "until_ms", "every_ms")):
            raise PluginError(f"sink/decisions: {role} needs integer start_ms, until_ms and every_ms")
        if clock["every_ms"] <= 0 or not 0 <= clock["start_ms"] < clock["until_ms"]:
            raise PluginError(f"sink/decisions: invalid interval for {role}")

    class Decisions(Sink):
        def write(self, ep, env, agent):
            ticks = [(t, role) for role, c in cfg.clocks.items()
                     for t in range(c["start_ms"], min(env.t, c["until_ms"]), c["every_ms"])]
            events = iter(f for f in env.log if isinstance(f.data, (Segment, ToolResult)))
            event = next(events, None)
            latest, results = {}, {}
            output = self.where(ep) / cfg.path
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("a") as dest:
                for t, role in sorted(ticks):
                    while event is not None and event.t <= t:
                        if isinstance(event.data, ToolResult):
                            results[event.stream] = event.data.content
                        elif event.stream.endswith(".speech"):
                            latest[role_of(event.stream)] = event.data
                        event = next(events, None)
                    clock = cfg.clocks[role]
                    end = min(t + clock["every_ms"], clock["until_ms"], env.t)
                    row = {"episode_id": ep["meta"]["episode_id"], "role": role, "t": t,
                           "heard": {speaker: seg.heard_text(t) for speaker, seg in latest.items()},
                           "result": results.get(clock.get("results")),
                           "targets": [call for turn in ep["turns"] if turn["role"] == role
                                       for call in turn.get("tool_calls", []) if t <= call["call_time"] < end]}
                    print(json.dumps(row, ensure_ascii=False), file=dest)

    return Decisions()
