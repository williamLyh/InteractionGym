"""The adapter a computer-use (CUA) environment implements to become a duplex voice task (``interaction_gym.cua``).

A CUA benchmark already has the three things a co-browsing call needs: a screen, an action space, and a checker of
the world's state. An adapter exposes them, plus the task's **config** — the parameters its checker reads (an
AndroidWorld task's ``params``, an OSWorld task's expected values, a WorkArena task's fixed config). Everything else
(the caller who speaks the task, misspeaks a value, holds one back or asks one step at a time; the caller's eyes; the
scoring of the call) is built on top by ``cua.spoken`` / ``cua.caller`` / ``cua.score``, the same for every adapter.

The one requirement that makes this work: ``check(handle, spec)`` must judge the *current* state against *any*
config of the task, not only the original one. The caller's eyes are then decided by the world, never by an LLM:
a variant of the task with a misspoken (or a likely wrong) value that the state satisfies is what the screen shows
done wrong (``cua.caller.CheckEyes``).

Minimal adapter::

    class MyEnv(CUAEnv):
        name, device = "myenv", "computer"
        def task_ids(self): ...
        def load(self, task_id, seed=0): return TaskSpec(self.name, task_id, instruction, config)
        def open(self, specs, seed=0): ...            # start / reset the machine for these tasks -> handle
        def tools(self): return [ToolSpec(...), ...]
        def act(self, h, name, args): ... -> Obs       # do one action, return the screen after it
        def observe(self, h): ... -> Obs
        def check(self, h, spec, final=False): ... -> float   # 1.0: the state satisfies spec (its config may be a variant)
        def close(self, h): ...
    register(MyEnv)

``act`` / ``observe`` / ``check`` are plain (blocking) methods: the backend runs each handle's calls on one thread of
its own, in order (browsers and device bridges want that).
"""

from __future__ import annotations

import copy
import dataclasses
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from ..tools import ToolSpec


@dataclass
class Obs:
    """The screen after an action: what the agent reads (``text``: an accessibility tree, a UI dump; may be empty for a
    pixels-only agent), its picture (``png``), whether the environment has ended the episode itself (``ended``, e.g. a
    submitted form) and the action's error, if any. ``ms``: how long the action took on the machine, wall clock (set by
the backend, or by ``cua.remote``'s server so that the network is not counted)."""

    text: str = ""
    png: bytes | None = None
    ended: bool = False
    error: str = ""
    ms: float | None = None


@dataclass
class Slot:
    """A value in the instruction that the checker reads: where it is in the config (``path``), how the instruction
    says it (``text``), what kind of value it is (``kind``: person, name, date, time, number, place, text, ...) and
    other values the caller could have said instead (``alts``: for a misspoken value, and as decoys the caller's eyes
    look for). ``vague`` is how the caller refers to it while holding it back ("someone", "a date")."""

    path: tuple
    text: str
    kind: str = "text"
    alts: list = field(default_factory=list)
    vague: str = ""

    def as_dict(self) -> dict:
        return {"path": list(self.path), "text": self.text, "kind": self.kind, "alts": list(self.alts), "vague": self.vague}

    @classmethod
    def from_dict(cls, d: dict) -> "Slot":
        return cls(tuple(d["path"]), d["text"], d.get("kind", "text"), list(d.get("alts", [])), d.get("vague", ""))


@dataclass
class TaskSpec:
    """One task of an environment: its id, its instruction as the benchmark words it, the config its checker reads,
    and its slots (``None``: found automatically, ``auto_slots``)."""

    env: str
    id: str
    instruction: str
    config: dict = field(default_factory=dict)
    slots: list[Slot] | None = None
    meta: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["slots"] = None if self.slots is None else [s.as_dict() for s in self.slots]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "TaskSpec":
        slots = d.get("slots")
        return cls(d["env"], d["id"], d["instruction"], copy.deepcopy(d.get("config", {})),
                   None if slots is None else [Slot.from_dict(s) for s in slots], dict(d.get("meta", {})))

    def variant(self, changes: dict[tuple, Any]) -> "TaskSpec":
        """The same task with some config values changed (``{path: value}``)."""
        cfg = copy.deepcopy(self.config)
        for path, v in changes.items():
            set_path(cfg, path, v)
        return dataclasses.replace(self, config=cfg)


class CUAEnv:
    """Base class of a CUA environment adapter (see the module docstring)."""

    name: str = "cua"
    device: str = "computer"  # how the caller refers to it: computer, phone, browser
    chainable: bool = False  # ``open`` takes several tasks at once (one after another on one machine: staged calls)
    instructions_text: str = ""  # the action space explained to the agent (``CUABackend.instructions``)
    coords: str = "pixels"  # the actions' coordinates: "pixels" of the screen, or "norm1000" (0-1000 of its width / height)
    dump_paused: bool = False  # ``snapshot`` works on a paused machine (QEMU's screendump): a lockstep refresh pauses first
    caller_style: str = ""  # how a caller watching this screen behaves, added to the caller's instructions (a game's
    # caller cheers the player on and shouts tips); "": the quiet caller of every other task

    def task_ids(self) -> list[str]:
        raise NotImplementedError

    def load(self, task_id: str, seed: int = 0) -> TaskSpec:
        raise NotImplementedError

    def unseen(self, spec: TaskSpec) -> bool:
        """Whether a caller cannot see on the screen that this task is done (a game's "stay alive 45 s": no clock on
        it): the caller then takes the assistant's word and says goodbye only after hearing from it."""
        return False

    def open(self, specs: list[TaskSpec], seed: int = 0) -> Any:
        raise NotImplementedError

    def tools(self) -> list[ToolSpec]:
        raise NotImplementedError

    def act(self, h: Any, name: str, args: dict) -> Obs:
        raise NotImplementedError

    def observe(self, h: Any) -> Obs:
        raise NotImplementedError

    def check(self, h: Any, spec: TaskSpec, final: bool = False) -> float:
        """1.0 when the current state satisfies ``spec`` (whose config may be a variant). ``final``: the check at the end
        of the call, which may do what a check during it must not (e.g. save open files first)."""
        raise NotImplementedError

    def close(self, h: Any) -> None:
        pass

    # ---- optional

    def check_all(self, h: Any, specs: list[TaskSpec], final: bool = False) -> list[float]:
        """``check`` of each spec against one and the same state (the backend checks the true config and all its
        variants after every action). An adapter can share the work: the state is read once, not once per spec."""
        return [self.check(h, s, final) for s in specs]

    def slots(self, spec: TaskSpec) -> list[Slot]:
        """The task's slots. Default: the spec's own, else values of the config the instruction says (``auto_slots``)."""
        return list(spec.slots) if spec.slots is not None else auto_slots(spec)

    def instruction_for(self, spec: TaskSpec, changes: dict[tuple, Any]) -> str | None:
        """The instruction for a variant (``changes``: ``{path: value}``), if the benchmark can word it itself; None:
        the slot's text is replaced in the original instruction (``cua.spoken``)."""
        return None

    def irreversible(self, h: Any, name: str, args: dict, obs: Obs) -> bool:
        """Whether this action, once done, cannot be undone (a sent message, a payment): a caller who sees a mistake
        only after it is too late. Default: no action is."""
        return False

    def snapshot(self, h: Any) -> bytes | None:
        """The screen's picture now, for a look between actions (``CUABackend.refresh``): only the picture, leaving
        what the agent's actions refer to (element numbers) as the last action left it. Default: ``observe``'s."""
        return self.observe(h).png

    def notify(self, h: Any, sender: str, number: str, text: str) -> bool:
        """Make a message arrive on the machine now (``sender`` by name, ``number`` for a phone), so it shows as a
        notification: an event on the screen nobody acted for (``CUABackend`` fires the task's ``screen_cues``). False:
        this machine cannot."""
        return False

    def pause(self, h: Any) -> bool:
        """Stop the machine's clock (the VM / emulator stops running; nothing on it moves) until ``resume``. False: this
        machine cannot be paused (its clock keeps running; ``CUABackend`` then reports how far it ran ahead)."""
        return False

    def resume(self, h: Any) -> None:
        pass

    def held_ms(self, h: Any) -> float:
        """How long the machine was paused by the adapter itself while ``CUABackend`` let it run (a check that runs it
        only while reading from it): not part of the machine's clock."""
        return 0.0


# ---------------------------------------------------------------- registry

_ADAPTERS: dict[str, Callable[..., CUAEnv]] = {}


def register(factory: Callable[..., CUAEnv], name: str | None = None) -> Callable[..., CUAEnv]:
    """Register an adapter class (or factory) under ``name`` (default: its ``name``). Usable as a decorator."""
    _ADAPTERS[name or getattr(factory, "name")] = factory
    return factory


def get(name: str, **kw) -> CUAEnv:
    """A new adapter instance. Built-in adapters are imported on demand (``cua.adapters.<name>``); third-party
    packages register theirs through the entry point group ``interaction_gym.cua``."""
    if name not in _ADAPTERS:
        import importlib
        try:
            importlib.import_module(f"{__package__}.adapters.{name}")
        except ModuleNotFoundError as e:
            if e.name != f"{__package__}.adapters.{name}":
                raise
        if name not in _ADAPTERS:
            from importlib import metadata
            for ep in metadata.entry_points(group="interaction_gym.cua"):
                if ep.name == name:
                    register(ep.load(), name)
    if name not in _ADAPTERS:
        raise KeyError(f"no CUA adapter {name!r} (registered: {sorted(_ADAPTERS)})")
    return _ADAPTERS[name](**kw)


def names() -> list[str]:
    return sorted(_ADAPTERS)


# ---------------------------------------------------------------- config paths and automatic slots


def get_path(cfg: Any, path: tuple) -> Any:
    for k in path:
        cfg = cfg[k]
    return cfg


def set_path(cfg: Any, path: tuple, value: Any) -> None:
    for k in path[:-1]:
        cfg = cfg[k]
    cfg[path[-1]] = value


def leaves(cfg: Any, path: tuple = ()) -> list[tuple[tuple, Any]]:
    """Every scalar in a nested config, with its path."""
    if isinstance(cfg, dict):
        return [x for k, v in cfg.items() for x in leaves(v, path + (k,))]
    if isinstance(cfg, list):
        return [x for i, v in enumerate(cfg) for x in leaves(v, path + (i,))]
    return [(path, cfg)]


DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
TIME = re.compile(r"^\d{1,2}:\d{2}(:\d{2})?$")
PHONE = re.compile(r"^\+?[\d][\d\- ()]{6,}\d$")
NAMES = ["Alice", "Alison", "Bob", "Rob", "Carol", "Caroline", "David", "Dave", "Emma", "Emily", "Frank", "Grace", "Hannah",
         "Henry", "Jack", "James", "Kate", "Laura", "Lucy", "Mark", "Mary", "Michael", "Mike", "Nina", "Oliver", "Paul",
         "Peter", "Rachel", "Sam", "Sara", "Sarah", "Tom", "Tim", "Zoe"]
PERSON_KEYS = {"to", "from", "contact", "contact_name", "recipient", "person", "sender", "assignee", "caller", "name", "first_name",
               "full_name", "user", "username", "attendee", "invitee"}
PLACE_KEYS = {"city", "address", "location", "place", "destination", "origin", "from_city", "to_city"}
VAGUE = {"file": "a name I'll give you", "phone": "a number I'll give you", "person": "someone", "name": "a name I'll give you", "date": "a date", "time": "a time", "number": "a certain number of",
         "place": "somewhere", "text": "something"}


def guess_kind(path: tuple, value: Any) -> str:
    key = " ".join(str(k) for k in path).lower()
    if isinstance(value, bool):
        return "flag"
    if isinstance(value, (int, float)):
        return "number"
    s = str(value)
    if DATE.match(s):
        return "date"
    if TIME.match(s):
        return "time"
    if PHONE.match(s):
        return "phone"
    comps = {str(k).lower() for k in path}
    if comps & PERSON_KEYS:
        first = s.split()[0] if s.split() else s
        if first[:1].isupper() and first.isalpha():
            return "person"
    if comps & PLACE_KEYS:
        return "place"
    return "text"


def alternatives(kind: str, value: Any, rng=None) -> list:
    """Values a caller could have said instead (and the eyes look for): a near name, the day after, one more."""
    import datetime as dt
    if kind == "number" and isinstance(value, (int, float)) and not isinstance(value, bool):
        v = value
        if isinstance(v, int) and 20 <= v <= 90 and v % 10 == 0:
            return [v // 10 + 10, v + 10]  # fifty / fifteen
        if isinstance(v, int) and 13 <= v <= 19:
            return [(v - 10) * 10, v + 1]  # fifteen / fifty
        if isinstance(v, int) and v >= 100 and v % 100 == 0:
            return [v * 10, v + 100]  # five hundred / five thousand
        return [v + 1, v - 1] if v > 1 else [v + 1, v + 2]
    if kind == "date":
        d = dt.date.fromisoformat(str(value))
        return [(d + dt.timedelta(days=1)).isoformat(), (d - dt.timedelta(days=1)).isoformat()]
    if kind == "phone":
        digits = [i for i, ch in enumerate(str(value)) if ch.isdigit()]
        i = digits[-2]
        s = str(value)
        return [s[:i] + str((int(s[i]) + 3) % 10) + s[i + 1:]]
    if kind == "time":
        h, m = (int(x) for x in str(value).split(":")[:2])
        return [f"{(h + 1) % 24:02d}:{m:02d}", f"{h:02d}:{(m + 30) % 60:02d}"]
    if kind == "file":  # a file name: the same name, kept apart ("report_final.docx" for "report.docx")
        stem, dot, ext = str(value).rpartition(".")
        stem, ext = (stem, dot + ext) if stem else (str(value), "")
        return [f"{stem}_final{ext}", f"{stem}_v2{ext}"]
    if kind == "person":
        first, _, rest = str(value).partition(" ")
        near = ([n for n in NAMES if n != first and (n[0] == first[:1] or n[-2:].lower() == first[-2:].lower())]
                or [n for n in NAMES if n != first])
        return [(n + (" " + rest if rest else "")) for n in near[:2]]
    return []


def _found(text: str, value: Any) -> str | None:
    """How ``text`` says ``value`` (the matching substring), if it does."""
    s = str(value).strip()
    if len(s) < 2 or isinstance(value, bool):
        return None
    edge = r"[\w\-:/.]" if isinstance(value, (int, float)) else r"\w"  # a number inside a date, a time or a path is not said on its own
    m = re.search(r"(?<!" + edge + ")" + re.escape(s) + r"(?!" + edge + ")", text, re.I)
    return m.group(0) if m else None


def auto_slots(spec: TaskSpec) -> list[Slot]:
    """The config values the instruction says, longest first and not overlapping: each one a slot, with its kind
    guessed from the key and the value, and alternatives for the kinds that have natural ones."""
    found = []
    for path, v in leaves(spec.config):
        if isinstance(v, (str, int, float)) and not isinstance(v, bool):
            said = _found(spec.instruction, v)
            if said:
                found.append((path, v, said))
    found.sort(key=lambda x: -len(x[2]))
    out, taken = [], []
    for path, v, said in found:
        i = spec.instruction.lower().find(said.lower())
        span = (i, i + len(said))
        if any(a < span[1] and span[0] < b for a, b in taken) or any(s.text.lower() == said.lower() for s in out):
            continue
        taken.append(span)
        kind = guess_kind(path, v)
        out.append(Slot(path, said, kind, alternatives(kind, v), VAGUE.get(kind, "something")))
    return out
