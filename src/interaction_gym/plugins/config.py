"""Composition: the rows that make up a run, layered from bundles, patches and ``--set``, then resolved.

A composition is an ordered set of **rows** ``{id, plugin, config, disabled, requires}``. Layers apply in order,
each a YAML list of operations:

    - extends: core                       # bundles only: apply that bundle first
    - insert:                             # add rows (an existing id is an error: patch it instead)
        - {id: user, plugin: role/replay, config: {stream: user.speech}}
    - id: env                             # patch a row: `config` replaces the row's WHOLE config (no merging),
      config: {max_ms: 60000}             # `disabled` / `requires` replace that field; `plugin` swaps the plugin
                                          # and drops the old config (give the new one in the same patch)
    - id: viewer
      disabled: true
    - set: {user.tick_ms: 1000}           # edit just a field, as in --set
    - remove: judge                       # drop a row

``set`` (CLI: ``--set row.key.sub=value``) edits individual fields: it sets a single key inside a row's config (the value is
parsed as YAML, so ``--set env.max_ms=60000`` is an int and ``--set agent.replies='[a, b]'`` a list). String values
may reference the environment: ``"${IG_LLM_URL:-http://127.0.0.1:8000/v1}"``, and a value may be a module attribute:
``!py interaction_gym.benchmarks.fdb2:EXAMINEE_PROMPT`` (both expanded when resolving; the expanded value is what the
run records).

``resolve()`` checks every enabled row against the registry (plugin exists, config valid, requirements met),
orders rows so that requirements come first, and returns a ``Resolved`` composition whose ``dump()`` is the complete
configuration the run was built from — it goes into the trajectory's ``meta.config`` with its ``digest()``.
Whether a row's requirement is satisfied is decided by row ids and service keys (what a row's plugin ``provides``),
never by row order.
"""

from __future__ import annotations

import copy
import hashlib
import importlib
import json
import os
import re
from dataclasses import dataclass, field
from graphlib import CycleError, TopologicalSorter
from pathlib import Path
from typing import Any

import yaml

from ..envvars import getenv
from .registry import REGISTRY, Plugin, PluginError, Registry, config_refs, parse_config

BUNDLES = Path(__file__).resolve().parent.parent / "bundles"


@dataclass
class Row:
    id: str
    plugin: str
    config: dict = field(default_factory=dict)
    disabled: bool = False
    requires: tuple[str, ...] = ()
    source: str = ""  # the layer that inserted it (for messages)

    def as_dict(self) -> dict:
        d: dict[str, Any] = {"id": self.id, "plugin": self.plugin}
        if self.config:
            d["config"] = _plain(self.config)
        if self.disabled:
            d["disabled"] = True
        if self.requires:
            d["requires"] = list(self.requires)
        return d


def _plain(value):
    """A config value as plain data for the dump: a resolved ``!py`` object becomes its fields (a dataclass) or its repr."""
    import dataclasses

    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {"!py": f"{type(value).__module__}:{type(value).__name__}", **_plain(dataclasses.asdict(value))}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


class PyRef:
    """``!py package.module:NAME`` in a config: the named attribute of a module (a prompt constant, a table), resolved
    when the composition is resolved — no expressions, no calls. The resolved value is what the run records."""

    def __init__(self, path: str):
        self.path = path

    def resolve(self, where: str):
        if ":" not in self.path:
            raise PluginError(f"{where}: !py takes 'package.module:NAME', got {self.path!r}")
        mod, attr = self.path.split(":", 1)
        try:
            return getattr(importlib.import_module(mod), attr)
        except (ImportError, AttributeError) as e:
            raise PluginError(f"{where}: !py {self.path}: {e}") from None


class _Loader(yaml.SafeLoader):
    pass


_Loader.add_constructor("!py", lambda loader, node: PyRef(loader.construct_scalar(node)))


def load_yaml(text: str):
    return yaml.load(text, Loader=_Loader)  # noqa: S506 — SafeLoader plus the !py tag


def _ops(text_or_ops, source: str) -> list:
    ops = load_yaml(text_or_ops) if isinstance(text_or_ops, str) else text_or_ops
    if ops is None:
        return []
    if not isinstance(ops, list):
        raise PluginError(f"{source}: a layer is a YAML list of operations, got {type(ops).__name__}")
    return ops


class Composition:
    def __init__(self):
        self.rows: dict[str, Row] = {}
        self.layers: list[str] = []

    # ---------------------------------------------------------------- building

    @classmethod
    def bundle(cls, name: str, search: tuple[Path, ...] = (BUNDLES,), *, variant: str | None = None) -> "Composition":
        """A composition from a bundle: a built-in name (``core``, ``minimal``, ...) or a path to a YAML file."""
        c = cls()
        c.extend(name, search, variant=variant)
        return c

    def extend(self, name: str, search: tuple[Path, ...] = (BUNDLES,), _seen: tuple[str, ...] = (), *,
               variant: str | None = None) -> None:
        path = Path(name)
        if not path.suffix or not path.exists():
            found = [d / f"{name}.yml" for d in search if (d / f"{name}.yml").exists()]
            if not found:
                known = sorted(p.stem for d in search for p in d.glob("*.yml"))
                raise PluginError(f"no bundle {name!r}; built-in bundles: {', '.join(known)}")
            path = found[0]
        key = str(path.resolve())
        if key in _seen:
            raise PluginError(f"bundle {name} extends itself: {' -> '.join(_seen + (key,))}")
        # A file may group several complete bundles. Select before resolving
        # references so an offline run needs no credentials or simulator.
        raw = load_yaml(path.read_text())
        layer = path.stem if path.parent in search else str(path)
        if isinstance(raw, dict) and "default" in raw:
            choice = variant or "default"
            if choice not in raw:
                raise PluginError(f"{path}: unknown variant {choice!r}, choose from {', '.join(map(str, raw))}")
            raw = raw[choice]
            layer += f"#{choice}"
        elif variant is not None:
            raise PluginError(f"{path}: this bundle has no named variants")
        ops = _ops(raw, str(path))
        if ops and isinstance(ops[0], dict) and "extends" in ops[0]:
            base = ops.pop(0)["extends"]
            self.extend(base, search + (path.parent,), _seen + (key,))
        self.apply(ops, layer)

    def apply(self, ops, source: str) -> None:
        """Apply one layer of operations (a YAML string, or the parsed list)."""
        self.layers.append(source)
        for op in _ops(ops, source):
            if not isinstance(op, dict):
                raise PluginError(f"{source}: each operation is a mapping, got {op!r}")
            if "extends" in op:
                raise PluginError(f"{source}: 'extends' is allowed only as the first operation of a bundle")
            if "insert" in op:
                for r in op["insert"] or []:
                    self._insert(r, source)
            elif "set" in op:
                if len(op) != 1 or not isinstance(op["set"], dict):
                    raise PluginError(f"{source}: set takes a mapping of row.key to value")
                for key, value in op["set"].items():
                    self._set_field(key, value, source)
            elif "remove" in op:
                if op["remove"] not in self.rows:
                    raise PluginError(f"{source}: cannot remove unknown row {op['remove']!r}")
                del self.rows[op["remove"]]
            elif "id" in op:
                self._patch(op, source)
            else:
                raise PluginError(f"{source}: an operation is insert / set / remove / a row patch (with id), got {sorted(op)}")

    def _insert(self, r: dict, source: str) -> None:
        if not isinstance(r, dict) or "id" not in r or "plugin" not in r:
            raise PluginError(f"{source}: an inserted row needs id and plugin, got {r!r}")
        if r["id"] in self.rows:
            raise PluginError(f"{source}: row {r['id']!r} already exists (from {self.rows[r['id']].source}); patch it by id instead of inserting")
        extra = set(r) - {"id", "plugin", "config", "disabled", "requires"}
        if extra:
            raise PluginError(f"{source}: row {r['id']!r} has unknown fields {sorted(extra)}")
        self.rows[r["id"]] = Row(r["id"], r["plugin"], copy.deepcopy(dict(r.get("config") or {})), bool(r.get("disabled", False)),
                                 tuple(r.get("requires") or ()), source)

    def _patch(self, op: dict, source: str) -> None:
        row = self.rows.get(op["id"])
        if row is None:
            raise PluginError(f"{source}: cannot patch unknown row {op['id']!r}; rows: {', '.join(self.rows) or '(none)'}")
        extra = set(op) - {"id", "plugin", "config", "disabled", "requires"}
        if extra:
            raise PluginError(f"{source}: patch of {op['id']!r} has unknown fields {sorted(extra)}")
        if "plugin" in op:
            row.plugin = op["plugin"]
            row.config = {}  # another plugin, another config: the old one would not fit
        if "config" in op:
            row.config = copy.deepcopy(dict(op["config"] or {}))
        if "disabled" in op:
            row.disabled = bool(op["disabled"])
        if "requires" in op:
            row.requires = tuple(op["requires"] or ())

    def set(self, assignment: str) -> None:
        """``row.key[.sub]=value``: set one key inside a row's config (value parsed as YAML)."""
        if "=" not in assignment:
            raise PluginError(f"--set takes row.key=value, got {assignment!r}")
        path, text = assignment.split("=", 1)
        self._set_field(path, load_yaml(text), "--set")
        self.layers.append(f"--set {assignment}")

    def _set_field(self, path: str, value: Any, source: str) -> None:
        parts = path.split(".") if isinstance(path, str) else []
        if len(parts) < 2 or not all(parts):
            raise PluginError(f"{source} takes row.key=value, got {path!r}")
        row = self.rows.get(parts[0])
        if row is None:
            raise PluginError(f"{source}: unknown row {parts[0]!r}; rows: {', '.join(self.rows) or '(none)'}")
        if parts[1] == "disabled" and len(parts) == 2:
            row.disabled = bool(value)
        else:
            d = row.config
            for k in parts[1:-1]:
                d = d.setdefault(k, {})
                if not isinstance(d, dict):
                    raise PluginError(f"{source}: {'.'.join(parts[:-1])} is not a mapping")
            d[parts[-1]] = copy.deepcopy(value)

    # ---------------------------------------------------------------- resolving

    def resolve(self, registry: Registry = REGISTRY) -> "Resolved":
        rows = [copy.deepcopy(r) for r in self.rows.values() if not r.disabled]
        for r in rows:
            r.config = expand_env(r.config, f"row {r.id!r}")
        plugins: dict[str, Plugin] = {}
        configs: dict[str, Any] = {}
        provides: dict[str, str] = {}  # service key -> row id
        for r in rows:
            try:
                plugins[r.id] = p = registry.get(r.plugin)
            except PluginError as e:
                raise PluginError(f"row {r.id!r} ({r.source}): {e}") from None
            configs[r.id] = parse_config(p, r.config, f"row {r.id!r} ({r.source})")
            provides[r.id] = r.id
            provides[p.key] = r.id
            if p.provides:
                if p.provides in provides and provides[p.provides] != r.id:
                    raise PluginError(f"rows {provides[p.provides]!r} and {r.id!r} both provide {p.provides!r}; disable one")
                provides[p.provides] = r.id
        deps: dict[str, set[str]] = {}
        for r in rows:
            p = plugins[r.id]
            needs = [(need, None) for need in tuple(p.requires) + tuple(r.requires)]
            for path, value in config_refs(p, r.config):
                if value in p.refs[path]:
                    continue
                if value not in provides:
                    allowed = f" or one of {', '.join(p.refs[path])}" if p.refs[path] else ""
                    raise PluginError(f"row {r.id!r}: {path} names {value!r}, which is not the id of an enabled row{allowed}")
                needs.append((value, path))
            deps[r.id] = set()
            for need, path in needs:
                if need not in provides:
                    raise PluginError(f"row {r.id!r} requires {need!r}: no enabled row has that id or provides that service")
                if provides[need] != r.id:
                    deps[r.id].add(provides[need])
        try:
            order = list(TopologicalSorter(deps).static_order())
        except CycleError as e:
            raise PluginError(f"rows require each other in a cycle: {e.args[1]}") from None
        by_id = {r.id: r for r in rows}
        # the dependency order decides only what must come first; among independent rows the layer order is kept
        rank = {rid: i for i, rid in enumerate(by_id)}
        ordered = sorted(by_id.values(), key=lambda r: (_depth(r.id, deps), rank[r.id]))
        assert [r.id for r in ordered] and set(order) == set(by_id)
        return Resolved(ordered, plugins, configs, provides, tuple(self.layers), rank)


_ENV = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-((?:[^${}]|\$(?!\{))*))?\}")  # innermost first: a default may hold another reference


def expand_env(value, where: str):
    """``${NAME}`` / ``${NAME:-default}`` inside string config values, from the environment (``IG_*`` names also
    accept the deprecated ``DIG_*``, see envvars), and ``!py module:NAME`` references. A name that is not set and
    has no default is an error. The expanded value is what the run records, so a trajectory says which server it
    used and which prompt it sent."""
    if isinstance(value, PyRef):
        return value.resolve(where)
    if isinstance(value, str):
        def sub(m):
            name, default = m.group(1), m.group(2)
            v = getenv(name, default) if name.startswith(("IG_", "DIG_")) else os.environ.get(name, default)
            if v is None:
                raise PluginError(f"{where}: ${{{name}}} is not set and has no default")
            return v
        whole = bool(_ENV.fullmatch(value)) or (value.startswith("${") and value.endswith("}") and value.count("${") == value.count("}"))
        out, prev = value, None
        while out != prev:  # nested defaults: ${IG_JUDGE_URL:-${IG_LLM_URL:-http://...}} expands from the inside
            prev, out = out, _ENV.sub(sub, out)
        return load_yaml(out) if out != value and whole else out  # a whole-value reference keeps its type
    if isinstance(value, dict):
        return {k: expand_env(v, where) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_env(v, where) for v in value]
    return value


def _depth(rid: str, deps: dict[str, set[str]], _seen=()) -> int:
    return 0 if not deps[rid] else 1 + max(_depth(d, deps, _seen + (rid,)) for d in deps[rid])


@dataclass
class Resolved:
    rows: list[Row]  # enabled rows, requirements first (the build order)
    plugins: dict[str, Plugin]
    configs: dict[str, Any]
    provides: dict[str, str]  # service key / row id / plugin key -> row id
    layers: tuple[str, ...] = ()
    rank: dict[str, int] = field(default_factory=dict)  # row id -> position in the layers (the order rows were written)

    def in_layer_order(self) -> list[Row]:
        """The rows as the layers wrote them. This order is part of the configuration: the kernel seeds nodes in
        the order they are given, so it must survive a dump and a reload."""
        return sorted(self.rows, key=lambda r: self.rank.get(r.id, 0))

    def dump(self) -> str:
        """The complete configuration as YAML (one insert of the resolved rows, in layer order): what
        ``--dump-config`` prints and what a run records."""
        return yaml.safe_dump([{"insert": [r.as_dict() for r in self.in_layer_order()]}], sort_keys=False, allow_unicode=True, width=120)

    def digest(self) -> str:
        return hashlib.sha256(json.dumps([r.as_dict() for r in self.in_layer_order()], sort_keys=True, default=str).encode()).hexdigest()[:12]

    def meta(self) -> dict:
        """What the trajectory records: the rows, their digest and the layers they came from."""
        return {"digest": self.digest(), "layers": list(self.layers), "rows": [r.as_dict() for r in self.in_layer_order()]}
