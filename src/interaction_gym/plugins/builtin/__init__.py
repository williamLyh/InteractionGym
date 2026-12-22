"""The built-in plugins: thin wrappers that register the existing classes under plugin names. Importing this package
registers them all (the registry does it on first use)."""

from . import agents, anydive, backends, behaviours, cobrowse, cua, drivers, fdb_baseline, kernel, replay, reports, roles, scorers, sinks, sop, sources, tasks, tau, tools, world  # noqa: F401
