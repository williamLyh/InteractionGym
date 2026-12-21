"""Any computer-use (CUA) environment as a full-duplex voice task, plug and play.

An adapter (``cua.adapter.CUAEnv``) exposes a CUA benchmark's screen, actions, tasks and — the one requirement — a
checker that judges the current state against any config of a task. From that, the same code for every adapter
builds the call:

- ``cua.spoken.make_task``: what the caller says (the benchmark's instruction; a misspoken value; a held-back value;
  several tasks asked one at a time) and which variants their eyes watch for;
- ``cua.backend.CUABackend`` / ``tool_world``: the environment's actions as the agent's tools, its picture on the
  shared screen (``video.SCREEN``), the checker's verdicts as each frame's view;
- ``cua.caller.CUACaller`` (eyes ``ScreenEyes``: the screen as a person sees it, or ``CheckEyes``: the checker's verdicts): the caller, who notices what the world shows wrong and says so,
  cutting in if need be;
- ``cua.score.evaluate``: the checker on the end state against what the caller meant, and how the call went.

Adapters: ``cua.adapters.toy`` (a pure-Python phone, for tests and as the template), ``androidworld``, ``osworld``, ``atari``, ``overcooked``, ``tyrian``,
``workarena``; others register with ``cua.register`` or the entry point group ``interaction_gym.cua``.
Notes: docs/notes/CUA_DUPLEX.md.
"""

from .adapter import CUAEnv, Obs, Slot, TaskSpec, auto_slots, get, names, register
from .backend import CUABackend, backend_state, tool_world
from .caller import CheckEyes, CUACaller, CUASource, RuleCaller, ScreenEyes
from .score import VERIFIER, evaluate, summary
from .remote import RemoteEnv
from .script import ReactiveAgent, ScriptedAgent
from .spoken import CUES, make_task

__all__ = ["CUAEnv", "Obs", "Slot", "TaskSpec", "auto_slots", "get", "names", "register", "CUABackend", "backend_state", "tool_world",
           "CheckEyes", "ScreenEyes", "CUACaller", "CUASource", "RuleCaller", "ScriptedAgent", "ReactiveAgent", "RemoteEnv", "VERIFIER", "evaluate", "summary", "CUES", "make_task"]
