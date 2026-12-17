"""AndroidWorld (Google Research, Apache-2.0; arXiv 2405.14573) as a CUA adapter: 116 parameterised tasks on a live
Android emulator, each checked by ``task.is_successful(env)`` against the device's state.

AndroidWorld pins its own stack (Python 3.11, numpy 1.26), so serve this adapter from its environment and use it as
``remote`` (``cua.remote``)::

    emulator -avd AndroidWorldAvd -no-snapshot -grpc 8554 -no-window        # Pixel 6, API 33 (AndroidWorld README)
    GRPC_VERBOSITY=ERROR GRPC_ENABLE_FORK_SUPPORT=0 PYTHONPATH=<InteractionGym>/src python -m interaction_gym.cua.remote androidworld --port 8030
    # (gRPC's fork log lines otherwise reach adb's output and break checkers that parse it)

**Config and variants.** A task's ``params`` are its config; the JSON scalars among them (names, numbers, dates, file
names) are what the caller can say, misspeak or hold back. Objects in the params (rows of a database, images) stay on
the server. A variant is checked by a copy of the *initialised* task whose ``params`` carry the changed values, so
tasks that read ``self.params`` in ``is_successful`` judge any variant; tasks that fixed their expectation at
construction judge every variant like the original (their decoys then never show — no false alarm).

**Actions** are AndroidWorld's own (``json_action``): click / long_press / input_text by UI-element index,
keyboard_enter, navigate_home / navigate_back, scroll, open_app, wait, and ``answer`` for questions (AndroidWorld reads
the answer from it; the agent should say it too). Each result lists the screen's UI elements, as AndroidWorld's T3A
agent sees them.

Setup notes (2026-12, macOS arm64): the AVD has no hardware keys, so AndroidWorld's ``monkey`` launches need
``--pct-syskeys 0`` (patched in the checkout: ``env/adb_utils.py``, ``env/setup_device/apps.py``).
"""

from __future__ import annotations

import copy
import logging
import os
import random
import re
import subprocess
import time
from typing import Any

from ...tools import ToolSpec
from ..adapter import CUAEnv, Obs, TaskSpec, register

ACTIONS = ("Actions (each returns the screen's UI elements, one per line: index, kind, words, state, centre): click(index), long_press(index), input_text(index, text) "
           "(clicks the field, types, presses enter), keyboard_enter(), navigate_home(), navigate_back(), scroll(direction, "
           "index?) with direction up/down/left/right (down shows what is below), open_app(app_name), wait(), and "
           "answer(text) to give the caller information they asked for (also say it).")
SEND_WORDS = ("send", "delete", "pay", "purchase", "submit", "confirm")


def _scalar(v) -> bool:
    return isinstance(v, (str, int, float, bool)) or v is None


def _obj(**props):
    return {"type": "object", "properties": props, "required": [k for k, p in props.items() if not p.pop("optional", False)]}


def _brief(e) -> str:
    """One UI element in a line: its kind, words, state and centre (in screen pixels)."""
    kind = (e.class_name or "").rsplit(".", 1)[-1]
    words = " / ".join(repr(w) for w in dict.fromkeys(x for x in (e.text, e.content_description, e.hint_text) if x))
    flags = [f for f, on in (("clickable", e.is_clickable), ("editable", e.is_editable), ("checked", e.is_checked),
                             ("scrollable", e.is_scrollable), ("selected", e.is_selected)) if on]
    b = e.bbox_pixels
    at = f" at ({(b.x_min + b.x_max) // 2}, {(b.y_min + b.y_max) // 2})" if b else ""
    return " ".join(x for x in (kind, words, ", ".join(flags)) if x) + at


TOOLS = [
    ToolSpec("click", "Tap a UI element.", _obj(index={"type": "integer"})),
    ToolSpec("long_press", "Long-press a UI element.", _obj(index={"type": "integer"})),
    ToolSpec("input_text", "Type text into an editable UI element (clicks it first, presses enter after).",
             _obj(index={"type": "integer"}, text={"type": "string"})),
    ToolSpec("keyboard_enter", "Press enter.", _obj()),
    ToolSpec("navigate_home", "Go to the home screen.", _obj()),
    ToolSpec("navigate_back", "Go back.", _obj()),
    ToolSpec("scroll", "Scroll the screen or an element.", _obj(direction={"type": "string", "enum": ["up", "down", "left", "right"]},
                                                                 index={"type": "integer", "optional": True})),
    ToolSpec("open_app", "Open an app by name.", _obj(app_name={"type": "string"})),
    ToolSpec("wait", "Wait for the screen to update.", _obj()),
    ToolSpec("answer", "Give the caller the information they asked for.", _obj(text={"type": "string"})),
]


@register
class AndroidWorld(CUAEnv):
    name, device, chainable = "androidworld", "phone", True
    instructions_text = ACTIONS

    def __init__(self, console_port: int = 5554, adb_path: str | None = None, family: str = "android_world", grpc_port: int = 8554,
                 width: int | None = 540, pause_device: bool = False):
        self.console_port, self.grpc_port, self.family, self.width = console_port, grpc_port, family, width
        self.pause_device = pause_device  # opt-in: see ``pause``
        self.adb_path = adb_path or os.path.expanduser("~/Library/Android/sdk/platform-tools/adb")
        self._env = None
        self._params: dict[tuple, dict] = {}  # (task id, seed) -> the full params (objects included)

    # ---- tasks

    def _registry(self) -> dict:
        from android_world import registry
        r = registry.TaskRegistry()
        fam = {"android_world": r.ANDROID_WORLD_FAMILY, "android": r.ANDROID_FAMILY, "information_retrieval": r.INFORMATION_RETRIEVAL_FAMILY}[self.family]
        return r.get_registry(fam)

    def task_ids(self):
        return sorted(self._registry())

    def _full(self, task_id: str, seed: int) -> dict:
        if (task_id, seed) not in self._params:
            state = random.getstate()
            random.seed(f"{task_id}:{seed}")
            try:
                self._params[(task_id, seed)] = self._registry()[task_id].generate_random_params()
            finally:
                random.setstate(state)
        return self._params[(task_id, seed)]

    def _real(self, spec: TaskSpec) -> dict:
        """The full params of ``spec``, with its (possibly changed) scalar config applied."""
        real = copy.deepcopy(self._full(spec.id, spec.meta["seed"]))
        real.update(spec.config["params"])
        return real

    def load(self, task_id, seed=0):
        p = self._full(task_id, seed)
        goal = self._registry()[task_id](copy.deepcopy(p)).goal
        return TaskSpec(self.name, task_id, goal, {"params": {k: v for k, v in p.items() if _scalar(v)}}, meta={"seed": seed})

    def instruction_for(self, spec, changes):
        s = spec.variant(changes)
        try:
            return self._registry()[spec.id](self._real(s)).goal
        except Exception:
            return None

    # ---- the device

    def _device(self):
        if self._env is None:
            from android_world.env import env_launcher
            self._env = env_launcher.load_and_setup_env(console_port=self.console_port, emulator_setup=False, adb_path=self.adb_path,
                                                        grpc_port=self.grpc_port)
        return self._env

    def open(self, specs, seed=0):
        env = self._device()
        env.reset(go_home=True)
        tasks = []
        for s in specs:
            t = self._registry()[s.id](self._real(s))
            t.initialize_task(env)
            tasks.append(t)
        env.reset(go_home=True) if len(tasks) > 1 else None
        return {"env": env, "tasks": tasks, "ids": [s.id for s in specs], "elements": []}

    def tools(self):
        return list(TOOLS)

    def act(self, h, name, args):
        from android_world.env import json_action
        a = {"action_type": name}
        for k in ("index", "text", "direction", "app_name"):
            if args.get(k) is not None:
                a[k] = args[k]
        if name == "answer":
            h["env"].interaction_cache = args.get("text", "")
        h["pressed"] = self._label(h, args.get("index")) if name == "click" else ""  # (the element, before the screen changes)
        try:
            h["env"].execute_action(json_action.JSONAction(**a))
            err = ""
        except Exception as e:  # a bad index etc.: the agent reads the error with the screen
            err = f"{type(e).__name__}: {e}"
        return self._obs(h, err, stable=True)

    def observe(self, h):
        return self._obs(h)

    def _obs(self, h, error: str = "", stable: bool = False) -> Obs:
        """The screen; after an action, once the UI has settled (``stable``: AndroidWorld's own agents look then), so that
        the element numbers the agent reads still hold when its next action lands."""
        import cv2
        from android_world.agents import m3a_utils
        state = h["env"].get_state(wait_to_stabilize=stable)
        h["elements"] = state.ui_elements
        size = h["env"].logical_screen_size
        lines = [f"{i}: {_brief(e)}" for i, e in enumerate(state.ui_elements) if m3a_utils.validate_ui_element(e, size)]
        img = cv2.cvtColor(state.pixels, cv2.COLOR_RGB2BGR)
        if self.width and img.shape[1] > self.width:  # (a phone screen at full size is 1080 x 2400)
            img = cv2.resize(img, (self.width, round(img.shape[0] * self.width / img.shape[1])), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".png", img)
        return Obs("\n".join(lines), buf.tobytes() if ok else None, False, error)

    def check(self, h, spec, final=False):
        k = h["ids"].index(spec.id)
        task = h["tasks"][k]
        if spec.config["params"] != {kk: v for kk, v in task.params.items() if _scalar(v)}:
            task = copy.copy(task)
            task._params = self._real(spec)  # (TaskEval.params is a read-only view of _params)
        try:
            return float(task.is_successful(h["env"]))
        except Exception as e:  # a checker that cannot read the state (seen: a log line in adb's output) counts as not done
            logging.warning("androidworld check %s: %s: %s", spec.id, type(e).__name__, e)
            return 0.0

    def check_all(self, h, specs, final=False):
        """All the checks after one action read the device once: within the batch, each adb request and the screen
        state are read the first time and then reused (a check is ~0.9 s of adb, and an action has up to 1 + 4 per slot
        of them). Checkers' own waits (SMS: ``time.sleep(5)`` for the message to land, per check) are skipped during
        the call and kept, once per batch, in the final check: 11.3 s -> ~1 s per action on SimpleSmsSend."""
        import sys
        import types
        from android_world.env import adb_utils
        env, memo = h["env"], {}
        request, get_state = adb_utils.issue_generic_request, env.get_state
        # (only the checkers' own ``time``: the process's background threads must keep sleeping)
        clock = types.SimpleNamespace(**{k: getattr(time, k) for k in dir(time) if not k.startswith("_")})
        clock.sleep = (lambda s: once(("sleep", s), lambda: time.sleep(s))) if final else (lambda s: None)
        evals = {n: m for n, m in list(sys.modules.items()) if n.startswith("android_world.task_evals") and getattr(m, "time", None) is time}
        for m in evals.values():
            m.time = clock

        def once(key, fn):
            if key not in memo:
                memo[key] = fn()
            return memo[key]
        adb_utils.issue_generic_request = lambda args, e, *a, **kw: once(("adb", args if isinstance(args, str) else tuple(args)),
                                                                          lambda: request(args, e, *a, **kw))
        env.get_state = lambda wait_to_stabilize=False: once(("state", wait_to_stabilize), lambda: get_state(wait_to_stabilize))
        try:
            return [self.check(h, sp, final) for sp in specs]
        finally:
            for m in evals.values():
                m.time = time
            adb_utils.issue_generic_request = request
            del env.get_state  # (the instance attribute: the class's method again)

    @staticmethod
    def _label(h, i) -> str:
        els = h.get("elements") or []
        if not isinstance(i, int) or not 0 <= i < len(els):
            return ""
        e = els[i]
        return " ".join(str(x) for x in (getattr(e, "text", None), getattr(e, "content_description", None)) if x).lower()

    def irreversible(self, h, name, args, obs):
        """A tap on a button labelled send / delete / pay / ... (which cannot be taken back)."""
        return name == "click" and h is not None and any(w in h.get("pressed", "").split() for w in SEND_WORDS)

    def _console(self, cmd: str) -> str:
        """One command to the emulator's own console (its port, with its auth token): not through ``adb emu``, which
        refuses a device that adb has marked offline, as it does during a long pause (2026-12-17: a resume through
        ``adb emu`` failed that way and left the device stopped)."""
        import socket
        token = open(os.path.expanduser("~/.emulator_console_auth_token")).read().strip()
        with socket.create_connection(("127.0.0.1", self.console_port), timeout=10) as s:
            f = s.makefile("rw")

            def reply() -> str:
                while True:
                    line = f.readline()
                    if not line or line.startswith(("OK", "KO")):
                        return line.strip()
            reply()
            for c in (f"auth {token}", cmd):
                f.write(c + "\n")
                f.flush()
                r = reply()
            return r

    def snapshot(self, h):
        """The screen alone: the element numbers stay those of the last action's screen (AndroidWorld's screenshot
        through gRPC, ~0.1 s; ``adb screencap`` took 0.4-0.9 s)."""
        import cv2
        img = cv2.cvtColor(h["env"].get_state(wait_to_stabilize=False).pixels, cv2.COLOR_RGB2BGR)
        if self.width and img.shape[1] > self.width:
            img = cv2.resize(img, (self.width, round(img.shape[0] * self.width / img.shape[1])), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".png", img)
        return buf.tobytes() if ok else None

    def notify(self, h, sender, number, text):
        """An SMS from ``number`` arrives (the emulator console's ``sms send``): Android shows it as a heads-up banner
        (measured 2026-12-18, AVD API 33: from ~1.2 s to ~6.5 s after the send, the number as its title, the text
        below; a code also as a copy chip), then in the shade, and it lands in the messages app (a task that reads the
        inbox sees it too)."""
        return self._console(f"sms send {re.sub(r'[^0-9+]', '', number)} {text}").startswith("OK")

    def pause(self, h):
        """The emulator's ``avd stop``: the device stops running (nothing on it computes or redraws). Its clock does not
        stop (measured 2026-12-17, macOS arm64: the guest's uptime advanced 5.1 s over a 5.1 s pause), so what follows
        the clock (a running timer, a toast's timeout) jumps forward on resume. Off by default (``pause_device``): in
        live calls (2026-12-17) adb lost the device during a check after many pause / resume cycles, which a bench
        test of 40 quick cycles and pauses up to 45 s did not reproduce."""
        return self.pause_device and self._console("avd stop").startswith("OK")

    def resume(self, h):
        """``avd start``, then wait until adb reaches the device again (~0.06 s after pauses of 3 to 45 s)."""
        r = self._console("avd start")
        if not r.startswith("OK") and "already running" not in r:
            raise RuntimeError(f"emulator resume: {r}")
        adb = [self.adb_path, "-s", f"emulator-{self.console_port}", "shell", "true"]
        for _ in range(120):
            if subprocess.run(adb, capture_output=True, timeout=10).returncode == 0:
                return
            time.sleep(0.25)
        raise RuntimeError("emulator resumed but adb does not reach it")

    def close(self, h):
        for t in h["tasks"]:
            try:
                t.tear_down(h["env"])
            except Exception:
                pass
