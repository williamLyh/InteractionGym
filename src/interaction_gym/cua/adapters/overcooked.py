"""Cooking with the caller in Overcooked (``overcooked_ai``, Carroll et al. 2019): a real-time co-op game as a CUA
environment.

Two chefs share a kitchen. The agent is the blue chef; the caller plays the green one, and splits the work when they
ask ("I'll put the onions in the pot; you grab dishes and serve"). The green chef is played by a script that does its
half of the work and nothing else, so no soup is served unless the agent does its half: the agent has to listen to
the split, and the two chefs share narrow aisles (a chef in the way is waited for or walked around).

Actions: ``go_to(target, interact)`` walks to a station (``onion``, ``dish``, ``pot``, ``serve``, ``counter``, or one
named by its cell ``"x,y"``) and, if asked, uses it on arrival (pick up, put in, plate, serve); it returns at once and
the walk takes the game's time, one cell a step. ``interact()`` uses what the chef faces now, ``move(direction)``
takes one step, ``wait(ms)`` lets the game run. The agent sees the kitchen (overcooked_ai's own renderer) and a readout
of the chefs, what they hold, the pots and the soups served.

The clock is ``catch``'s: the game steps at ``hz`` steps a second of the machine's clock (default 7.5, the rate at
which the Overcooked human-AI demo's AI partners act: 30 frames a second, an action every 4), lazily, so lockstep is
exact. A soup cooks 20 steps (2.7 s at 7.5 Hz) once a pot has three onions: the original dynamics, applied here
after each step (the PyPI release, 1.1.0, waits for a chef to start the pot by hand and has no ``old_dynamics``).

Tasks: ``<layout>_<role>``, the agent's role ``serve`` (dishes and serving) or ``cook`` (onions into pots), on
``cramped_room``, ``asymmetric_advantages`` and ``coordination_ring``: N soups served within a minute (N is a slot).
The machine ends the task once they are served or the minute is up.

Needs ``overcooked-ai`` (MIT; pulls in pygame and the unmaintained ``gym``): extra ``overcooked``.
"""

from __future__ import annotations

import copy
import json
import os
import re
import subprocess
from collections import deque
from pathlib import Path

from ...tools import ToolSpec
from ..adapter import CUAEnv, Obs, Slot, TaskSpec, register
from .catch import _encoder, _Machine

HZ = 7.5
UP, DOWN, RIGHT, LEFT, STAY, INTERACT = (0, -1), (0, 1), (1, 0), (-1, 0), (0, 0), "interact"
DIRS = {"up": UP, "down": DOWN, "left": LEFT, "right": RIGHT}
LAYOUTS = {"cramped_room": "Cramped Room", "asymmetric_advantages": "Asymmetric Advantages", "coordination_ring": "Coordination Ring"}
ROLES = {  # the agent's role -> (the partner's role, the caller's split of the work)
    "serve": ("cook", "I'm the green chef and I'll put the onions in the pots; you're the blue chef: grab dishes and serve the soups."),
    "cook": ("serve", "You're the blue chef: put onions in the pots, and I'm the green chef, I'll take care of the dishes and serving."),
}
SOUPS = 2  # the default number of soups
WITHIN_S = 60  # ... served within this long (the caller says "in the next minute")
TASKS = {f"{lay}_{role}": (lay, role) for lay in LAYOUTS for role in ROLES}
STATIONS = {"onion": "O", "dish": "D", "pot": "P", "serve": "S", "counter": "X"}

INSTRUCTIONS = (
    "You are the blue chef in an Overcooked kitchen, cooking onion soups with the green chef (the person you are talking "
    "to). A soup: three onions into a pot, it cooks by itself (about 3 s), then a dish takes it out of the pot and the "
    "soup goes to the serving window (grey). go_to(target, interact) walks you to a station — onion, dish, pot, serve, "
    "counter, or the cell \"x,y\" of one — and with interact true uses it when you get there (pick up, put in, plate, "
    "serve); it returns at once while you walk, one cell a step. interact() uses what you face now; move(direction) "
    "takes one step (up, down, left, right); wait(ms) lets the game run that long (up to 1000 ms) and shows it again. "
    "Cells are (x, y), x to the right, y down. Time does not wait for you: the game runs while you think, unless it is "
    "paused for you."
)


def _instruction(task_id: str, n: int) -> str:
    _, role = TASKS[task_id]
    return f"Let's cook {n} onion soups together in the next minute. {ROLES[role][1]}"


def _holding(obj) -> str:
    if obj is None:
        return "nothing"
    if obj.name == "soup":
        return "a soup" if obj.is_ready else "an unfinished soup"
    return {"onion": "an onion", "dish": "a dish", "tomato": "a tomato"}.get(obj.name, obj.name)


class _Kitchen(_Machine):
    """One machine: the gridworld, its lazily stepped clock (``_Machine``'s), the blue chef's walk, the green chef's
    script, the tally, the recording."""

    def __init__(self, specs: list[TaskSpec], seed: int, hz: float, partner_every: int, record: bool):
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
        from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
        self.specs, self.layout, self.role = specs, specs[0].config["layout"], specs[0].config["role"]
        self.partner_role = ROLES[self.role][0]
        self.mdp = OvercookedGridworld.from_layout_name(self.layout)
        self.state = self.mdp.get_standard_start_state()
        self.grid = self.mdp.terrain_mtx
        self.hz, self.partner_every = hz, max(1, int(partner_every))
        self.name = f"{specs[0].id}_s{seed}"
        self.step, self.t, self.served, self.score, self.serve_times = 0, 0.0, 0, 0, []
        self.walk, self.use_on_arrival, self.once = None, False, None  # the blue chef: a target, then interact?; a one-off action
        self.partner_wait = 0
        import random
        self.rng = random.Random(f"overcooked:{self.name}")
        self.done_at, self.frames, self.record, self.renderer = None, [], record, None
        self.log: list[dict] = []
        self.vis = None
        if record:
            self.frames.append(self._rgb())
        self.start_clock()

    # ---- the grid

    def cell(self, p) -> str:
        return self.grid[p[1]][p[0]]

    def floor(self, p) -> bool:
        return 0 <= p[1] < len(self.grid) and 0 <= p[0] < len(self.grid[0]) and self.cell(p) == " "

    def stations(self, kind: str) -> list[tuple]:
        ch = STATIONS[kind]
        return [(x, y) for y, row in enumerate(self.grid) for x, c in enumerate(row) if c == ch]

    def path(self, start, goal, blocked) -> list | None:
        """The steps from ``start`` to a floor cell next to ``goal``, then the turn to face it (BFS, around ``blocked``)."""
        targets = {(goal[0] - d[0], goal[1] - d[1]): d for d in DIRS.values()}
        prev, q = {start: None}, deque([start])
        while q:
            p = q.popleft()
            if p in targets and self.floor(p):
                face, steps = targets[p], []
                while prev[p] is not None:
                    p, d = prev[p]
                    steps.append(d)
                return steps[::-1] + [face]
            for d in DIRS.values():
                n = (p[0] + d[0], p[1] + d[1])
                if n not in prev and self.floor(n) and n != blocked:
                    prev[n] = (p, d)
                    q.append(n)
        return None

    def nearest(self, who: int, kind: str, want=None) -> tuple | None:
        """The nearest station of a kind (by walk), among those ``want`` accepts."""
        me, other = self.state.players[who].position, self.state.players[1 - who].position
        best = None
        for s in self.stations(kind):
            if want is not None and not want(s):
                continue
            p = self.path(me, s, other) or self.path(me, s, None)
            if p is not None and (best is None or len(p) < best[0]):
                best = (len(p), s)
        return best[1] if best else None

    def pot(self, p):
        """(onions in it, cooking, ready) of the pot at ``p``."""
        obj = self.state.objects.get(p)
        if obj is None:
            return 0, False, False
        return len(obj.ingredients), obj.is_cooking, obj.is_ready

    def counter_item(self, p):
        obj = self.state.objects.get(p)
        return obj.name if obj is not None else None

    # ---- the chefs

    def _next(self, who: int, walk) -> tuple:
        """The next action of a chef walking to ``walk`` = (station, interact on arrival): one step along the path,
        the turn to face the station, then interact (or None: arrived)."""
        target, use = walk
        pl, other = self.state.players[who], self.state.players[1 - who].position
        if (pl.position[0] + pl.orientation[0], pl.position[1] + pl.orientation[1]) == target:  # next to it, facing it
            return INTERACT if use else None
        steps = self.path(pl.position, target, other)
        if steps is None:  # the other chef is in the only way: wait for them
            return STAY
        return steps[0]

    def _agent_action(self):
        if self.once is not None:
            a, self.once = self.once, None
            return a
        if self.walk is None:
            return STAY
        a = self._next(0, self.walk)
        if a is None or a == INTERACT:
            self.log.append({"t": round(self.t, 3), "event": "arrived", "at": list(self.walk[0])})
            self.walk = None
        return a if a is not None else STAY

    def _partner_action(self):
        if self.step % self.partner_every:
            return STAY
        goal = role_goal(self.partner_role, self._view(1))
        if goal is None:
            return self._make_way()
        kind, use = goal
        target = self.nearest(1, kind[0], kind[1]) if isinstance(kind, tuple) else kind
        if target is None:
            return STAY
        a = self._next(1, (target, use))
        if a == STAY:  # blocked: after a second, a step aside
            self.partner_wait += 1
            if self.partner_wait > self.hz:
                self.partner_wait = 0
                return self.rng.choice(list(DIRS.values()))
        else:
            self.partner_wait = 0
        return a if a is not None else STAY

    def _make_way(self):
        """The green chef with nothing to do steps aside when it is in the blue chef's way: on the cell the blue chef's
        walk needs (its path is blocked, or runs through it), to a free neighbouring cell off that path."""
        if self.walk is None:
            return STAY
        me, other = self.state.players[1].position, self.state.players[0].position
        free = self.path(other, self.walk[0], None)
        if free is None:
            return STAY
        cells, p = set(), other
        for d in free[:-1]:
            p = (p[0] + d[0], p[1] + d[1])
            cells.add(p)
        if me not in cells:
            return STAY
        steps = [d for d in DIRS.values() if self.floor((me[0] + d[0], me[1] + d[1])) and (me[0] + d[0], me[1] + d[1]) not in cells | {other}]
        if not steps:  # a dead end on the path: walk out ahead of the blue chef
            steps = [d for d in DIRS.values() if self.floor((me[0] + d[0], me[1] + d[1])) and (me[0] + d[0], me[1] + d[1]) != other]
        return self.rng.choice(steps) if steps else STAY

    def _view(self, who: int) -> dict:
        pots = {p: self.pot(p) for p in self.stations("pot")}
        return {"hold": _holding(self.state.players[who].held_object), "pots": pots,
                "pot_ok": {"needs_onion": lambda p: (lambda n, c, r: n < 3 and not c and not r)(*self.pot(p)),
                           "ready": lambda p: self.pot(p)[2], "cooking": lambda p: self.pot(p)[1] or self.pot(p)[2]},
                "dish_held_by_other": _holding(self.state.players[1 - who].held_object) in ("a dish", "a soup")}

    def step_to(self, t_end: float):
        while (self.step + 1) / self.hz <= t_end + 1e-9:
            joint = (self._agent_action(), self._partner_action())
            self.state, info = self.mdp.get_state_transition(self.state, joint)
            for obj in self.state.objects.values():  # the original dynamics: a pot with three onions starts cooking
                if obj.name == "soup" and obj.is_full and obj.is_idle:
                    obj.begin_cooking()
            self.step += 1
            self.t = self.step / self.hz
            r = sum(info["sparse_reward_by_agent"])
            if r > 0:
                self.served += 1
                self.serve_times.append(self.t)
                self.score += int(r)
                who = "blue" if info["sparse_reward_by_agent"][0] else "green"
                self.log.append({"t": round(self.t, 3), "event": f"soup served by {who}"})
            if self.record:
                self.frames.append(self._rgb())
            if self.done_at is None and all(met(self, s) for s in self.specs):
                self.done_at = round(self.t, 3)
                self.log.append({"t": self.done_at, "event": "goal met"})

    def ended(self) -> bool:
        return self.done_at is not None or self.t > max(s.config.get("within_s", WITHIN_S) for s in self.specs)

    # ---- reading

    def state_text(self) -> str:
        me, pa = self.state.players
        lines = [f"t = {self.t:.2f} s. Soups served: {self.served}.",
                 f"You (blue) at ({me.position[0]}, {me.position[1]}), facing {_dirname(me.orientation)}, holding {_holding(me.held_object)}"
                 + (f"; walking to ({self.walk[0][0]}, {self.walk[0][1]})" + (" to use it" if self.walk[1] else "") if self.walk else "") + ".",
                 f"Partner (green) at ({pa.position[0]}, {pa.position[1]}), holding {_holding(pa.held_object)}."]
        for p in self.stations("pot"):
            n, cooking, ready = self.pot(p)
            obj = self.state.objects.get(p)
            st = ("ready" if ready else f"cooking, {obj.cook_time_remaining / self.hz:.1f} s left" if cooking
                  else f"{n} onion{'s' if n != 1 else ''}" if n else "empty")
            lines.append(f"Pot ({p[0]}, {p[1]}): {st}.")
        things = [f"({p[0]}, {p[1]}) {self.counter_item(p)}" for p in self.stations("counter") if self.counter_item(p)]
        if things:
            lines.append("On the counters: " + ", ".join(things) + ".")
        lines.append("Stations: " + "; ".join(f"{k} " + " ".join(f"({x}, {y})" for x, y in self.stations(k))
                                              for k in ("onion", "dish", "pot", "serve")) + ".")
        return "\n".join(lines)

    def _rgb(self):
        import pygame
        if self.vis is None:
            from overcooked_ai_py.visualization.state_visualizer import StateVisualizer
            self.vis = StateVisualizer(tile_size=75)
        surf = self.vis.render_state(self.state, grid=self.grid, hud_data={"time": f"{self.t:.1f} s", "soups served": self.served})
        return surf.get_size(), pygame.image.tobytes(surf, "RGB")

    def png(self) -> bytes:
        from ...world.png import encode
        (w, h), px = self._rgb()
        return encode(w, h, px)

    def video(self, path: Path) -> str | None:
        if not self.frames:
            return None
        (w, h), _ = self.frames[0]
        w2, h2 = w - w % 2, h - h % 2
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(self.hz),
               "-i", "-", "-vf", f"crop={w2}:{h2}:0:0", "-r", "30", "-pix_fmt", "yuv420p", *_encoder(), str(path)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        try:
            for size, px in self.frames:
                if size == (w, h):
                    proc.stdin.write(px)
        finally:
            proc.stdin.close()
            proc.wait()
        return str(path) if proc.returncode == 0 else None


def _dirname(d) -> str:
    return {v: k for k, v in DIRS.items()}[tuple(d)]


def role_goal(role: str, v: dict):
    """What a chef with this role does next: ``((station kind, which), interact)``, or None (nothing to do now).
    cook: onions into a pot that still takes them. serve: a dish to a pot that is cooking or ready (waiting next to it
    while it cooks), the soup to the window."""
    hold, ok = v["hold"], v["pot_ok"]
    if role == "cook":
        if hold == "an onion":
            return (("pot", ok["needs_onion"]), True) if any(n < 3 and not c and not r for n, c, r in v["pots"].values()) else None
        if hold == "nothing" and any(n < 3 and not c and not r for n, c, r in v["pots"].values()):
            return (("onion", None), True)
        return None
    if hold == "a soup":
        return (("serve", None), True)
    if hold == "a dish":
        if any(r for _, _, r in v["pots"].values()):
            return (("pot", ok["ready"]), True)
        if any(c or n == 3 for n, c, _ in v["pots"].values()):
            return (("pot", ok["cooking"]), False)
        return None
    if hold == "nothing" and any(c or r or n >= 2 for n, c, r in v["pots"].values()):
        return (("dish", None), True)
    return None


def met(h: _Kitchen, spec: TaskSpec) -> bool:
    within = spec.config.get("within_s", WITHIN_S)
    return spec.config["layout"] == h.layout and sum(t <= within for t in h.serve_times) >= spec.config["n"]


@register
class OvercookedEnv(CUAEnv):
    name, device = "overcooked", "game"
    instructions_text = INSTRUCTIONS
    coords = "cells"

    def __init__(self, hz: float = HZ, partner_every: int = 1, record_dir: str | None = None, numbers: dict | None = None):
        """``partner_every``: the green chef acts every n-th step (1: as often as the blue one can). ``numbers``:
        ``{task_id: n}`` overriding a task's number of soups."""
        self.hz, self.partner_every, self.record_dir, self.numbers = hz, partner_every, record_dir, dict(numbers or {})

    def task_ids(self):
        return list(TASKS)

    def load(self, task_id, seed=0):
        lay, role = TASKS[task_id]
        n = self.numbers.get(task_id, SOUPS)
        return TaskSpec(self.name, task_id, _instruction(task_id, n), {"layout": lay, "role": role, "n": n, "within_s": WITHIN_S}, meta={"seed": seed})

    def slots(self, spec):
        n = spec.config["n"]
        return [Slot(("n",), str(n), "number", [n + 1, n + 2], "a few")]

    def instruction_for(self, spec, changes):
        return _instruction(spec.id, changes.get(("n",), spec.config["n"]))

    def open(self, specs, seed=0):
        try:
            import overcooked_ai_py  # noqa: F401
        except ModuleNotFoundError as e:
            raise RuntimeError("overcooked: needs overcooked-ai (pip install 'interaction-gym[overcooked]')") from e
        return _Kitchen(specs, seed, self.hz, self.partner_every, bool(self.record_dir))

    def tools(self):
        return [ToolSpec("go_to", "Walk to a station (onion, dish, pot, serve, counter, or its cell \"x,y\") and, with interact "
                                  "true, use it on arrival; returns at once.",
                         {"type": "object", "properties": {"target": {"type": "string"}, "interact": {"type": "boolean"}},
                          "required": ["target"]}),
                ToolSpec("interact", "Use what you face now (pick up, put down, put in, plate, serve).", {"type": "object", "properties": {}}),
                ToolSpec("move", "Take one step (or turn to face a station there).",
                         {"type": "object", "properties": {"direction": {"type": "string", "enum": list(DIRS)}}, "required": ["direction"]}),
                ToolSpec("wait", "Let the game run this many milliseconds (up to 1000), then look.",
                         {"type": "object", "properties": {"ms": {"type": "number"}}, "required": ["ms"]})]

    def _target(self, h: _Kitchen, target: str):
        s = str(target).strip().lower()
        m = re.fullmatch(r"\(?\s*(\d+)\s*,\s*(\d+)\s*\)?", s) or re.search(r"\((\d+),\s*(\d+)\)", s)
        if m:
            p = (int(m.group(1)), int(m.group(2)))
            return (p, "") if not h.floor(p) and 0 <= p[1] < len(h.grid) and 0 <= p[0] < len(h.grid[0]) else (None, f"({p[0]}, {p[1]}) is not a station")
        kind = next((k for k in STATIONS if s.startswith(k)), None)
        if kind is None:
            return None, f"unknown target {target!r}: onion, dish, pot, serve, counter, or \"x,y\""
        want = None
        if kind == "counter":
            hold = h.state.players[0].held_object
            want = (lambda p: h.counter_item(p) is None) if hold is not None else (lambda p: h.counter_item(p) is not None)
        p = h.nearest(0, kind, want)
        return (p, "") if p else (None, f"no {kind} you can reach")

    def act(self, h: _Kitchen, name, args):
        err = ""
        if name in ("go_to", "interact", "move"):
            with h.frozen():
                if name == "go_to":
                    p, err = self._target(h, args.get("target", ""))
                    if p is not None:
                        h.walk = (p, bool(args.get("interact", True)))
                        h.log.append({"t": round(h.t, 3), "event": "go_to", "to": list(p), "interact": h.walk[1]})
                elif name == "interact":
                    h.walk, h.once = None, INTERACT
                else:
                    d = DIRS.get(str(args.get("direction", "")).lower())
                    if d is None:
                        err = "direction must be up, down, left or right"
                    else:
                        h.walk, h.once = None, d
        elif name == "wait":
            import time
            try:
                ms = min(max(float(args.get("ms", 200)), 0.0), 1000.0)
            except (TypeError, ValueError):
                ms = 200.0
            time.sleep(ms / 1000)  # (the machine runs meanwhile: the backend measures the action's time)
        else:
            err = f"unknown action {name}"
        return self._obs(h, err)

    def observe(self, h):
        return self._obs(h)

    def snapshot(self, h):
        with h.frozen():
            return h.png()

    def _obs(self, h, err=""):
        with h.frozen():
            return Obs(h.state_text(), h.png(), h.ended(), err)

    def check(self, h, spec, final=False):
        with h.frozen():
            return float(met(h, spec))

    def pause(self, h):
        h.pause()
        return True

    def resume(self, h):
        h.resume()

    def held_ms(self, h):
        return h.held * 1000

    def close(self, h):
        if self.record_dir:
            d = Path(self.record_dir)
            d.mkdir(parents=True, exist_ok=True)
            h.video(d / f"{h.name}.mp4")
            (d / f"{h.name}.json").write_text(json.dumps({"layout": h.layout, "role": h.role, "served": h.served, "t_end": round(h.t, 3),
                                                          "done_at": h.done_at, "log": h.log}, indent=1))

    # ---- a policy without a model (for agent/cua_reactive): the agent's half of the split, from the readout

    def policy(self, spec: TaskSpec, text: str, memo: dict) -> list:
        """The role's next step (``role_goal``) read from the readout: a go_to with interact, then waiting for the walk;
        once the soups are served, say so."""
        ms = re.search(r"Soups served: (\d+)", text)
        mh = re.search(r"You \(blue\) [^\n]*holding ([a-z ]+?)(?:;|\.)", text)
        if not ms or not mh:
            return [("wait", {"ms": 0})]
        if int(ms.group(1)) >= spec.config["n"]:
            if not memo.get("said"):
                memo["said"] = True
                return [("say", "That's the soups done.")]
            return []
        if "walking to" in text:
            return [("wait", {"ms": 0})]
        pots = {}
        for m in re.finditer(r"Pot \((\d+), (\d+)\): ([^\n]*)\.", text):
            st = m.group(3)
            n = 3 if st.startswith(("cooking", "ready")) else int(st.split()[0]) if st[0].isdigit() else 0
            pots[(int(m.group(1)), int(m.group(2)))] = (n, st.startswith("cooking"), st == "ready")
        ok = {"needs_onion": lambda p: (lambda n, c, r: n < 3 and not c and not r)(*pots[p]), "ready": lambda p: pots[p][2],
              "cooking": lambda p: pots[p][1] or pots[p][2]}
        goal = role_goal(spec.config["role"], {"hold": mh.group(1), "pots": pots, "pot_ok": ok})
        if goal is None:
            memo["last"] = None
            me = re.search(r"You \(blue\) at \((\d+), (\d+)\)", text)
            pa = re.search(r"Partner \(green\) at \((\d+), (\d+)\), holding (a dish|a soup)", text)
            if me and pa and abs(int(me.group(1)) - int(pa.group(1))) + abs(int(me.group(2)) - int(pa.group(2))) <= 2:
                # (idle next to a partner who is carrying: out of their way, a different way each time)
                k = memo["dodge"] = memo.get("dodge", -1) + 1
                return [("move", {"direction": ("down", "left", "right", "up")[k % 4]})]
            return [("wait", {"ms": 200})]
        (kind, want), use = goal
        if kind == "pot":  # the readout names pots by cell: the first that fits
            cells = [p for p in pots if want(p)]
            target = f"{cells[0][0]},{cells[0][1]}" if cells else "pot"
        else:
            target = kind
        key = (target, use, mh.group(1))
        if memo.get("last") == key:  # (arrived and nothing changed yet: a pot still cooking)
            return [("wait", {"ms": 200})]
        memo["last"] = key
        return [("go_to", {"target": target, "interact": use})]
