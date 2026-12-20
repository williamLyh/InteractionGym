"""Atari shooters (Space Invaders, Demon Attack, Galaxian) on the Arcade Learning Environment: a real-time game as a
CUA environment.

The agent holds a joystick: ``joystick(move, fire)`` sets what is held until the next call (fire held is autofire: the
button is pressed and let go every 4 frames, as a turbo button does — a held button fires once in Phoenix-like games),
``wait(ms)`` lets the game run and shows it again. It sees the screen (the console's 160×210 picture, scaled 3× to
480×630) and, unless ``perception="none"``, a readout: score, hits, ships lost, and where the ship and the enemies are
on the picture (a tracker's reading of the pixels: the game's counterpart of an accessibility tree).

The point is the clock, as in ``catch``: the emulator runs at the console's 60 frames a second of the machine's clock
(``pause`` / ``resume``, exact: frames are stepped lazily to it), so ``CUABackend(clock="lockstep")`` runs the game
exactly as long as the episode's simulated time — in IG's ``eval`` mode a model that thinks 2 s sees 120 frames go by
with the stick held as it left it; in ``data`` mode the game is frozen while it thinks.

Tasks, per game ``<g>``: ``<g>_score`` (at least N points), ``<g>_hits`` (shoot down N enemies: N scoring hits),
``<g>_survive`` (N seconds without losing a ship). The number is a slot (misspoke works: the checker judges any N).
The machine says the task has ended (``Obs.ended``) on game over, on a ship lost in a survive task, or once the
task's goal is met.

Needs ``ale-py`` (GPL-2.0; it ships the ROMs): not a dependency of this package, install it yourself
(``pip install ale-py``). See THIRD_PARTY.md.
"""

from __future__ import annotations

import copy
import json
import re
import subprocess
import zlib
from pathlib import Path

from ...tools import ToolSpec
from ..adapter import CUAEnv, Obs, Slot, TaskSpec, register
from .catch import _encoder, _Machine

HZ = 60  # the console's frame rate (machine time)
SCALE = 3  # the picture: 160×210 scaled 3×
W, H = 160, 210
AUTOFIRE = 4  # fire held: pressed this many frames, released as many
REC_EVERY = 2  # the recording keeps every 2nd frame (30 fps)

# per game: the ship's colour and rows (it flickers in Space Invaders: the tracker reads the last two frames), the
# rows and columns where enemies fly, what the caller calls them, and (``start_f``) the frames before the first ship is
# in play (Galaxian counts it down from the reserve a second in: not a ship lost)
GAMES = {
    "space_invaders": {"title": "Space Invaders", "ship": ((50, 132, 50), 185, 195), "field": (30, 150, 0, 160),
                       "noun": "invaders"},
    "demon_attack": {"title": "Demon Attack", "ship": ((184, 70, 162), 172, 186), "field": (20, 165, 0, 160),
                     "noun": "demons"},
    "galaxian": {"title": "Galaxian", "ship": ((236, 236, 236), 168, 184), "field": (14, 165, 16, 144),
                 "noun": "aliens", "start_f": 90},
}
GOALS = {  # goal -> (instruction, default number per game)
    "score": ("Can you play {title} for me? Get me at least {n} points.",
              {"space_invaders": 150, "demon_attack": 100, "galaxian": 300}),
    "hits": ("Can you play {title} for me? Shoot down {n} {noun}.",
             {"space_invaders": 10, "demon_attack": 8, "galaxian": 8}),
    "survive": ("Can you play {title} for me? Just stay alive for {n} seconds without losing a ship.",
                {"space_invaders": 30, "demon_attack": 30, "galaxian": 30}),
}
TASKS = {f"{g}_{goal}": (g, goal) for g in GAMES for goal in GOALS}
MOVES = ("none", "left", "right", "up", "down")

INSTRUCTIONS = (
    "You play an Atari shooter with a joystick. joystick(move, fire) sets what you hold until your next call: move is "
    "one of none, left, right (up, down where the game has them), fire true or false (held fire shoots again and "
    "again); it returns at once and the game goes on with the stick held. wait(ms) lets the game run that long (up to "
    "1000 ms) and shows it again. The picture is the console's screen, 480×630; the readout gives the score, your "
    "hits, the ships you lost, and where your ship and the enemies are, in the picture's pixels. Time does not wait "
    "for you: the game runs 60 frames a second while you think, unless it is paused for you."
)


def _instruction(task_id: str, n) -> str:
    g, goal = TASKS[task_id]
    return GOALS[goal][0].format(title=GAMES[g]["title"], noun=GAMES[g]["noun"], n=n)


class _Game(_Machine):
    """One machine: the emulator, its lazily stepped clock (``_Machine``'s), the held stick, the tally, the recording."""

    def __init__(self, specs: list[TaskSpec], seed: int, record: bool):
        from ale_py import Action, ALEInterface, LoggerMode, roms
        import numpy as np
        ALEInterface.setLoggerMode(LoggerMode.Error)
        self.np, self.Action = np, Action
        self.specs, self.game = specs, specs[0].config["game"]
        self.ale = ALEInterface()
        self.ale.setInt("random_seed", int(seed))
        self.ale.setFloat("repeat_action_probability", 0.0)
        self.ale.loadROM(roms.get_rom_path(self.game))
        self.ale.reset_game()
        for _ in range(seed % 30):  # a seeded number of idle frames: the enemies start elsewhere
            self.ale.act(Action.NOOP)
        self.name = f"{specs[0].id}_s{seed}"
        self.frame, self.t = 0, 0.0
        self.move, self.fire = "none", False
        self.score, self.hits, self.lost, self.lives = 0, 0, 0, self.ale.lives()
        self.over, self.done_at = False, None
        self.screens = [self.ale.getScreenRGB().copy()] * 2
        self.frames, self.record = [], record
        self.renderer = None
        self.log: list[dict] = []
        self.start_clock()

    # ---- the emulator

    def _action(self, frame: int):
        fire = self.fire and (frame // AUTOFIRE) % 2 == 0
        m = {"none": "", "left": "LEFT", "right": "RIGHT", "up": "UP", "down": "DOWN"}[self.move]
        return getattr(self.Action, (m + ("FIRE" if fire else "")) or "NOOP")

    def step_to(self, t_end: float):
        while not self.over and (self.frame + 1) / HZ <= t_end + 1e-9:
            r = self.ale.act(self._action(self.frame))
            self.frame += 1
            self.t = self.frame / HZ
            if r > 0:
                self.score += int(r)
                self.hits += 1
            lives = self.ale.lives()
            if self.frame <= GAMES[self.game].get("start_f", 0):
                pass
            elif lives < self.lives:
                self.lost += self.lives - lives
                self.log.append({"t": round(self.t, 3), "event": "ship lost"})
            self.lives = lives
            self.screens = [self.screens[1], self.ale.getScreenRGB().copy()]
            if self.ale.game_over():
                self.over = True
                self.log.append({"t": round(self.t, 3), "event": "game over"})
            if self.record and self.frame % REC_EVERY == 0:
                self.frames.append(zlib.compress(self.screens[1].tobytes(), 1))
            if self.done_at is None and all(met(self, s) for s in self.specs):
                self.done_at = round(self.t, 3)
                self.log.append({"t": self.done_at, "event": "goal met"})

    def ended(self) -> bool:
        survive_failed = any(s.config["goal"] == "survive" for s in self.specs) and self.lost > 0
        return self.over or survive_failed or self.done_at is not None

    # ---- reading the screen

    def ship_x(self):
        col, y0, y1 = GAMES[self.game]["ship"]
        np = self.np
        m = np.zeros((y1 - y0, W), bool)
        for s in self.screens:  # (sprites flicker: either of the last two frames)
            m |= (s[y0:y1] == col).all(2)
        xs = np.where(m.any(0))[0]
        return float(xs.mean()) if len(xs) else None

    def enemies(self) -> list[tuple[float, int]]:
        """Each column of enemies (x of its centre, y of its lowest pixel), on the console's 160×210 frame."""
        np = self.np
        y0, y1, x0, x1 = GAMES[self.game]["field"]
        m = np.zeros((y1 - y0, x1 - x0), bool)
        for s in self.screens:
            m |= s[y0:y1, x0:x1].sum(2) > 0
        cols = np.where(m.sum(0) >= 2)[0]  # (a lone pixel column is a shot)
        out, run = [], []
        for c in list(cols) + [None]:
            if run and (c is None or c - run[-1] > 2):
                if len(run) >= 3:
                    ys = np.where(m[:, run].any(1))[0]
                    out.append((x0 + (run[0] + run[-1]) / 2, y0 + int(ys.max())))
                run = []
            if c is not None:
                run.append(c)
        return out

    def state_text(self, perception: str) -> str:
        stick = self.move + (", fire held" if self.fire else "")
        lines = [f"t = {self.t:.2f} s. Score {self.score}, hits {self.hits}, ships lost {self.lost} ({self.lives} left). "
                 f"Joystick: {stick}." + (" GAME OVER." if self.over else "")]
        if perception == "none":
            return lines[0]
        x = self.ship_x()
        lines.append(f"Ship at x = {x * SCALE:.0f}." if x is not None else "Ship: not on screen.")
        es = self.enemies()
        if es:
            lines.append("Enemies (x, lowest y): " + "; ".join(f"{ex * SCALE:.0f}, {ey * SCALE}" for ex, ey in es) + ".")
        else:
            lines.append("Enemies: none on screen.")
        return "\n".join(lines)

    def png(self) -> bytes:
        from ...world.png import encode
        s = self.screens[1].repeat(SCALE, 0).repeat(SCALE, 1)
        return encode(W * SCALE, H * SCALE, s.tobytes())

    def video(self, path: Path) -> str | None:
        if not self.frames:
            return None
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
               "-r", str(HZ // REC_EVERY), "-i", "-", "-vf", f"scale={W * SCALE}:{H * SCALE}:flags=neighbor",
               "-pix_fmt", "yuv420p", *_encoder(), str(path)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        try:
            for f in self.frames:
                proc.stdin.write(zlib.decompress(f))
        finally:
            proc.stdin.close()
            proc.wait()
        return str(path) if proc.returncode == 0 else None


def met(h: _Game, spec: TaskSpec) -> bool:
    cfg = spec.config
    if cfg["game"] != h.game:
        return False
    if cfg["goal"] == "score":
        return h.score >= cfg["n"]
    if cfg["goal"] == "hits":
        return h.hits >= cfg["n"]
    return h.lost == 0 and h.t >= cfg["n"]


@register
class AtariEnv(CUAEnv):
    name, device = "atari", "game"
    instructions_text = INSTRUCTIONS
    coords = "pixels"

    def __init__(self, perception: str = "state", record_dir: str | None = None, numbers: dict | None = None):
        """``numbers``: ``{task_id: n}`` overriding a task's default number."""
        self.perception, self.record_dir, self.numbers = perception, record_dir, dict(numbers or {})

    def task_ids(self):
        return list(TASKS)

    def load(self, task_id, seed=0):
        g, goal = TASKS[task_id]
        n = self.numbers.get(task_id, GOALS[goal][1][g])
        return TaskSpec(self.name, task_id, _instruction(task_id, n), {"game": g, "goal": goal, "n": n}, meta={"seed": seed})

    def slots(self, spec):
        n = spec.config["n"]
        alts = [n * 2, n + 10] if spec.config["goal"] != "hits" else [n + 5, n * 2]
        return [Slot(("n",), str(n), "number", alts, "a certain number of")]

    def instruction_for(self, spec, changes):
        return _instruction(spec.id, changes.get(("n",), spec.config["n"]))

    def open(self, specs, seed=0):
        try:
            import ale_py  # noqa: F401
        except ModuleNotFoundError as e:
            raise RuntimeError("atari: needs ale-py (GPL-2.0, not installed with this package): pip install ale-py") from e
        return _Game(specs, seed, record=bool(self.record_dir))

    def tools(self):
        return [ToolSpec("joystick", "Hold the stick this way (and fire, or not) until the next call; returns at once.",
                         {"type": "object", "properties": {"move": {"type": "string", "enum": list(MOVES)}, "fire": {"type": "boolean"}},
                          "required": ["move", "fire"]}),
                ToolSpec("wait", "Let the game run this many milliseconds (up to 1000), then look.",
                         {"type": "object", "properties": {"ms": {"type": "number"}}, "required": ["ms"]})]

    def act(self, h: _Game, name, args):
        err = ""
        if name == "joystick":
            with h.frozen():
                move = str(args.get("move", "none")).lower()
                if move not in MOVES:
                    err, move = f"move must be one of {', '.join(MOVES)}", "none"
                h.move, h.fire = move, bool(args.get("fire", False))
                h.log.append({"t": round(h.t, 3), "event": "stick", "move": h.move, "fire": h.fire})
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
            return Obs(h.state_text(self.perception), h.png(), h.ended(), err)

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
            (d / f"{h.name}.json").write_text(json.dumps({"game": h.game, "score": h.score, "hits": h.hits, "lost": h.lost,
                                                          "t_end": round(h.t, 3), "done_at": h.done_at, "log": h.log}, indent=1))
        h.ale = None

    # ---- a policy without a model (for agent/cua_reactive): aim under the nearest column of enemies, autofire

    def policy(self, spec: TaskSpec, text: str, memo: dict) -> list:
        """From the readout alone: steer under the enemy column nearest the ship (its lowest one when two are as
        near) with fire held; once the goal is met, say so and stop. In a survive task, fire only — staying under
        enemies is how a ship gets hit, so it keeps to where the enemies are not."""
        m = re.search(r"Score (\d+), hits (\d+), ships lost (\d+)", text)
        mt = re.search(r"t = ([\d.]+) s", text)
        if not m or not mt:
            return [("wait", {"ms": 0})]
        if "GAME OVER" in text:
            return []
        score, hits, lost, t = int(m.group(1)), int(m.group(2)), int(m.group(3)), float(mt.group(1))
        cfg = spec.config
        done = {"score": score >= cfg["n"], "hits": hits >= cfg["n"], "survive": lost == 0 and t >= cfg["n"]}[cfg["goal"]]
        if done or (cfg["goal"] == "survive" and lost):
            if not memo.get("said"):
                memo["said"] = True
                return [("say", "Done." if done else "Sorry, I lost a ship."), ("joystick", {"move": "none", "fire": False})]
            return []
        ms = re.search(r"Ship at x = (\d+)", text)
        es = [(float(a), int(b)) for a, b in re.findall(r"(\d+), (\d+)", text.split("Enemies (x, lowest y):")[-1])] \
            if "Enemies (x, lowest y):" in text else []
        move = "none"
        if ms and es:
            x = float(ms.group(1))
            if cfg["goal"] == "survive":  # away from the nearest column, within the screen
                ex = min(es, key=lambda e: abs(e[0] - x))[0]
                if abs(ex - x) < 45:
                    move = "left" if (ex > x and x > 90) or x > 390 else "right"
            else:
                ex = min(es, key=lambda e: (abs(e[0] - x), -e[1]))[0]
                if abs(ex - x) > 6:
                    move = "right" if ex > x else "left"
        want = (move, True)
        if memo.get("stick") == want:
            return [("wait", {"ms": 0})]  # (a look: the next round is the next chunk)
        memo["stick"] = want
        return [("joystick", {"move": move, "fire": True})]
