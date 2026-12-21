"""Tyrian (OpenTyrian, the open-source port of the 1995 DOS vertical shooter): a real-time pixel-art shoot 'em up as a
CUA environment.

The game runs as a subprocess, patched to be driven one frame at a time over pipes (``patches/opentyrian-stepio``:
``STEP <frames> <keys> <screen>`` in, a JSON line of state and optionally the 320×200 screen out; nothing runs between
commands). The agent holds a stick: ``stick(move, fire)`` sets it (eight directions or none; fire held is the ship's own
auto-fire) and shows the game at once; it stays as it is until the next call; ``wait()`` leaves it and looks again. How
much game goes by between two calls is the agent's time chunk, as for every CUA assistant: ``agent/screen_tool``
stepped every ``chunk_ms`` (200 ms in ``cua_tyrian_vlm``: one decision per 200 ms of game time, the game frozen while
it thinks in data mode). (An earlier ``stick(..., ms)`` that held for a time the model chose was dropped for the fixed
chunk, 2026-12-21; with neither, a paused model changed direction every frame and the ship jittered in place.) It sees the screen scaled 2×
(640×400) and a readout: score, armor and shield, the ship, the enemy shots near it (where, and which way they go) and
the enemies, in the picture's pixels.

The clock is ``catch``'s: frames are stepped lazily to the machine clock at the game's own rate (Normal speed: the PIT
period 0x4300 × 2 per frame, 34.8 frames/s; ``config.c`` ``JE_setNewGameSpeed``), so ``CUABackend(clock="lockstep")``
is exact — in IG's eval mode a model that thinks 2 s sees 70 frames go by with the stick held; in data mode the game is
frozen while it thinks.

Tasks, on episode 1's first level in one-player arcade mode (no shop; power-ups drop in the level): ``tyrian_score``
(N points), ``tyrian_survive`` (N seconds alive with the armor above half), ``tyrian_clear`` (finish the level alive).
N is a slot. The machine ends the task on the goal met, on death, on the armor falling below half in a survive task, or
at the level's end.

Needs the patched OpenTyrian (GPL-2.0, built by you: ``patches/opentyrian-stepio/README.md``) and the freeware Tyrian
2.1 data (its licence forbids redistribution for money; we never redistribute it): ``bin=`` / ``IG_OPENTYRIAN`` and
``data=`` / ``IG_TYRIAN_DATA``.
"""

from __future__ import annotations

import json
import math
import os
import re
import select
import subprocess
import zlib
from pathlib import Path

from ...tools import ToolSpec
from ..adapter import CUAEnv, Obs, Slot, TaskSpec, register
from .catch import _encoder, _Machine

HZ = 1193182 / (0x4300 * 2)  # 34.8 frames/s: the PIT at 1.193 MHz, period 0x4300, two periods a frame (Normal speed)
W, H, SCALE = 320, 200, 2
VIEW_X0 = 24  # the playfield is drawn from x = 24 of the game's surface (backgrnd.c showNormal)
FIELD_W = 264  # the playfield's width on screen (the right of it is the HUD)
KEYS = {"up": 1, "down": 2, "left": 4, "right": 8}
MOVES = ("none", "up", "down", "left", "right", "up-left", "up-right", "down-left", "down-right")
NEAR_PX = 160  # enemy shots this close to the ship (picture px) are listed
REC_EVERY = 2  # the recording keeps every 2nd frame

GOALS = {  # goal -> (instruction, default number)
    "score": ("Can you fly this level of Tyrian for me? Get me {n} points.", 1500),
    "survive": ("Can you fly this level of Tyrian for me? Just stay alive for {n} seconds and keep your armor above half.", 45),
    "clear": ("Can you fly this level of Tyrian for me? Get through the whole level without getting shot down.", None),
}
TASKS = {f"tyrian_{g}": g for g in GOALS}

INSTRUCTIONS = (
    "You fly the ship in Tyrian, a vertical-scrolling shooter: enemies come down the screen and shoot at you. "
    "stick(move, fire) holds the stick that way until your next call; move is none, up, down, left, right, up-left, "
    "up-right, down-left or down-right; fire true or false (held fire keeps shooting). "
    "Every 200 ms you get a regular look at the game (the readout and the screen): call stick to change the stick, or "
    "reply with exactly SILENT to keep it as it is; decide one move at a time. "
    "The ship crosses the screen in about a second. Enemies "
    "come from the top: a pilot stays in the lower part of the screen, under the enemies, and moves up only to dodge "
    "or to grab a pickup. Your gun fires straight up: to hit an enemy, get under it (the same x). Flying into an enemy "
    "or its shots costs shield, then armor; the ship is lost when a hit is bigger than the armor left (at armor 0 it "
    "still flies). Pickups (power-ups) make your gun stronger; in this arcade mode a lost ship comes back with the gun "
    "one level weaker while you have spare ships (the readout counts them), and the game is over when there are none. "
    "The picture is the "
    "game's screen, 640×400; the playfield is its left 528 pixels, the right is the status panel. The readout gives the "
    "score, your armor and shield (the shield takes hits first and recharges; at armor 0 the ship is lost), your ship, "
    "the enemy shots near you with the way they are going, and the enemies, in the picture's pixels (x right, y down). "
    "Time does not wait for you: the game runs 35 frames a second while you think, unless it is paused for you. "
    "The caller is a player too and may shout tips while you fly (\"get the power-up!\", \"right, right!\", \"watch "
    "out, left!\"): they see the same screen, so follow a tip at once unless it would fly you into a shot; you need not "
    "answer it — just do it (a word back only if you cannot). For a time the caller asked for, the readout's \"flown\" "
    "counts: tell them it is done only once that has reached it, and keep flying until the call ends. Never "
    "narrate your flying (no \"sliding left\", \"dodging\", \"firing\"): the caller sees it; speak only to answer "
    "them, when the goal is reached, or when something has gone wrong (shot down)."
)
# (r11, 2026-12-21: without the "never narrate" the assistant described its moves, 48 lines in a 90 s call)

# the caller of a game: a player watching, who cheers and shouts short calls at what they see (2026-12-21)
CALLER_STYLE = (
    "This is a fast arcade game and you are a player yourself, watching the assistant fly. You talk little: a friend "
    "watching keeps quiet most of the time and calls out only what really matters, in two to five words, about what is "
    "on the screen right now: a pickup the ship could grab (\"Get the power-up!\"), a shot or an enemy about to hit "
    "(\"Watch out, left!\", \"Get down!\"), a big enemy to shoot (\"Shoot the big one!\"), or the ship wandering "
    "off (\"Right, right!\"); a rare cheer (\"Nice!\"). Say nothing ([silent]) while the ship is just flying fine, "
    "and nothing that you already said. Keep it rare: let at least eight seconds pass after your last line (the state "
    "above says how long ago that was) before the next call, so that a whole 90 s call has about five to eight of "
    "them; when unsure, stay [silent]. The assistant starts flying once you have asked: a time you asked for counts "
    "from then, and the screen shows no clock, so take the assistant's word for it: end the call only once it has told "
    "you it is done."
)
# (r8b, 2026-12-21: without a pace in the prompt the caller spoke on most 1 s ticks, 45-49 lines in a 90 s call;
# 2026-12-22: the pace is the prompt's alone, with the time since its last line in the tick's state, no gap in code)


def _instruction(goal: str, n) -> str:
    return GOALS[goal][0].format(n=n)


def _dir(vx: float, vy: float) -> str:
    if abs(vx) < 1e-6 and abs(vy) < 1e-6:
        return "still"
    ang = math.degrees(math.atan2(vy, vx)) % 360  # y down: 90 = down
    names = ["right", "down-right", "down", "down-left", "left", "up-left", "up", "up-right"]
    return names[int((ang + 22.5) // 45) % 8]


class _Game(_Machine):
    """One machine: the patched OpenTyrian process, its lazily stepped clock (``_Machine``'s), the held stick, the
    last state, the recording."""

    def __init__(self, binary: str, data: str, specs: list[TaskSpec], seed: int, difficulty: int, record: bool):
        self.specs, self.goal = specs, specs[0].config["goal"]
        r, w = os.pipe()
        env = dict(os.environ, OPENTYRIAN_STEP=str(w), OPENTYRIAN_SEED=str(seed), OPENTYRIAN_EPISODE="1",
                   OPENTYRIAN_DIFFICULTY=str(difficulty), SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy")
        cwd = Path(os.environ.get("IG_TYRIAN_HOME", "/tmp")) / f"tyrian_{os.getpid()}_{id(self)}"  # (its config / save files)
        cwd.mkdir(parents=True, exist_ok=True)
        env["XDG_CONFIG_HOME"] = str(cwd)
        self.proc = subprocess.Popen([binary, "-s", "-j", "-x", "-t", data], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL, pass_fds=(w,), env=env, cwd=cwd)
        os.close(w)
        self.fd, self.rf = r, os.fdopen(r, "rb")
        self.name = f"{specs[0].id}_s{seed}"
        self.move, self.fire = "none", False
        self.st = self._read()
        self.frame, self.t = 0, 0.0
        self.start_score = self.st["player"]["score"]
        self.armor_max = self.st["player"]["armor_max"]
        self.done_at, self.failed_at, self.hits, self.lost = None, None, 0, 0
        self.down_at = None  # shot down (game over)
        self.took_over = None  # the game time of the agent's first stick: a survive task counts from there
        self.screen = None
        self.frames, self.record, self.renderer = [], record, None
        self.log: list[dict] = []
        self.start_clock()

    # ---- the pipe

    def _read(self) -> dict:
        if not select.select([self.fd], [], [], 30)[0]:
            raise RuntimeError("tyrian: no reply from the game in 30 s")
        line = self.rf.readline()
        if not line:
            raise RuntimeError("tyrian: the game exited")
        st = json.loads(line)
        if self.__dict__.get("want_screen"):
            n = int(self.rf.readline().split()[1])
            buf = b""
            while len(buf) < n:
                buf += self.rf.read(n - len(buf))
            self.screen = buf
        return st

    def _send(self, frames: int, screen: bool) -> dict:
        keys = sum(v for k, v in KEYS.items() if k in self.move.split("-")) + (16 if self.fire else 0)
        self.want_screen = screen
        self.proc.stdin.write(f"STEP {frames} {keys} {int(screen)}\n".encode())
        self.proc.stdin.flush()
        st = self._read()
        self.want_screen = False
        return st

    # ---- the clock

    def step_to(self, t_end: float):
        while not self.over() and self.frame < int(t_end * HZ + 1e-9):
            n = int(t_end * HZ + 1e-9) - self.frame
            if self.record:
                n = min(n, REC_EVERY - self.frame % REC_EVERY)
            before = self.st["player"]
            self.st = self._send(n, self.record and (self.frame + n) % REC_EVERY == 0)
            self.frame += n
            self.t = self.frame / HZ
            p = self.st["player"]
            if p["armor"] < before["armor"] or p["shield"] < before["shield"]:
                self.hits += 1
                self.log.append({"t": round(self.t, 3), "event": "hit", "armor": p["armor"], "shield": p["shield"]})
            if self.record and self.screen is not None and self.frame % REC_EVERY == 0:
                self.frames.append(zlib.compress(self.screen, 1))
            if p["lives"] < before["lives"]:  # (arcade mode: the front gun's power doubles as the lives)
                self.lost += 1
                self.log.append({"t": round(self.t, 3), "event": "ship lost", "spare": p["lives"] - 1})
            if self.st["ended"]:
                self.log.append({"t": round(self.t, 3), "event": "level done" if self.st["ended"] == 1 else "shot down"})
                if self.st["ended"] == 2 and self.down_at is None:
                    self.down_at = round(self.t, 3)
            if self.done_at is None and all(met(self, s) for s in self.specs):
                self.done_at = round(self.t, 3)
                self.log.append({"t": self.done_at, "event": "goal met"})
            if self.failed_at is None and self.goal == "survive" and p["armor"] * 2 < self.armor_max:
                self.failed_at = round(self.t, 3)
                self.log.append({"t": self.failed_at, "event": "armor below half"})

    def over(self) -> bool:
        """The level has ended (done, or shot down: arcade mode has one life): the process takes no more frames."""
        return bool(self.st["ended"])

    def ended(self) -> bool:
        return bool(self.st["ended"]) or self.done_at is not None or self.failed_at is not None

    # ---- reading

    def score(self) -> int:
        return self.st["player"]["score"] - self.start_score

    def ship(self):
        p = self.st["player"]
        return ((p["x"] - VIEW_X0 + 7) * SCALE, (p["y"] + 7) * SCALE)

    def shots(self):
        """Enemy shots on screen: (x, y, vx, vy) in picture px and px/s."""
        return [((s[0] - VIEW_X0 + 6) * SCALE, (s[1] + 7) * SCALE, s[2] * HZ * SCALE, s[3] * HZ * SCALE)
                for s in self.st["shots"] if -10 < s[1] < H]

    def enemies(self):
        """Enemies on screen: (x, y, armor, ground, pickup) in picture px."""
        out = []
        for e in self.st["enemies"]:
            x, y = (e[0] + e[7] - VIEW_X0 + 10) * SCALE, (e[1] + 7) * SCALE
            if 0 <= x < FIELD_W * SCALE and 0 <= y < H * SCALE:
                out.append((x, y, e[2], bool(e[3]), bool(e[4])))
        return out

    def state_text(self, perception: str) -> str:
        p = self.st["player"]
        stick = self.move + (", fire held" if self.fire else "")
        lines = [f"Call time {self.t:.2f} s. Score {self.score()}. Armor {p['armor']}/{p['armor_max']}, shield {p['shield']}/{p['shield_max']}. "
                 f"Front gun power {p['front_power']}, spare ships {max(0, p['lives'] - 1)}. Stick: {stick}."
                 + (" LEVEL DONE." if self.st["ended"] == 1 else " SHOT DOWN." if self.st["ended"] == 2 or not p["alive"] else "")]
        if perception == "none":
            return lines[0]
        if self.took_over is not None:
            # (not the call time: r12, 2026-12-21, the assistant said "we're at 45" at 45 s into the call, 39 s flown)
            lines[0] += f" You have flown {self.t - self.took_over:.1f} s since you took the stick (a time the caller asked for counts this)."
        sx, sy = self.ship()
        lines.append(f"Your ship at ({sx:.0f}, {sy:.0f}).")
        near = sorted(((x, y, vx, vy) for x, y, vx, vy in self.shots() if math.hypot(x - sx, y - sy) < NEAR_PX),
                      key=lambda s: math.hypot(s[0] - sx, s[1] - sy))[:8]
        lines.append("Enemy shots near you: " + ("; ".join(f"({x:.0f}, {y:.0f}) going {_dir(vx, vy)} at {math.hypot(vx, vy):.0f} px/s"
                                                       for x, y, vx, vy in near) + "." if near else "none."))
        es = sorted(self.enemies(), key=lambda e: math.hypot(e[0] - sx, e[1] - sy))[:10]
        lines.append("Enemies (nearest first): " + ("; ".join(
            f"({x:.0f}, {y:.0f}) " + ("pickup" if pick else ("ground" if ground else "air") + f", armor {a}") for x, y, a, ground, pick in es)
            + "." if es else "none on screen."))
        if self.st["boss"]:
            lines.append("Boss armor: " + ", ".join(str(b["armor"]) for b in self.st["boss"]) + ".")
        return "\n".join(lines)

    def png(self) -> bytes:
        from ...world.png import encode
        # (once over, the process has exited: its last picture stays; a look at it broke the screen and the caller
        # never heard the game had ended, r13 2026-12-21)
        if not self.over() and (self.screen is None or self.frame != getattr(self, "screen_frame", -1)):
            self.want_screen = True
            self.proc.stdin.write(b"STEP 0 0 1\n")  # (a look: nothing runs)
            self.proc.stdin.flush()
            self.st = self._read()
            self.want_screen, self.screen_frame = False, self.frame
        import numpy as np
        px = np.frombuffer(self.screen, np.uint8).reshape(H, W, 3).repeat(SCALE, 0).repeat(SCALE, 1)
        return encode(W * SCALE, H * SCALE, px.tobytes())

    def video(self, path: Path) -> str | None:
        if not self.frames:
            return None
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
               "-r", f"{HZ / REC_EVERY:.4f}", "-i", "-", "-vf", f"scale={W * 3}:{H * 3}:flags=neighbor", "-r", "30",
               "-pix_fmt", "yuv420p", *_encoder(), str(path)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        try:
            for f in self.frames:
                proc.stdin.write(zlib.decompress(f))
        finally:
            proc.stdin.close()
            proc.wait()
        return str(path) if proc.returncode == 0 else None

    def quit(self):
        try:
            self.proc.stdin.write(b"QUIT\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=5)
        except Exception:  # noqa: BLE001 (already gone)
            self.proc.kill()


def met(h: _Game, spec: TaskSpec) -> bool:
    cfg, p = spec.config, h.st["player"]
    if cfg["goal"] == "score":
        return h.score() >= cfg["n"]
    if cfg["goal"] == "survive":  # counted from the agent's first stick: the game runs while the caller asks (2026-12-20)
        # N seconds flown before the armor first fell below half or the ship went down: what happens after does not
        # take it back (r10, 2026-12-21: met at 51.6 s, hit at 58.8 s, scored a failure)
        if h.took_over is None:
            return False
        bad = [x for x in (h.failed_at, h.down_at) if x is not None]
        if not bad and p["armor"] * 2 < h.armor_max:
            return False
        return min(bad + [h.t]) - h.took_over >= cfg["n"]
    return h.st["ended"] == 1 and p["alive"]


@register
class TyrianEnv(CUAEnv):
    name, device = "tyrian", "game"
    instructions_text = INSTRUCTIONS
    caller_style = CALLER_STYLE
    coords = "pixels"

    def __init__(self, bin: str | None = None, data: str | None = None, difficulty: int = 2, perception: str = "state",
                 record_dir: str | None = None, numbers: dict | None = None):
        """``difficulty``: the game's own (1 easy, 2 normal, 3 hard). ``numbers``: ``{task_id: n}``."""
        self.bin = bin or os.environ.get("IG_OPENTYRIAN", "opentyrian")
        self.data = data or os.environ.get("IG_TYRIAN_DATA", "")
        self.difficulty, self.perception, self.record_dir = difficulty, perception, record_dir
        self.numbers = dict(numbers or {})

    def task_ids(self):
        return list(TASKS)

    def load(self, task_id, seed=0):
        goal = TASKS[task_id]
        n = self.numbers.get(task_id, GOALS[goal][1])
        cfg = {"goal": goal} | ({"n": n} if n is not None else {})
        return TaskSpec(self.name, task_id, _instruction(goal, n), cfg, meta={"seed": seed})

    def unseen(self, spec):
        return spec.config["goal"] == "survive"  # (the screen has no clock)

    def slots(self, spec):
        if "n" not in spec.config:
            return []
        n = spec.config["n"]
        # only larger numbers: score and time only go up, so a smaller one is met on the way to the true one, and a
        # caller watching the checker took "750 met" for the agent stopping short (2026-12-20, "it stopped at 750")
        return [Slot(("n",), str(n), "number", [n * 2, n + 10] if spec.config["goal"] == "survive" else [n * 2, n + 500],
                     "a certain number of")]

    def instruction_for(self, spec, changes):
        return _instruction(spec.config["goal"], changes.get(("n",), spec.config.get("n")))

    def open(self, specs, seed=0):
        if not self.data or not (Path(self.data) / "tyrian1.lvl").exists():
            raise RuntimeError(f"tyrian: no Tyrian 2.1 data in {self.data!r} (IG_TYRIAN_DATA or data=)")
        return _Game(self.bin, self.data, specs, seed, self.difficulty, bool(self.record_dir))

    def tools(self):
        return [ToolSpec("stick", "Hold the stick this way (and fire, or not) until your next call.",
                         {"type": "object", "properties": {"move": {"type": "string", "enum": list(MOVES)}, "fire": {"type": "boolean"}},
                          "required": ["move", "fire"]}),
                ToolSpec("wait", "Keep the stick as it is and look again.", {"type": "object", "properties": {}})]

    def act(self, h: _Game, name, args):
        err = ""
        if name == "stick":
            with h.frozen():
                move = str(args.get("move", "none")).lower().replace("_", "-").replace(" ", "-")
                if move not in MOVES:
                    err, move = f"move must be one of {', '.join(MOVES)}", "none"
                h.move, h.fire = move, bool(args.get("fire", False))
                if h.took_over is None:
                    h.took_over = h.t
                h.log.append({"t": round(h.t, 3), "event": "stick", "move": h.move, "fire": h.fire})
        elif name != "wait":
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
        h.quit()
        if self.record_dir:
            d = Path(self.record_dir)
            d.mkdir(parents=True, exist_ok=True)
            h.video(d / f"{h.name}.mp4")
            (d / f"{h.name}.json").write_text(json.dumps({"score": h.score(), "hits": h.hits, "lost": h.lost, "player": h.st["player"], "ended": h.st["ended"],
                                                          "t_end": round(h.t, 3), "done_at": h.done_at, "failed_at": h.failed_at,
                                                          "log": h.log}, indent=1))

    # ---- a policy without a model (for agent/cua_reactive): dodge the nearest shot, else line up under an enemy

    def policy(self, spec: TaskSpec, text: str, memo: dict) -> list:
        """From the readout alone, fire held: away from an enemy shot coming within 60 px (sideways to its path);
        otherwise under the nearest air enemy above the ship; once the goal is met, say so."""
        m = re.search(r"Score (\d+)\. Armor (\d+)/(\d+)", text)
        mt = re.search(r"Call time ([\d.]+) s", text)
        ms = re.search(r"Your ship at \((\d+), (\d+)\)", text)
        if not m or not mt or not ms:
            return [("wait", {})]
        if "SHOT DOWN" in text or "LEVEL DONE" in text:
            return []
        score, armor, amax, t = int(m.group(1)), int(m.group(2)), int(m.group(3)), float(mt.group(1))
        cfg = spec.config
        mf = re.search(r"flown ([\d.]+) s", text)
        flown = float(mf.group(1)) if mf else 0.0
        if (cfg["goal"] == "score" and score >= cfg["n"]) or (cfg["goal"] == "survive" and flown >= cfg["n"] and armor * 2 >= amax):
            if not memo.get("said"):
                memo["said"] = True
                return [("say", "Done."), ("stick", {"move": "none", "fire": False})]
            return []
        sx, sy = int(ms.group(1)), int(ms.group(2))
        move = "none"
        shots = [(int(a), int(b), d) for a, b, d in re.findall(r"\((\d+), (\d+)\) going ([a-z-]+)", text.split("Enemy shots near you:")[-1].split("\n")[0])]
        danger = [s for s in shots if math.hypot(s[0] - sx, s[1] - sy) < 60]
        if danger:
            x, y, d = danger[0]
            move = "left" if x > sx else "right"
            if sx < 60:
                move = "right"
            elif sx > 470:
                move = "left"
        else:
            es = [(int(a), int(b)) for a, b, kind in re.findall(r"\((\d+), (\d+)\) (air|ground)", text.split("Enemies (nearest first):")[-1])]
            above = [e for e in es if e[1] < sy - 20]
            if above:
                ex = above[0][0]
                if abs(ex - sx) > 10:
                    move = "right" if ex > sx else "left"
            if sy < 300:
                move = "down" if move == "none" else f"down-{move}"
        want = (move, True)
        if memo.get("stick") == want:
            return [("wait", {})]
        memo["stick"] = want
        return [("stick", {"move": move, "fire": True})]
