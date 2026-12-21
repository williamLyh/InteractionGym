"""OSWorld (XLANG Lab, Apache-2.0; arXiv 2404.07972) as a CUA adapter: 369 tasks on a real Ubuntu desktop, each
checked by its evaluator (result getters + metric) against the VM's files and apps.

Runs where OSWorld's host side is installed, next to its VM, and is used as ``remote`` (``cua.remote``)::

    PYTHONPATH=<InteractionGym>/src:<OSWorld> python -m interaction_gym.cua.remote osworld --port 8031 \\
        --kw osworld_dir=<OSWorld> disk="<dir>/Virtual Disk.vmdk" qemu="apptainer exec -B /projects -B /tmp <qemu sandbox>"

**The VM** is OSWorld's ARM image (``xlangai/ubuntu_osworld`` ``Ubuntu-arm.zip``, a VMware disk) booted by QEMU with
KVM on an aarch64 host (Isambard GH200 nodes: ``/dev/kvm`` is open to users, no root needed): ``QemuProvider`` below
plugs into OSWorld's ``DesktopEnv`` as its provider. A snapshot revert is a fresh copy-on-write overlay on the
read-only disk and a reboot (~25 s); the in-guest server (:5000), Chrome's debugging port, VNC and VLC are forwarded
to free host ports.

**Config and variants.** A task's config is its ``evaluator`` (OSWorld's own JSON). Slots are the instruction's
values that the evaluator's options or expected rules contain (a file name, a cell value, a setting), so a variant
judges the state against a changed expectation; tasks checked against a gold *file* have no such slot (their calls
are asked as written). During the call the checker runs without the evaluator's ``postconfig`` (which saves files
and switches windows: it would act on the screen the agent is using); the final check runs it, as OSWorld does.

**Actions**: click / double_click / right_click / move / drag at screen coordinates, type, key (e.g. ``ctrl+s``),
scroll, wait, and ``fail`` (the task cannot be done: OSWorld's infeasible tasks expect it). Each result is the screen
as a table of accessible elements with their positions (OSWorld's linearised accessibility tree).
"""

from __future__ import annotations

import copy
import dataclasses
import json
import os
import re
import shlex
import socket
import subprocess
import time
from pathlib import Path

from ...tools import ToolSpec
from ..adapter import VAGUE, CUAEnv, Obs, Slot, TaskSpec, alternatives, auto_slots, get_path, register

ACTIONS = ("Actions (screen coordinates in pixels, from the element table): click(x, y), double_click(x, y), right_click(x, y), "
           "move(x, y), drag(x1, y1, x2, y2), type(text), key(keys) with keys like 'ctrl+s' or 'enter', scroll(x, y, clicks) "
           "(negative: down), wait(), and fail() when the task cannot be done (say why). Each returns the screen as a table of "
           "elements (tag, name, text, position, size).")


def _xy(**extra):
    props = {"x": {"type": "integer"}, "y": {"type": "integer"}, **extra}
    return {"type": "object", "properties": props, "required": list(props)}


TOOLS = [
    ToolSpec("click", "Left-click at (x, y).", _xy()),
    ToolSpec("double_click", "Double-click at (x, y).", _xy()),
    ToolSpec("right_click", "Right-click at (x, y).", _xy()),
    ToolSpec("move", "Move the pointer to (x, y).", _xy()),
    ToolSpec("drag", "Drag from (x1, y1) to (x2, y2).", {"type": "object", "properties": {k: {"type": "integer"} for k in ("x1", "y1", "x2", "y2")},
                                                       "required": ["x1", "y1", "x2", "y2"]}),
    ToolSpec("type", "Type text at the cursor.", {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}),
    ToolSpec("key", "Press a key or a combination, e.g. 'enter', 'ctrl+s'.", {"type": "object", "properties": {"keys": {"type": "string"}}, "required": ["keys"]}),
    ToolSpec("scroll", "Scroll at (x, y) by clicks (negative: down).", _xy(clicks={"type": "integer"})),
    ToolSpec("wait", "Let the machine work this long (seconds, 1-10; default 2), e.g. while an app starts.",
             {"type": "object", "properties": {"seconds": {"type": "number"}}}),
    ToolSpec("fail", "Give up: the task cannot be done.", {"type": "object", "properties": {}}),
]


def _whole_png(b) -> bool:
    """A complete PNG (signature and the final IEND chunk): the in-guest server sometimes returns a screenshot cut
    short (2026-12-18: "image file is truncated" from the model server)."""
    return isinstance(b, (bytes, bytearray)) and b[:8] == b"\x89PNG\r\n\x1a\n" and b[-8:-4] == b"IEND"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class QemuProvider:
    """OSWorld provider: the ARM VM under QEMU + KVM. ``qemu``: the command prefix that runs QEMU (e.g. an apptainer
    exec of a sandbox with qemu-system-aarch64 and edk2); ``work``: where overlays and firmware copies go."""

    def __init__(self, disk: str, qemu: str = "", work: str = "/tmp/osworld_qemu", smp: int = 4, mem: str = "8G", firmware: str | None = None):
        self.disk, self.qemu, self.smp, self.mem = disk, shlex.split(qemu), smp, mem
        self.work = Path(work) / str(os.getpid())
        self.firmware = firmware
        self.proc, self.ports = None, None

    def _run(self, *args, **kw):
        return subprocess.run(self.qemu + list(args), check=True, **kw)

    def start_emulator(self, path_to_vm, headless=True, os_type="Ubuntu"):
        if self.proc is not None and self.proc.poll() is None:
            return
        self.work.mkdir(parents=True, exist_ok=True)
        ov, code, vars_ = self.work / "overlay.qcow2", self.work / "code.fd", self.work / "vars.fd"
        if not ov.exists():
            self._run("qemu-img", "create", "-q", "-f", "qcow2", "-b", self.disk, "-F", "vmdk", str(ov))
        if not code.exists():
            fw = self.firmware or self._firmware()
            code.write_bytes(Path(fw).read_bytes())
            os.truncate(code, 64 << 20)
            vars_.write_bytes(b"\0" * (64 << 20))
        self.ports = {k: _free_port() for k in ("server", "chromium", "vnc", "vlc")}
        fwd = ",".join(f"hostfwd=tcp:127.0.0.1:{self.ports[k]}-:{g}" for k, g in (("server", 5000), ("chromium", 9222), ("vnc", 5910), ("vlc", 8080)))
        cmd = self.qemu + ["qemu-system-aarch64", "-M", "virt,gic-version=host", "-accel", "kvm", "-cpu", "host", "-smp", str(self.smp), "-m", self.mem,
                           "-drive", f"if=pflash,format=raw,readonly=on,file={code}", "-drive", f"if=pflash,format=raw,file={vars_}",
                           "-drive", f"file={ov},if=none,id=d0", "-device", "nvme,drive=d0,serial=osworld",
                           "-netdev", f"user,id=n0,{fwd}", "-device", "virtio-net-pci,netdev=n0", "-device", "virtio-gpu-pci",
                           "-device", "qemu-xhci", "-device", "usb-kbd", "-device", "usb-tablet", "-display", "none",
                           "-serial", f"file:{self.work / 'serial.log'}", "-qmp", f"unix:{self.work / 'qmp.sock'},server=on,wait=off"]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=open(self.work / "qemu.log", "ab"))
        import requests
        for _ in range(120):  # the in-guest server answers once the desktop is up
            time.sleep(2)
            if self.proc.poll() is not None:
                raise RuntimeError(f"qemu exited: {(self.work / 'qemu.log').read_text()[-500:]}")
            try:
                if requests.get(f"http://127.0.0.1:{self.ports['server']}/screenshot", timeout=3).status_code == 200:
                    return
            except Exception:
                pass
        raise RuntimeError("the VM's server did not come up in 240 s")

    def _firmware(self) -> str:
        out = subprocess.run(self.qemu + ["sh", "-c", "ls /usr/share/qemu/edk2-aarch64-code.fd"], capture_output=True, text=True)
        p = out.stdout.strip()
        if not p:
            raise RuntimeError("no edk2-aarch64-code.fd: pass firmware=")
        # the firmware file is read from the host side: copy it out of the container
        data = subprocess.run(self.qemu + ["cat", p], capture_output=True, check=True).stdout
        dst = self.work / "edk2.fd"
        dst.write_bytes(data)
        return str(dst)

    def screendump(self) -> bytes | None:
        """The VM's display as PNG, taken by QEMU from the host side (QMP ``screendump``): no guest code runs, so it
        works while the VM is paused and costs it no time."""
        path = self.work / "screen.png"
        path.unlink(missing_ok=True)
        r = self.qmp("screendump", filename=str(path), format="png")
        return path.read_bytes() if "return" in r and path.exists() else None

    def qmp(self, command: str, **arguments) -> dict:
        """One QMP command to the VM (``stop``, ``cont``, ``query-status``, ``screendump``)."""
        with socket.socket(socket.AF_UNIX) as s:
            s.settimeout(10)
            s.connect(str(self.work / "qmp.sock"))
            f = s.makefile("rw")
            f.readline()  # the greeting
            for cmd, args in (("qmp_capabilities", {}), (command, arguments)):
                f.write(json.dumps({"execute": cmd, **({"arguments": args} if args else {})}) + "\n")
                f.flush()
                while True:
                    r = json.loads(f.readline())
                    if "return" in r or "error" in r:  # (events in between are skipped)
                        break
            return r

    def get_ip_address(self, path_to_vm):
        p = self.ports
        return f"127.0.0.1:{p['server']}:{p['chromium']}:{p['vnc']}:{p['vlc']}"

    def save_state(self, path_to_vm, snapshot_name):
        raise NotImplementedError

    def revert_to_snapshot(self, path_to_vm, snapshot_name):
        self.stop_emulator(path_to_vm)
        (self.work / "overlay.qcow2").unlink(missing_ok=True)  # a fresh overlay on the read-only disk
        return path_to_vm

    def stop_emulator(self, path_to_vm, *a, **kw):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None


class _NoManager:
    def get_vm_path(self, **kw):
        return "qemu"

    def __getattr__(self, name):
        return lambda *a, **kw: None


FAST = (" Actions return as soon as they are done, without a picture: you watch the screen as a video, a new frame every "
        "fraction of a second; read what is on it, and where, from the pictures; that is how you see the screen. read_screen() lists the "
        "screen's elements (tag, name, text, position, size), but it is slow (2 to 15 seconds, while you can do nothing "
        "else): use it only when the pictures cannot tell you what you need, such as a long file name cut short under an "
        "icon or text too small to read, never to look at the screen in general or before you have a picture. When there is nothing to do, or you are "
        "waiting for something (an app starting, a file saving), call no tool and say nothing: you are woken when the screen "
        "changes or the caller speaks. To enter more than a few words (code, a paragraph, a list), use paste(text): it puts "
        "the text on the clipboard and presses ctrl+v, as a person pastes what they prepared; type(text) is for short "
        "entries such as a file name.")
READ_SCREEN = ToolSpec("read_screen", "The elements on the screen now, with their positions (slow: seconds).", {"type": "object", "properties": {}})
PASTE = ToolSpec("paste", "Put text on the clipboard and press ctrl+v (for more than a few words: code, a paragraph).",
                 {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]})
# (xclip or xsel in the guest; without either, typed at full speed)
_PASTE = ("import subprocess\nt = {text!r}\nok = False\nfor c in (['xclip', '-selection', 'clipboard'], ['xsel', '--clipboard', '--input']):\n"
          "    try:\n        subprocess.run(c, input=t.encode(), check=True, timeout=5)\n        ok = True\n        break\n"
          "    except Exception:\n        pass\nif ok:\n    time.sleep(0.2)\n    pyautogui.hotkey('ctrl', 'v')\nelse:\n"
          "    pyautogui.write(t, interval=0)")

ACTIONS_1000 = ("Actions (coordinates on a 0-1000 scale of the screen: (0, 0) top left, (1000, 1000) bottom right; the element "
                "table uses the same scale): click(x, y), double_click(x, y), right_click(x, y), move(x, y), drag(x1, y1, x2, y2), "
                "type(text), key(keys) with keys like 'ctrl+s' or 'enter', scroll(x, y, clicks) (negative: down), wait(), and fail() "
                "when the task cannot be done (say why). Each returns the screen as a table of elements (tag, name, text, position, size).")


def _vm_files(ev) -> list[str]:
    """The base names of the files on the machine that an evaluator reads (``{"type": "vm_file", "path": ...}``)."""
    if isinstance(ev, list):
        return [n for x in ev for n in _vm_files(x)]
    if not isinstance(ev, dict):
        return []
    own = [os.path.basename(ev["path"])] if ev.get("type") == "vm_file" and isinstance(ev.get("path"), str) else []
    return own + [n for v in ev.values() for n in _vm_files(v)]


def _renamed(ev, names: dict):
    """The evaluator reading each file under the name the caller wants (``names``: {the task's name: the wanted one})."""
    if isinstance(ev, list):
        return [_renamed(x, names) for x in ev]
    if not isinstance(ev, dict):
        return ev
    out = {k: _renamed(v, names) for k, v in ev.items()}
    if out.get("type") == "vm_file" and isinstance(out.get("path"), str):
        d, n = os.path.split(out["path"])
        if names.get(n, n) != n:
            out["path"] = os.path.join(d, names[n])
            if out.get("dest") == n:  # (its own local copy: the old name's is read in the same round, ``check_all``)
                out["dest"] = names[n]
    return out


@register
class OSWorld(CUAEnv):
    name, device, chainable = "osworld", "computer", True  # (chained tasks: each one's setup runs on the same machine)
    instructions_text = ACTIONS

    def __init__(self, osworld_dir: str = "~/cua/OSWorld", disk: str = "", qemu: str = "", test_file: str = "test_all.json",
                 screen: tuple = (1920, 1080), max_rows: int = 120, work: str = "/tmp/osworld_qemu", coords: str = "pixels",
                 fast: bool = False, cache: str | None = None, smp: int = 4, mem: str = "8G"):
        """``smp``, ``mem``: the VM's cores and memory. ``cache``: where the tasks' input files are kept (default: under ``work``, so each run fetches them again
        from Hugging Face, which rate-limits: HTTP 429). ``coords="norm1000"``: the agent's coordinates (and the element table's) are on a 0-1000 scale of the screen,
        the convention Qwen-VL models are trained on (2026-12-18: Qwen4 clicked on that scale whatever it was told —
        57 of 62 clicks fell outside the 1280x800 screen); the adapter converts them to pixels. The VM's screen is
        1280x800 whatever ``screen`` says (virtio-gpu): the scale is taken from the screenshots."""
        assert coords in ("pixels", "norm1000"), coords
        self.smp, self.mem = int(smp), str(mem)
        self.coords, self.cache = coords, str(Path(cache).expanduser()) if cache else None
        if coords == "norm1000":
            self.instructions_text = ACTIONS_1000
        # ``fast``: an action only does what it says (OSWorld's own step also waits 1 s and fetches the screenshot and the
        # accessibility tree: ~2.5 s an action); its result is "done", the picture comes from the VM's display (QMP
        # screendump), and the element table is read on request (``read_screen``) — for an agent that watches the screen
        # as a stream and acts in 200 ms steps
        self.fast = bool(fast) and str(fast).lower() not in ("0", "false", "no")
        if self.fast:  # (no wait(): to wait it calls no tool; paste() for long text; the element table only on request)
            self.instructions_text = (self.instructions_text.replace("wait(), and fail()", "paste(text), and fail()")
                                      .replace(" Each returns the screen as a table of elements (tag, name, text, position, size).", "")
                                      + FAST)
        self.dir = Path(os.path.expanduser(osworld_dir))
        self.disk, self.qemu, self.test_file, self.screen, self.max_rows, self.work = disk, qemu, test_file, tuple(screen), max_rows, work
        self._env = None
        self._tasks: dict[str, dict] = {}

    # ---- tasks

    @property
    def dump_paused(self) -> bool:
        return bool(self.qemu)  # (QEMU's screendump; the docker / VMware providers' screenshots need the guest running)

    def task_ids(self):
        d = json.loads((self.dir / "evaluation_examples" / self.test_file).read_text())
        return [f"{dom}/{i}" for dom, ids in d.items() for i in ids]

    def _task(self, task_id: str) -> dict:
        if task_id not in self._tasks:
            dom, i = task_id.split("/", 1)
            self._tasks[task_id] = json.loads((self.dir / "evaluation_examples" / "examples" / dom / f"{i}.json").read_text())
        return self._tasks[task_id]

    def load(self, task_id, seed=0):
        t = self._task(task_id)
        ev = {k: v for k, v in t["evaluator"].items() if k != "postconfig"}
        cfg = {"evaluator": ev}
        names = {n: n for n in _vm_files(ev) if re.search(r"(?<![\w.])" + re.escape(n) + r"(?![\w])", t["instruction"])}
        if names:  # the files the checker reads that the instruction names: a caller may say another name (``check``)
            cfg["names"] = names
        return TaskSpec(self.name, task_id, t["instruction"], cfg, meta={"apps": t.get("related_apps", []), "infeasible": ev.get("func") == "infeasible"})

    def slots(self, spec):
        """``auto_slots``, but a file name is the one in ``names`` (kind "file"), not the checker's own copy of it."""
        names = spec.config.get("names", {})
        first = dataclasses.replace(spec, config={"names": names, **spec.config})  # (the same value found twice: the first one's)
        out = []
        for s in auto_slots(first):
            if s.path[0] == "evaluator" and str(get_path(spec.config, s.path)) in names:
                continue
            if s.path[0] == "names":
                s = Slot(s.path, s.text, "file", alternatives("file", s.text), VAGUE["file"])
            out.append(s)
        return out

    # ---- the VM

    def _desktop(self):
        if self._env is None:
            import desktop_env.desktop_env as de
            provider = self._provider = QemuProvider(self.disk, self.qemu, self.work, smp=self.smp, mem=self.mem)
            de.create_vm_manager_and_provider = lambda *a, **kw: (_NoManager(), provider)
            self._env = de.DesktopEnv(provider_name="docker", path_to_vm="qemu", action_space="pyautogui", screen_size=self.screen,
                                      headless=True, require_a11y_tree=True, os_type="Ubuntu", cache_dir=self.cache or str(Path(self.work) / "cache"),
                                      recording_update="off")  # (the ARM image's recorder has a signature OSWorld's updater does not know)
        return self._env

    def open(self, specs, seed=0):
        """The first task's reset (a fresh machine and its setup); a chain's later tasks only run their setup on the same
        machine (their apps launched, their files put in place), so the caller can ask for them one after another."""
        env, spec = self._desktop(), specs[0]
        task = copy.deepcopy(self._task(spec.id))
        obs = env.reset(task_config=task)
        tasks = {spec.id: task}
        for later in specs[1:]:
            t = copy.deepcopy(self._task(later.id))
            if t.get("config") and not env.setup_controller.setup(t["config"], False):
                raise RuntimeError(f"setup of {later.id} failed")
            tasks[later.id] = t
        if len(specs) > 1:
            obs = env._get_obs()
        return {"env": env, "spec": spec, "task": task, "tasks": tasks, "obs": obs}

    def tools(self):
        if self.fast:
            return [x for x in TOOLS if x.name != "wait"] + [PASTE, READ_SCREEN]
        return list(TOOLS)

    @staticmethod
    def _args(a: dict) -> dict:
        """Coordinates as the model wrote them: numbers, numeric strings, or both in one field (``x="73, 940"`` /
        ``"(73, 940)"``: Qwen4 does this, 2026-12-18 — 91 of 98 actions failed on it in one call)."""
        import re
        a = dict(a)
        for pair in (("x", "y"), ("x1", "y1"), ("x2", "y2")):
            nums = [re.findall(r"-?\d+(?:\.\d+)?", str(a.get(k, ""))) for k in pair]
            if len(nums[0]) >= 2 and not nums[1]:  # both in the first field
                nums = [nums[0][:1], nums[0][1:2]]
            for k, n in zip(pair, nums):
                if n:
                    a[k] = int(round(float(n[0])))
        if "clicks" in a:
            n = re.findall(r"-?\d+", str(a["clicks"]))
            a["clicks"] = int(n[0]) if n else a["clicks"]
        return a

    @staticmethod
    def _size(h) -> tuple[int, int]:
        png = h.get("png") or b""
        if png[:8] == b"\x89PNG\r\n\x1a\n":
            return int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")
        return 1280, 800

    @classmethod
    def _command(cls, name: str, a: dict, size: tuple[int, int] | None = None) -> str | None:
        """The pyautogui command; ``size``: the screen in pixels when the coordinates are on the 0-1000 scale."""
        a = cls._args(a)
        if size is not None:
            for k in ("x", "x1", "x2"):
                if isinstance(a.get(k), int):
                    a[k] = round(a[k] * size[0] / 1000)
            for k in ("y", "y1", "y2"):
                if isinstance(a.get(k), int):
                    a[k] = round(a[k] * size[1] / 1000)
        if name in ("click", "double_click", "right_click", "move"):
            fn = {"click": "click", "double_click": "doubleClick", "right_click": "rightClick", "move": "moveTo"}[name]
            return f"import pyautogui; pyautogui.{fn}({int(a['x'])}, {int(a['y'])})"
        if name == "drag":
            return (f"import pyautogui; pyautogui.moveTo({int(a['x1'])}, {int(a['y1'])}); "
                    f"pyautogui.dragTo({int(a['x2'])}, {int(a['y2'])}, duration=0.5, button='left')")
        if name == "type":
            return f"import pyautogui; pyautogui.typewrite({a['text']!r}, interval=0.02)"
        if name == "paste":
            return "import pyautogui, time\n" + _PASTE.format(text=str(a["text"]))
        if name == "key":
            keys = [k.strip() for k in str(a["keys"]).replace(" ", "").split("+") if k.strip()]
            return f"import pyautogui; pyautogui.hotkey({', '.join(repr(k) for k in keys)})"
        if name == "scroll":
            return f"import pyautogui; pyautogui.moveTo({int(a['x'])}, {int(a['y'])}); pyautogui.scroll({int(a['clicks'])})"
        return None

    def _shot(self, h) -> bytes | None:
        """The screen now: QEMU's screendump when the VM is ours, else the guest's screenshot."""
        p = getattr(self, "_provider", None)
        png = None
        if p is not None:
            try:
                png = p.screendump()
            except Exception:  # noqa: BLE001
                png = None
        if not _whole_png(png):
            png = h["env"].controller.get_screenshot()
        if _whole_png(png):
            h["png"] = png
            return png
        return h.get("png")

    def _act_fast(self, h, name, args) -> Obs:
        env = h["env"]
        try:
            if name == "fail":
                h["obs"], *_ = env.step("FAIL", pause=0)
                return self._obs(h, ended=True)
            if name == "read_screen":
                tree = env.controller.get_accessibility_tree()
                scale = self._size(h) if self.coords == "norm1000" else None
                return Obs(self._table(tree, scale) or "(no elements)", self._shot(h), False, "")
            if name == "wait":  # the machine works meanwhile (the action's time is measured)
                try:
                    secs = float(args.get("seconds", 2))
                except (TypeError, ValueError):
                    secs = 2.0
                time.sleep(min(10.0, max(1.0, secs)))
            else:
                cmd = self._command(name, args, self._size(h) if self.coords == "norm1000" else None)
                if cmd is None:
                    return Obs("", self._shot(h), False, f"unknown action {name}")
                r = env.controller.execute_python_command(cmd)
                if isinstance(r, dict) and r.get("status") == "error":
                    return Obs("", self._shot(h), False, str(r.get("message") or r.get("error") or "failed")[:300])
                env.action_history.append(cmd)  # (as ``env.step`` does: OSWorld's checker scores 0 while "FAIL" is the last action)
            return Obs("done", self._shot(h), False, "")
        except Exception as e:  # noqa: BLE001
            return Obs("", h.get("png"), False, f"{type(e).__name__}: {e}")

    def act(self, h, name, args):
        if self.fast:
            return self._act_fast(h, name, args)
        env = h["env"]
        try:
            if name == "wait":
                h["obs"], *_ = env.step("WAIT", pause=1)
            elif name == "fail":
                h["obs"], *_ = env.step("FAIL", pause=0)
            else:
                cmd = self._command(name, args, self._size(h) if self.coords == "norm1000" else None)
                if cmd is None:
                    return self._obs(h, f"unknown action {name}")
                h["obs"], *_ = env.step(cmd, pause=1)
        except Exception as e:
            return self._obs(h, f"{type(e).__name__}: {e}")
        return self._obs(h, ended=name == "fail")

    def observe(self, h):
        h["obs"] = h["env"]._get_obs()
        return self._obs(h)

    def _obs(self, h, error: str = "", ended: bool = False) -> Obs:
        o = h["obs"] or {}
        png = o.get("screenshot")
        if _whole_png(png):
            h["png"] = png
        else:  # a broken picture: the last whole one stands
            png = h.get("png")
        scale = self._size(h) if self.coords == "norm1000" else None
        return Obs(self._table(o.get("accessibility_tree"), scale), png, ended, error)

    @staticmethod
    def _scaled(pair: str, size: tuple[int, int]) -> str:
        """``"(x, y)"`` in pixels -> on the 0-1000 scale."""
        import re
        n = re.findall(r"-?\d+", pair)
        return f"({round(int(n[0]) * 1000 / size[0])}, {round(int(n[1]) * 1000 / size[1])})" if len(n) == 2 else pair

    def _table(self, tree: str | None, scale: tuple[int, int] | None = None) -> str:
        if not tree:
            return ""
        import xml.etree.ElementTree as ET
        from mm_agents.accessibility_tree_wrap.heuristic_retrieve import filter_nodes
        ns = "https://accessibility.ubuntu.example.org/ns/"
        rows = ["tag\tname\ttext\tposition\tsize"]
        for n in filter_nodes(ET.fromstring(tree), "ubuntu"):
            text = (n.text or "").replace("\n", " ")[:80]
            pos, size = n.get('{%scomponent}screencoord' % ns, ''), n.get('{%scomponent}size' % ns, '')
            if scale is not None:
                pos, size = self._scaled(pos, scale), self._scaled(size, scale)
            rows.append(f"{n.tag}\t{n.get('name', '')}\t{text}\t{pos}\t{size}")
        return "\n".join(rows[: self.max_rows])

    def check(self, h, spec, final: bool = False):
        env = h["env"]
        ev = _renamed(copy.deepcopy(spec.config["evaluator"]), spec.config.get("names", {}))
        own = h.get("tasks", {}).get(spec.id, h["task"])  # (in a chain, each task's own postconfig)
        ev["postconfig"] = own["evaluator"].get("postconfig", []) if final else []
        saved, ctl = env.evaluator, env.controller
        tries = (ctl.retry_times, ctl.retry_interval)
        if not final:  # in-call checks run with the machine going: a file that is not there yet fails at once, not after
            ctl.retry_times, ctl.retry_interval = 1, 0  # 3 tries 5 s apart (2026-12-18: ~14 s of machine time per action)
        try:
            env._set_evaluator_info({"evaluator": ev})
            return float(env.evaluate())
        except Exception:
            return 0.0
        finally:
            env._set_evaluator_info({"evaluator": saved})
            ctl.retry_times, ctl.retry_interval = tries

    def check_all(self, h, specs, final=False):
        """``check`` of each spec, with each file read from the machine once (a step's true config and its variants read
        the same files: the machine runs while they are read, ahead of the simulated time), and a file that is not
        there absent at once: OSWorld's ``get_file`` retries a missing one 3 × 5 s — 15 s of the machine running for
        each variant's file name nobody wrote (2026-12-19: 129 such misses, the machine 354 s ahead)."""
        from desktop_env.evaluators import getters
        orig, memo = getters.get_vm_file, {}
        ctl = h["env"].controller
        get_file = ctl.get_file

        def once(env, config):
            key = json.dumps(config, sort_keys=True, default=str)
            if key not in memo:
                memo[key] = orig(env, config)
            return memo[key]

        def strict(path, **kw):
            try:
                return get_file(path, strict=True)
            except TypeError:  # (an OSWorld without strict mode)
                return get_file(path, **kw)
            except Exception:  # noqa: BLE001 — a transport error: the usual retries
                return get_file(path, **kw)
        getters.get_vm_file, ctl.get_file = once, strict
        setup = h["env"].setup_controller
        # in-call checks have no postconfig: no connection check first (the server's /terminal walks the accessibility
        # tree: ~18 s of machine time per check with LibreOffice open, 2026-12-19)
        if not final:
            setup.setup = lambda config, *a, **kw: True if not config else type(setup).setup(setup, config, *a, **kw)
        restore = self._run_only_to_talk(h) if not final else None
        try:
            return [self.check(h, s, final) for s in specs]
        finally:
            if restore is not None:
                restore()
            setup.__dict__.pop("setup", None)
            getters.get_vm_file, ctl.get_file = orig, get_file

    def _run_only_to_talk(self, h):
        """During in-call checks the machine runs only while the checker talks to it (any HTTP request to the machine's
        host: the controller's, a getter's own, the setup controller's connection check): fetching the expected files and
        comparing (a docx's images, say) happen with it paused — 2026-12-19, with it running, ~14-50 s of machine time
        per check put the machine up to 323 s ahead. The time paused adds to ``held_ms``. Returns what puts things back
        (None: this machine cannot be paused)."""
        import urllib.parse

        import requests

        host = urllib.parse.urlsplit(h["env"].controller.http_server).hostname
        if not host or not self.pause(h):
            return None
        orig = requests.Session.request
        since, depth = [time.monotonic()], [0]  # (paused since; requests under way, one inside another)

        def held():
            h["held_ms"] = h.get("held_ms", 0.0) + (time.monotonic() - since[0]) * 1000

        def request(session, method, url, *a, **kw):
            if urllib.parse.urlsplit(str(url)).hostname != host:
                return orig(session, method, url, *a, **kw)
            if depth[0] == 0:
                held()
                self.resume(h)
            depth[0] += 1
            try:
                return orig(session, method, url, *a, **kw)
            finally:
                depth[0] -= 1
                if depth[0] == 0:
                    self.pause(h)
                    since[0] = time.monotonic()
        requests.Session.request = request

        def restore():
            requests.Session.request = orig
            held()
            self.resume(h)
        return restore

    def held_ms(self, h) -> float:
        return h.get("held_ms", 0.0) if isinstance(h, dict) else 0.0

    def irreversible(self, h, name, args, obs):
        return False

    def snapshot(self, h):
        """The screen only (QEMU's screendump, else the in-guest server's screenshot): the element table the agent's
        coordinates come from stays the last action's."""
        png = self._shot(h)
        return png if _whole_png(png) else None

    def notify(self, h, sender, number, text):
        """A desktop notification (``notify-send`` as the desktop user; the in-guest server runs with its display and
        session bus). GNOME shows it as a banner at the top of the screen and keeps it there while nobody touches the
        machine: it goes a few seconds after the next mouse or keyboard input (probed 2026-12-18 on the ARM image: still
        up after 12 s idle and after a 10 s pause). Through the server's ``/execute`` (the ARM image's server answers
        ``/run_bash_script`` with HTTP 500)."""
        import requests
        try:
            r = requests.post(h["env"].controller.http_server + "/execute", timeout=15,
                              json={"command": ["notify-send", "-a", sender, sender, text], "shell": False})
            return r.status_code == 200 and r.json().get("returncode") == 0
        except Exception:  # noqa: BLE001 — a machine that cannot show it: the cue counts as not shown
            return False

    def pause(self, h):
        """QMP ``stop``: the VM's vCPUs stop. Under KVM on aarch64 QEMU also stops the guest's virtual counter while the
        VM is stopped (``kvm-adjvtime``, on by default for ``virt``), so the guest's clock holds too."""
        p = getattr(self, "_provider", None)
        return p is not None and "return" in p.qmp("stop")

    def resume(self, h):
        p = getattr(self, "_provider", None)
        if p is not None:
            p.qmp("cont")

    def close(self, h):
        h["env"].is_environment_used = True  # the next open reverts to a fresh overlay
