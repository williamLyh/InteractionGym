"""An Android phone on an aarch64 KVM host, no root needed: Google's Cuttlefish virtual device (AOSP, arm64) under
QEMU, as a CUA adapter. Built for Isambard's GH200 nodes (2026-12-21), where the Android emulator cannot run (no Linux
arm64 builds) and crosvm is refused (64 KB-page host kernel).

**The machine.** Each phone is one long-lived apptainer session (``--fakeroot --net --network none``) of a Debian
sandbox with Google's ``cuttlefish-base`` and QEMU, its own ``/tmp`` and lock directory: the tap interfaces Cuttlefish
insists on are made inside its private network namespace, and ``cvd`` runs as the namespace's root. The adb server runs
inside the session on a Unix socket (``adb.sock``, ``ADB_SERVER_SOCKET``) the host reaches, and this adapter speaks the adb server
protocol over it directly (a tap: ~50 ms). QEMU's monitor is a Unix socket too: ``screendump`` takes the screen from the
host side (~20 ms, no guest code) and ``stop`` / ``cont`` pause the phone with its clock (verified 2026-12-21: paused
30 s, Android's uptime and date moved 0.3 s) — the data-mode machine OSWorld is, on a phone.

Layout of ``cf_dir`` (made once, see docs/notes/CUA_ANDROID_VM.md): ``host/`` (cvd-host_package), ``img/`` (the
aosp_cf_arm64_only_phone images), ``cf_sb/`` (the apptainer sandbox), ``fake/cvd`` (a copy of the sandbox's bash:
``cvd_internal_start`` runs the device itself only when its parent is called ``cvd``).

**Tasks** are on the apps the AOSP image ships (Contacts, Calendar, Clock, Settings, Files): each a template whose
values the caller can say, misspeak or hold back, checked from the device's state over adb (content providers,
settings, files; root shell: the image is userdebug).
"""

from __future__ import annotations

import base64
import glob
import json
import os
import re
import shlex
import socket
import subprocess
import time
from pathlib import Path
from typing import Any, Callable
from xml.etree import ElementTree

from ...tools import ToolSpec
from ..adapter import CUAEnv, Obs, Slot, TaskSpec, auto_slots, register

IN_SESSION = r"""
set -u
ip link set lo up
for t in cvd-mtap-01 cvd-etap-01 cvd-wtap-01 cvd-wifiap-01; do ip tuntap add dev $t mode tap; ip link set $t up; done
cd "$CF/host"
./bin/cvd_internal_start --system_image_dir="$CF/img" --report_anonymous_usage_stats=n --cpus "$CPUS" --memory_mb "$MEM" \
  --vm_manager=qemu_cli --qemu_binary_dir=/usr/bin --daemon=true --resume=false > /tmp/launch.log 2>&1 \
  || { echo LAUNCH_FAILED; tail -n 30 /tmp/launch.log; exit 1; }
export ADB_SERVER_SOCKET=localfilesystem:/tmp/adb.sock  # (the adb server on a Unix socket: the host reaches it)
adb start-server > /tmp/adb_start.log 2>&1
adb connect 127.0.0.1:6520 >> /tmp/adb_start.log 2>&1
echo READY
exec sleep infinity
"""

SERIAL = "127.0.0.1:6520"
KEYS = {"back": 4, "home": 3, "enter": 66, "delete": 67, "backspace": 67, "recents": 187, "app_switch": 187, "tab": 61,
        "escape": 111, "space": 62, "up": 19, "down": 20, "left": 21, "right": 22, "search": 84, "menu": 82,
        "volume_up": 24, "volume_down": 25, "power": 26}
APPS = {"contacts": "com.android.contacts", "phone": "com.android.dialer", "dialer": "com.android.dialer",
        "calendar": "com.android.calendar", "clock": "com.android.deskclock", "alarm": "com.android.deskclock",
        "settings": "com.android.settings", "files": "com.android.documentsui", "messages": "com.android.messaging",
        "messaging": "com.android.messaging", "camera": "com.android.camera2", "gallery": "com.android.gallery3d",
        "photos": "com.android.gallery3d", "music": "com.android.music", "browser": "org.chromium.webview_shell"}


def _obj(**props):
    return {"type": "object", "properties": props, "required": [k for k, p in props.items() if not p.pop("optional", False)]}


_XY = {"type": "integer"}
TOOLS = [
    ToolSpec("click", "Tap the screen at (x, y).", _obj(x=dict(_XY), y=dict(_XY))),
    ToolSpec("long_press", "Touch and hold at (x, y).", _obj(x=dict(_XY), y=dict(_XY))),
    ToolSpec("swipe", "Drag from (x1, y1) to (x2, y2).", _obj(x1=dict(_XY), y1=dict(_XY), x2=dict(_XY), y2=dict(_XY))),
    ToolSpec("scroll", "Scroll the screen: 'down' shows what is below.", _obj(direction={"type": "string", "enum": ["up", "down", "left", "right"]})),
    ToolSpec("type", "Type text into the focused field.", _obj(text={"type": "string"})),
    ToolSpec("key", "Press a key: back, home, enter, delete, recents, tab.", _obj(name={"type": "string"})),
    ToolSpec("open_app", "Open an app by name (Contacts, Phone, Calendar, Clock, Settings, Files, Messages, Camera, Gallery, Music).",
             _obj(name={"type": "string"})),
    ToolSpec("read_screen", "The elements on the screen now, with their positions (slow: seconds).", _obj()),
    ToolSpec("fail", "Give up: the task cannot be done.", _obj()),
]
ACTIONS = ("Actions on the phone (coordinates on a 0-1000 scale of the screen: (0, 0) top left, (1000, 1000) bottom "
           "right): click(x, y), long_press(x, y), swipe(x1, y1, x2, y2), scroll(direction), type(text) into the focused "
           "field, key(name) (back, home, enter, delete, recents), open_app(name), read_screen(), fail(). Actions return as "
           "soon as they are done, without a picture: you watch the screen as a video, a new frame every fraction of a "
           "second; read what is on it, and where, from the pictures; that is how you see the screen. read_screen() lists "
           "the screen's elements (text, position) but it is slow (seconds, while you can do nothing else): use it only "
           "when the pictures cannot tell you what you need, such as text too small to read. When there is nothing to do, "
           "or you are waiting for something (an app opening), call no tool and say nothing: you are woken when the screen "
           "changes or the caller speaks.")
ACTIONS_PX = ACTIONS.replace("coordinates on a 0-1000 scale of the screen: (0, 0) top left, (1000, 1000) bottom right",
                             "coordinates in screen pixels from the top left")


# ---------------------------------------------------------------- tasks

def _digits(s: Any) -> str:
    return re.sub(r"\D", "", str(s))


def _rows(out: str) -> list[dict]:
    """``content query`` output: ``Row: 0 a=1, b=x y`` per row."""
    rows = []
    for line in out.splitlines():
        m = re.match(r"Row: \d+ (.*)", line.strip())
        if m:
            rows.append(dict(re.findall(r"(\w+)=(.*?)(?=, \w+=|$)", m.group(1))))
    return rows


def _same(a: Any, b: Any) -> bool:
    return " ".join(str(a).lower().split()) == " ".join(str(b).lower().split())


def _check_contact(sh, c) -> float:
    rows = _rows(sh("content query --uri content://com.android.contacts/data/phones --projection display_name:data1"))
    return float(any(_same(r.get("display_name", ""), c["name"]) and _digits(r.get("data1", "")).endswith(_digits(c["phone"])[-7:])
                     for r in rows))


def _check_event(sh, c) -> float:
    off = sh("date +%z").strip()  # the phone's time zone: the event's start is stored in UTC ms
    sign, hh, mm = (-1 if off.startswith("-") else 1), int(off[1:3] or 0), int(off[3:5] or 0)
    rows = _rows(sh("content query --uri content://com.android.calendar/events --projection title:dtstart:deleted"))
    for r in rows:
        if not _same(r.get("title", ""), c["title"]) or r.get("deleted", "0") == "1":
            continue
        try:
            local = time.gmtime(int(r["dtstart"]) / 1000 + sign * (hh * 3600 + mm * 60))
        except (KeyError, ValueError):
            continue
        if time.strftime("%Y-%m-%d", local) == c["date"] and time.strftime("%H:%M", local) == c["time"]:
            return 1.0
    return 0.0


def _check_alarm(sh, c) -> float:
    h, m = (int(x) for x in c["time"].split(":"))
    db = sh("ls /data/user_de/0/com.android.deskclock/databases/alarms.db 2>/dev/null").strip()
    if db and sh("which sqlite3").strip():
        out = sh(f"sqlite3 {db} 'select hour, minutes, enabled from alarm_templates'")
        return float(any(line.split("|")[:3] == [str(h), str(m), "1"] for line in out.splitlines()))
    out = sh("dumpsys alarm | grep -i -A3 'next alarm clock\\|AlarmClockInfo'")  # (fallback: the next alarm clock's time)
    return float(f"{h:02d}:{m:02d}" in out or f"{h}:{m:02d}" in out)


def _check_timeout(sh, c) -> float:
    return float(sh("settings get system screen_off_timeout").strip() == str(int(c["minutes"]) * 60_000))


def _check_dark(sh, c) -> float:
    return float(("yes" in sh("cmd uimode night").lower()) == bool(c["on"]))


def _check_folder(sh, c) -> float:
    return float(sh(f"[ -d /sdcard/Documents/{shlex.quote(c['name'])} ] && echo yes").strip() == "yes")


def _check_brightness_auto(sh, c) -> float:
    return float(sh("settings get system screen_brightness_mode").strip() == ("1" if c["on"] else "0"))


# a calendar to put events in: the AOSP image has no account, and AOSP Calendar cannot create an event without one
# (2026-12-21: the agent tapped the day grid for 4 minutes, "the grid isn't responding")
LOCAL_CALENDAR = ("content insert --uri 'content://com.android.calendar/calendars?caller_is_syncadapter=true&account_name=Phone&account_type=LOCAL' "
                  "--bind account_name:s:Phone --bind account_type:s:LOCAL --bind name:s:Personal --bind calendar_displayName:s:Personal "
                  "--bind calendar_access_level:i:700 --bind ownerAccount:s:Phone --bind visible:i:1 --bind sync_events:i:1 "
                  "--bind calendar_color:i:-14069085 --bind calendar_timezone:s:UTC; "
                  "pm grant com.android.calendar android.permission.READ_CALENDAR; pm grant com.android.calendar android.permission.WRITE_CALENDAR")

TASKS: dict[str, dict] = {
    "contacts/add": {"text": "Add a contact named {name} with the phone number {phone}.", "config": {"name": "Maya Lindqvist", "phone": "555-0142"},
                     "check": _check_contact, "apps": ["contacts"]},
    # (not in the default list: on this image AOSP Calendar's event editor closes as soon as it opens, even with a local
    # calendar — 2026-12-21, by its INSERT intent too; two calls failed on it. Kept for an image with a working calendar.)
    "calendar/event": {"text": "Create a calendar event called {title} on {date} at {time}.", "broken": True,
                       "config": {"title": "Dentist", "date": "2026-12-23", "time": "15:00"}, "check": _check_event, "apps": ["calendar"],
                       "setup": LOCAL_CALENDAR},
    "clock/alarm": {"text": "Set an alarm for {time}.", "config": {"time": "06:45"}, "check": _check_alarm, "apps": ["clock"]},
    "settings/screen_timeout": {"text": "Change the screen timeout to {minutes} minutes.", "config": {"minutes": 5}, "check": _check_timeout,
                                "apps": ["settings"], "setup": "settings put system screen_off_timeout 30000",
                                "slots": {("minutes",): ("number", ["2", "10", "15", "30"], "a few")}},  # (Android's own choices)
    "settings/dark_theme": {"text": "Turn on the dark theme.", "config": {"on": True}, "check": _check_dark, "apps": ["settings"],
                            "setup": "cmd uimode night no"},
    "settings/auto_brightness": {"text": "Turn off adaptive brightness.", "config": {"on": False}, "check": _check_brightness_auto,
                                 "apps": ["settings"], "setup": "settings put system screen_brightness_mode 1"},
    "files/folder": {"text": "Make a new folder called {name} in Documents.", "config": {"name": "Receipts 2026"}, "check": _check_folder,
                     "apps": ["files"], "setup": "mkdir -p /sdcard/Documents",
                     "slots": {("name",): ("file", ["Receipts 2025", "Invoices 2026", "Tax 2026"], "a name I'll give you")}},
}


# ---------------------------------------------------------------- the device

class Phone:
    """One Cuttlefish phone in its apptainer session (see the module docstring)."""

    def __init__(self, cf_dir: str, work: str, cpus: int = 4, memory_mb: int = 4096, apptainer: str = "apptainer", boot_s: float = 300):
        self.cf, self.work = str(Path(cf_dir).expanduser()), Path(work)
        self.cpus, self.memory_mb, self.apptainer, self.boot_s = cpus, memory_mb, apptainer, boot_s
        self.proc: subprocess.Popen | None = None

    @property
    def tmp(self) -> Path:
        return self.work / "tmp"

    def start(self) -> None:
        self.stop()
        for d in ("tmp", "var/lock", "home"):
            (self.work / d).mkdir(parents=True, exist_ok=True)
        for i in range(1, 9):  # (the host service makes these: cvd opens them, does not create them)
            (self.work / "var/lock" / f"local-instance-{i}.lock").touch()
        script = self.work / "session.sh"
        script.write_text(IN_SESSION)
        env = f"TMPDIR=/tmp,CF={self.cf},CPUS={self.cpus},MEM={self.memory_mb},ANDROID_HOST_OUT={self.cf}/host,ANDROID_PRODUCT_OUT={self.cf}/img"
        cmd = [self.apptainer, "exec", "--fakeroot", "--net", "--network", "none", "--cleanenv", "--env", env,
               "-B", "/projects", "-B", f"{self.tmp}:/tmp", "-B", f"{self.work / 'var'}:/var/tmp/cvd", "-B", f"{script}:/session.sh",
               "-H", str(self.work / "home"), f"{self.cf}/cf_sb", f"{self.cf}/fake/cvd", "-c", "bash /session.sh; true"]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
        lines, t0 = [], time.time()
        for line in self.proc.stdout:
            lines.append(line.rstrip())
            if line.startswith("READY"):
                break
            if time.time() - t0 > self.boot_s:
                break
        else:
            raise RuntimeError("the phone's session ended: " + " | ".join(lines[-30:]))
        if not lines or not lines[-1].startswith("READY"):
            raise RuntimeError("the phone did not start: " + " | ".join(lines[-30:]))
        self._drain()
        self.wait_boot()

    def _drain(self):
        import threading
        out = self.proc.stdout

        def run():
            for _ in out:
                pass
        threading.Thread(target=run, daemon=True).start()

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, 15)
                self.proc.wait(30)
            except Exception:  # noqa: BLE001
                try:
                    os.killpg(self.proc.pid, 9)
                except Exception:  # noqa: BLE001
                    pass
        self.proc = None

    # ---- adb, spoken directly to the adb server inside the session (its smart-socket protocol)

    def _service(self, service: str, transport: bool = True, timeout: float = 60) -> bytes:
        with socket.socket(socket.AF_UNIX) as s:
            s.settimeout(timeout)
            s.connect(str(self.tmp / "adb.sock"))

            def send(msg: str):
                b = msg.encode()
                s.sendall(b"%04x" % len(b) + b)
                st = s.recv(4)
                if st != b"OKAY":
                    rest = s.recv(4096)
                    raise RuntimeError(f"adb {msg!r}: {st + rest!r}")
            if transport:
                send(f"host:transport:{SERIAL}")
            send(service)
            chunks = []
            while True:
                b = s.recv(65536)
                if not b:
                    break
                chunks.append(b)
            return b"".join(chunks)

    def shell(self, cmd: str, timeout: float = 60) -> str:
        return self._service("shell:" + cmd, timeout=timeout).decode(errors="replace")

    def wait_boot(self) -> None:
        t0, last = time.time(), ""
        while time.time() - t0 < self.boot_s:
            try:
                last = self.shell("getprop sys.boot_completed", 10).strip()
                if last == "1":
                    break
            except Exception as e:  # noqa: BLE001
                last = f"{type(e).__name__}: {e}"
            time.sleep(2)
        else:
            raise RuntimeError(f"the phone did not finish booting (last: {last})")
        try:  # a root shell for the checkers (userdebug image)
            self._service("root:", timeout=20)
        except Exception:  # noqa: BLE001
            pass
        for _ in range(30):
            time.sleep(1)
            try:
                self._service(f"host:connect:{SERIAL}", transport=False, timeout=10)
                if self.shell("id -u", 10).strip() == "0":
                    break
            except Exception:  # noqa: BLE001
                pass
        self.shell("settings put global window_animation_scale 0; settings put global transition_animation_scale 0; "
                   "settings put global animator_duration_scale 0; locksettings set-disabled true; svc power stayon true; "
                   "settings put system screen_off_timeout 1800000; input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard; "
                   "input keyevent KEYCODE_HOME; for p in " + " ".join(sorted(set(APPS.values()))) +
                   "; do pm grant $p android.permission.POST_NOTIFICATIONS 2>/dev/null; done")  # (no permission dialog first)

    # ---- QEMU's monitor

    def qmp(self, command: str, **arguments) -> dict:
        socks = glob.glob(str(self.tmp / "cf_avd_*" / "cvd-1" / "internal" / "qemu_monitor.sock"))
        if not socks:
            return {"error": "no monitor socket"}
        with socket.socket(socket.AF_UNIX) as s:
            s.settimeout(10)
            s.connect(socks[0])
            f = s.makefile("rw")
            f.readline()
            for cmd, args in (("qmp_capabilities", {}), (command, arguments)):
                f.write(json.dumps({"execute": cmd, **({"arguments": args} if args else {})}) + "\n")
                f.flush()
                while True:
                    r = json.loads(f.readline())
                    if "return" in r or "error" in r:
                        break
            return r

    def screendump(self) -> bytes | None:
        """The phone's display as PNG, from QEMU (host side: works while paused, costs the phone no time). The path is
        the host's view of the session's /tmp; QEMU runs inside the session and writes to its own /tmp."""
        name = "screen.png"
        (self.tmp / name).unlink(missing_ok=True)
        r = self.qmp("screendump", filename=f"/tmp/{name}", format="png")
        p = self.tmp / name
        return p.read_bytes() if "return" in r and p.exists() else None


# ---------------------------------------------------------------- the adapter

@register
class Cuttlefish(CUAEnv):
    name, device, chainable = "cuttlefish", "phone", True
    dump_paused = True  # (QEMU's screendump)

    def __init__(self, cf_dir: str = "/projects/u6aef/yinhongliu.u6aef/cua/cuttlefish", work: str = "/tmp/cf_phone",
                 cpus: int = 4, memory_mb: int = 4096, coords: str = "norm1000", apptainer: str = "apptainer", tasks: dict | None = None):
        assert coords in ("pixels", "norm1000"), coords
        self.coords = coords
        self.instructions_text = ACTIONS if coords == "norm1000" else ACTIONS_PX
        self.tasks = dict(TASKS, **(tasks or {}))
        self.phone = Phone(cf_dir, str(Path(work) / str(os.getpid())), int(cpus), int(memory_mb), apptainer)
        self.size: tuple[int, int] | None = None
        self.paused, self.held = False, 0.0
        self.lockstep, self.self_held = False, None  # (lockstep: the backend pauses the phone; self_held: since when we did)

    def task_ids(self):
        return [k for k, t in self.tasks.items() if not t.get("broken")]

    def load(self, task_id, seed=0):
        t = self.tasks[task_id]
        return TaskSpec(self.name, task_id, t["text"].format(**t["config"]), dict(t["config"]), meta={"apps": t.get("apps", [])})

    def slots(self, spec):
        """``auto_slots``, with a task's own slot kinds where the guess is wrong (a folder's name is not a person's) or
        missed (a number of minutes)."""
        own = self.tasks[spec.id].get("slots", {})
        out = [s for s in auto_slots(spec) if tuple(s.path) not in own]
        for path, (kind, alts, vague) in own.items():
            out.append(Slot(path, str(spec.config[path[0]]), kind, list(alts), vague))
        return out

    def instruction_for(self, spec, changes):
        return self.tasks[spec.id]["text"].format(**spec.variant(changes).config)

    def open(self, specs, seed=0):
        """A fresh phone (``--resume=false``: the images as built), then each task's setup on it."""
        self.phone.start()
        self.paused, self.held = False, 0.0
        self.lockstep, self.self_held = False, None
        self.size = self._wm_size()
        for spec in specs:
            setup = self.tasks[spec.id].get("setup")
            if setup:
                self.phone.shell(setup)
        return {"specs": [s.id for s in specs], "png": None}

    def _wm_size(self) -> tuple[int, int]:
        m = re.search(r"(\d+)x(\d+)", self.phone.shell("wm size"))
        return (int(m.group(1)), int(m.group(2))) if m else (720, 1348)

    def tools(self):
        return list(TOOLS)

    def _px(self, x, y) -> tuple[int, int]:
        x, y = float(x), float(y)
        if self.coords == "norm1000":
            w, h = self.size or (720, 1348)
            x, y = x * w / 1000, y * h / 1000
        return round(x), round(y)

    @staticmethod
    def _text(s: str) -> str:
        """``input text``'s argument: spaces as %s, the shell's specials escaped."""
        return "'" + str(s).replace("'", "'\\''").replace(" ", "%s") + "'"

    def _command(self, name: str, a: dict) -> str | None:
        if name == "click":
            return "input tap %d %d" % self._px(a["x"], a["y"])
        if name == "long_press":
            x, y = self._px(a["x"], a["y"])
            return f"input swipe {x} {y} {x} {y} 800"
        if name == "swipe":
            x1, y1 = self._px(a["x1"], a["y1"])
            x2, y2 = self._px(a["x2"], a["y2"])
            return f"input swipe {x1} {y1} {x2} {y2} 300"
        if name == "scroll":
            w, h = self.size or (720, 1348)
            cx, cy, dx, dy = w // 2, h // 2, w // 3, h // 3
            d = {"down": (cx, cy + dy, cx, cy - dy), "up": (cx, cy - dy, cx, cy + dy),
                 "right": (cx + dx, cy, cx - dx, cy), "left": (cx - dx, cy, cx + dx, cy)}[str(a.get("direction", "down")).lower()]
            return "input swipe %d %d %d %d 300" % d
        if name == "type":
            return "input text " + self._text(a.get("text", ""))
        if name == "key":
            code = KEYS.get(str(a.get("name", "")).lower().replace(" ", "_"))
            return f"input keyevent {code}" if code else None
        if name == "open_app":
            pkg = APPS.get(str(a.get("name", "")).lower().strip())
            return (f"monkey -p {pkg} -c android.intent.category.LAUNCHER --pct-syskeys 0 1 > /dev/null 2>&1; echo ok") if pkg else None
        return None

    def act(self, h, name, args):
        try:
            if name == "fail":
                return Obs("done", self.snapshot(h), True, "")
            if name == "read_screen":
                return Obs(self._screen_table() or "(no elements)", self.snapshot(h), False, "")
            cmd = self._command(name, dict(args))
            if cmd is None:
                return Obs("", self.snapshot(h), False, f"unknown action or argument: {name} {args}")
            out = self.phone.shell(cmd)
            err = out.strip() if name != "open_app" and out.strip() and "Error" in out else ""
            self._hold_now()
            return Obs("done", self.snapshot(h), False, err)
        except Exception as e:  # noqa: BLE001
            return Obs("", h.get("png"), False, f"{type(e).__name__}: {e}")

    def observe(self, h):
        return Obs("", self.snapshot(h), False, "")

    def _screen_table(self) -> str:
        xml = self.phone.shell("uiautomator dump /sdcard/ui.xml > /dev/null 2>&1; cat /sdcard/ui.xml", timeout=30)
        try:
            root = ElementTree.fromstring(xml[xml.index("<?xml"):] if "<?xml" in xml else xml)
        except (ElementTree.ParseError, ValueError):
            return ""
        w, h = self.size or (720, 1348)
        rows = ["text\tkind\tposition\tflags"]
        for n in root.iter("node"):
            words = " / ".join(x for x in dict.fromkeys((n.get("text") or "", n.get("content-desc") or "")) if x)
            flags = ",".join(f for f in ("clickable", "checked", "selected", "focused") if n.get(f) == "true")
            if not words and "clickable" not in flags:
                continue
            m = re.findall(r"\d+", n.get("bounds") or "")
            if len(m) != 4:
                continue
            x, y = (int(m[0]) + int(m[2])) // 2, (int(m[1]) + int(m[3])) // 2
            if self.coords == "norm1000":
                x, y = round(x * 1000 / w), round(y * 1000 / h)
            rows.append(f"{words}\t{(n.get('class') or '').rsplit('.', 1)[-1]}\t({x}, {y})\t{flags}")
        return "\n".join(rows)

    def check(self, h, spec, final=False):
        try:
            return float(self.tasks[spec.id]["check"](self.phone.shell, spec.config))
        except Exception:  # noqa: BLE001
            return 0.0

    def snapshot(self, h):
        """The screen; a running phone is held for the instant of the dump (~25 ms each, every 200 ms of simulated time:
        2026-12-21, unheld, the phone ran 0.4 s ahead per action, 32 s over a call), counted in ``held_ms``."""
        hold = not self.paused and "return" in self.phone.qmp("stop")
        t0 = time.monotonic()
        try:
            png = self.phone.screendump()
        finally:
            if hold:
                self.phone.qmp("cont")
                self.held += (time.monotonic() - t0) * 1000
        if png and isinstance(h, dict):
            h["png"] = png
        return png or (h.get("png") if isinstance(h, dict) else None)

    def notify(self, h, sender, number, text):
        """A notification from ``sender`` (``cmd notification post``): Android shows it as a heads-up banner."""
        out = self.phone.shell(f"cmd notification post -S bigtext -t {shlex.quote(sender)} cue {shlex.quote(text)} 2>&1")
        return "error" not in out.lower()

    def _hold_now(self):
        """In lockstep, the phone is held as soon as an action is done: its picture, the reply and the backend's own
        pause go over HTTP after it (2026-12-21: ~0.3 s of the phone running per action, uncharged)."""
        if self.lockstep and not self.paused and self.self_held is None and "return" in self.phone.qmp("stop"):
            self.paused, self.self_held = True, time.monotonic()

    def pause(self, h):
        """QMP ``stop``: the vCPUs and the guest's virtual counter stop (``kvm-adjvtime``), so Android's clock holds."""
        self.lockstep = True
        if self.self_held is not None:  # (already held since the action ended: that time was ours)
            self.held += (time.monotonic() - self.self_held) * 1000
            self.self_held = None
            return True
        ok = "return" in self.phone.qmp("stop")
        self.paused = self.paused or ok
        return ok

    def resume(self, h):
        if self.self_held is not None:
            self.held += (time.monotonic() - self.self_held) * 1000
            self.self_held = None
        if "return" in self.phone.qmp("cont"):
            self.paused = False

    def held_ms(self, h):
        return self.held + ((time.monotonic() - self.self_held) * 1000 if self.self_held is not None else 0.0)

    def close(self, h):
        self.phone.stop()
        return False
