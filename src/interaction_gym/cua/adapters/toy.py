"""A toy phone (contacts, messages, alarms) in pure Python: the template for a CUA adapter, and the one the tests use.

A real adapter wraps a benchmark's machine instead (``androidworld``, ``osworld``, ``workarena``); the contract is the
same: tasks with a config the checker reads, actions, the screen after each, and ``check(handle, spec)`` that judges
the current state against any config of the task.
"""

from __future__ import annotations

import copy
import struct
import zlib

from ...tools import ToolSpec
from ..adapter import CUAEnv, Obs, TaskSpec, register

TASKS = {
    "add_contact": ("Add a contact named Alice Smith with the phone number 555-0101.", {"name": "Alice Smith", "phone": "555-0101"}),
    "message": ("Send a message to Bob saying 'Running ten minutes late'.", {"to": "Bob", "text": "Running ten minutes late"}),
    "alarm": ("Set an alarm for 07:30 on 2026-12-18.", {"time": "07:30", "date": "2026-12-18"}),
}
CONTACTS = ["Bob", "Rob", "Carol"]


def png(seed: bytes, w: int = 8, h: int = 8) -> bytes:
    """A tiny PNG whose colour follows ``seed`` (so a changed screen is a changed picture)."""
    c = zlib.crc32(seed)
    rgb = bytes([c & 255, (c >> 8) & 255, (c >> 16) & 255])
    raw = b"".join(b"\x00" + rgb * w for _ in range(h))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


@register
class ToyPhone(CUAEnv):
    name, device, chainable = "toy", "phone", True
    instructions_text = ("Actions: open_app(app) with app one of contacts, messages, clock; type(field, text) into a field of the "
                         "open app; tap(button) on a button of the open app (save, send). Each returns the screen as text.")

    def task_ids(self):
        return list(TASKS)

    def load(self, task_id, seed=0):
        text, cfg = TASKS[task_id]
        return TaskSpec(self.name, task_id, text, copy.deepcopy(cfg))

    def open(self, specs, seed=0):
        return {"app": "home", "fields": {}, "contacts": [{"name": n, "phone": ""} for n in CONTACTS], "sent": [], "alarms": []}

    def tools(self):
        s = lambda **p: {"type": "object", "properties": {k: {"type": "string"} for k in p}, "required": list(p)}  # noqa: E731
        return [ToolSpec("open_app", "Open an app.", s(app=1)), ToolSpec("type", "Type text into a field.", s(field=1, text=1)),
                ToolSpec("tap", "Tap a button.", s(button=1))]

    FIELDS = {"contacts": ("name", "phone"), "messages": ("to", "text"), "clock": ("time", "date")}

    def notify(self, h, sender, number, text):
        h["banner"] = f"{sender}: {text}"  # a notification banner, until the next action
        return True

    def act(self, h, name, args):
        h.pop("banner", None)
        if name == "open_app":
            if args.get("app") not in self.FIELDS:
                return self._obs(h, f"no app {args.get('app')!r}")
            h["app"], h["fields"] = args["app"], {}
        elif name == "type":
            if args.get("field") not in self.FIELDS.get(h["app"], ()):
                return self._obs(h, f"no field {args.get('field')!r} here")
            h["fields"][args["field"]] = args.get("text", "")
        elif name == "tap":
            f, b = h["fields"], args.get("button")
            if h["app"] == "contacts" and b == "save":
                h["contacts"].append({"name": f.get("name", ""), "phone": f.get("phone", "")})
            elif h["app"] == "messages" and b == "send":
                h["sent"].append({"to": f.get("to", ""), "text": f.get("text", "")})
            elif h["app"] == "clock" and b == "save":
                h["alarms"].append({"time": f.get("time", ""), "date": f.get("date", "")})
            else:
                return self._obs(h, f"no button {b!r} here")
            h["fields"] = {}
        else:
            return self._obs(h, f"unknown action {name}")
        return self._obs(h)

    def observe(self, h):
        return self._obs(h)

    def _obs(self, h, error=""):
        text = f"app: {h['app']}; fields: {h['fields']}; contacts: {[c['name'] for c in h['contacts']]}; sent: {len(h['sent'])}"
        if h.get("banner"):
            text += f"; notification: {h['banner']}"
        return Obs(text, png(repr(sorted(h.items())).encode()), False, error)

    def check(self, h, spec, final=False):
        c = spec.config
        if spec.id == "add_contact":
            return float(any(x["name"] == c["name"] and x["phone"] == c["phone"] for x in h["contacts"]))
        if spec.id == "message":
            return float(any(x["to"] == c["to"] and x["text"] == c["text"] for x in h["sent"]))
        return float(any(x["time"] == c["time"] and x["date"] == c["date"] for x in h["alarms"]))

    def solution(self, spec):
        """The actions that do the task (for ``agent/cua_script``)."""
        c = spec.config
        app, fields, button = {"add_contact": ("contacts", ("name", "phone"), "save"), "message": ("messages", ("to", "text"), "send"),
                               "alarm": ("clock", ("time", "date"), "save")}[spec.id]
        return ([("open_app", {"app": app})] + [("type", {"field": f, "text": c[f]}) for f in fields]
                + [("tap", {"button": button})])

    def irreversible(self, h, name, args, obs):
        return name == "tap" and args.get("button") == "send"
