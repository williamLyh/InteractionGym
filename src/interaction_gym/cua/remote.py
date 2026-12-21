"""A CUA adapter in another process (its own Python, its own dependencies), over HTTP.

Benchmarks pin their own stacks (AndroidWorld: Python 3.11 with numpy 1.26; OSWorld: a VM plus its evaluator
libraries), so an adapter can run where its benchmark is installed and the episode talks to it:

    # where the benchmark is installed (only this package's source on the path, no other dependency):
    PYTHONPATH=/path/to/InteractionGym/src python -m interaction_gym.cua.remote androidworld --port 8030 [--kw key=value ...]
    # in the episode: the adapter "remote"
    cua.get("remote", url="http://localhost:8030")          # task/cua, tool/cua: env: remote, env_kw: {url: ...}

The protocol is one POST ``/call`` per adapter method, JSON in and out (``{"method": ..., "args": {...}}``); pictures
travel base64. The server runs every call on one thread, in order (devices and browsers want that); handles stay on
the server and are named by number.
"""

from __future__ import annotations

import base64
import json
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

from ..tools import ToolSpec
from .adapter import CUAEnv, Obs, Slot, TaskSpec, get, register


def _obs_out(o: Obs) -> dict:
    return {"text": o.text, "png": base64.b64encode(o.png).decode() if o.png else None, "ended": o.ended, "error": o.error, "ms": o.ms}


def _obs_in(d: dict) -> Obs:
    return Obs(d.get("text", ""), base64.b64decode(d["png"]) if d.get("png") else None, bool(d.get("ended")), d.get("error", ""), d.get("ms"))


def _changes_in(pairs: list) -> dict:
    return {tuple(p): v for p, v in pairs}


class Server:
    """Serves one adapter instance: ``Server(adapter).serve(port)``."""

    def __init__(self, adapter: CUAEnv):
        self.adapter, self.handles, self.next = adapter, {}, 0
        self.lock = threading.Lock()

    def call(self, method: str, a: dict) -> Any:
        env = self.adapter
        if method == "info":
            return {"name": env.name, "device": env.device, "chainable": env.chainable, "instructions_text": env.instructions_text,
                    "coords": getattr(env, "coords", "pixels"), "dump_paused": bool(getattr(env, "dump_paused", False)),
                    "tools": [{"name": t.name, "description": t.description, "parameters": t.parameters} for t in env.tools()],
                    "solution": hasattr(env, "solution")}
        if method == "task_ids":
            return env.task_ids()
        if method == "load":
            return env.load(a["task_id"], a.get("seed", 0)).as_dict()
        if method == "slots":
            return [s.as_dict() for s in env.slots(TaskSpec.from_dict(a["spec"]))]
        if method == "instruction_for":
            return env.instruction_for(TaskSpec.from_dict(a["spec"]), _changes_in(a["changes"]))
        if method == "solution":
            return [list(x) for x in env.solution(TaskSpec.from_dict(a["spec"]))]
        if method == "open":
            self.next += 1
            self.handles[self.next] = env.open([TaskSpec.from_dict(s) for s in a["specs"]], a.get("seed", 0))
            return self.next
        h = self.handles[a["h"]]
        if method == "act":  # timed here, so that the network to the episode is not counted
            t0 = time.monotonic()
            o = env.act(h, a["name"], a["args"])
            if o.ms is None:
                o.ms = (time.monotonic() - t0) * 1000
            return _obs_out(o)
        if method == "pause":
            return bool(env.pause(h))
        if method == "resume":
            return env.resume(h)
        if method == "held_ms":
            return float(env.held_ms(h))
        if method == "snapshot":
            png = env.snapshot(h)
            return base64.b64encode(png).decode() if png else None
        if method == "notify":
            return bool(env.notify(h, a["sender"], a["number"], a["text"]))
        if method == "observe":
            return _obs_out(env.observe(h))
        if method == "check_all":
            return [float(x) for x in env.check_all(h, [TaskSpec.from_dict(s) for s in a["specs"]], bool(a.get("final")))]
        if method == "check":
            return float(env.check(h, TaskSpec.from_dict(a["spec"]), bool(a.get("final"))))
        if method == "irreversible":
            return bool(env.irreversible(h, a["name"], a["args"], _obs_in(a["obs"])))
        if method == "close":
            env.close(self.handles.pop(a["h"]))
            return None
        raise ValueError(f"unknown method {method!r}")

    def serve(self, port: int, host: str = "127.0.0.1") -> None:
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                try:
                    with server.lock:
                        body, code = {"result": server.call(req["method"], req.get("args", {}))}, 200
                except Exception as e:  # the error goes back to the episode, the server stays up
                    import traceback
                    body, code = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-2000:]}, 500
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        print(f"cua adapter {self.adapter.name!r} on http://{host}:{port}/call", flush=True)
        HTTPServer((host, port), Handler).serve_forever()


class RemoteError(RuntimeError):
    pass


@register
class RemoteEnv(CUAEnv):
    """The client: an adapter served by ``Server`` at ``url``. ``timeout`` (s) per call (a VM's setup can be slow)."""

    name = "remote"

    def __init__(self, url: str = "http://127.0.0.1:8030", timeout: float = 600.0):
        self.url, self.timeout = url.rstrip("/"), timeout
        info = self._call("info")
        self.name, self.device, self.chainable, self.instructions_text = info["name"], info["device"], info["chainable"], info["instructions_text"]
        self.coords = info.get("coords", "pixels")
        self.dump_paused = bool(info.get("dump_paused", False))
        self._tools = [ToolSpec(t["name"], t["description"], t["parameters"]) for t in info["tools"]]
        if info.get("solution"):
            self.solution = lambda spec: [tuple(x) for x in self._call("solution", spec=spec.as_dict())]

    def _call(self, method: str, **args) -> Any:
        req = urllib.request.Request(self.url + "/call", json.dumps({"method": method, "args": args}).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read())["result"]
        except urllib.error.HTTPError as e:
            body = json.loads(e.read() or b"{}")
            raise RemoteError(f"{self.url} {method}: {body.get('error')}\n{body.get('trace', '')}") from None

    def task_ids(self):
        return self._call("task_ids")

    def load(self, task_id, seed=0):
        return TaskSpec.from_dict(self._call("load", task_id=task_id, seed=seed))

    def slots(self, spec):
        return [Slot.from_dict(s) for s in self._call("slots", spec=spec.as_dict())]

    def instruction_for(self, spec, changes):
        return self._call("instruction_for", spec=spec.as_dict(), changes=[[list(p), v] for p, v in changes.items()])

    def open(self, specs, seed=0):
        return self._call("open", specs=[s.as_dict() for s in specs], seed=seed)

    def tools(self):
        return list(self._tools)

    def act(self, h, name, args):
        return _obs_in(self._call("act", h=h, name=name, args=args))

    def observe(self, h):
        return _obs_in(self._call("observe", h=h))

    def check(self, h, spec, final=False):
        return self._call("check", h=h, spec=spec.as_dict(), final=final)

    def check_all(self, h, specs, final=False):
        return self._call("check_all", h=h, specs=[s.as_dict() for s in specs], final=final)

    def irreversible(self, h, name, args, obs):
        return self._call("irreversible", h=h, name=name, args=args, obs=_obs_out(obs)) if h is not None else False

    def pause(self, h):
        return self._call("pause", h=h)

    def resume(self, h):
        self._call("resume", h=h)

    def held_ms(self, h):
        """The adapter's own holds (``CUAEnv.held_ms``); 0 from a server that predates it."""
        if h is None:
            return 0.0
        try:
            return float(self._call("held_ms", h=h) or 0.0)
        except Exception:  # noqa: BLE001
            return 0.0

    def snapshot(self, h):
        b = self._call("snapshot", h=h)
        return base64.b64decode(b) if b else None

    def notify(self, h, sender, number, text):
        return self._call("notify", h=h, sender=sender, number=number, text=text)

    def close(self, h):
        self._call("close", h=h)


def main(argv=None) -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Serve a CUA adapter over HTTP (interaction_gym.cua.remote)")
    ap.add_argument("adapter")
    ap.add_argument("--port", type=int, default=8030)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--kw", nargs="*", default=[], help="adapter keyword arguments, key=value (JSON values allowed)")
    args = ap.parse_args(argv)
    kw = {}
    for item in args.kw:
        k, _, v = item.partition("=")
        try:
            kw[k] = json.loads(v)
        except json.JSONDecodeError:
            kw[k] = v
    Server(get(args.adapter, **kw)).serve(args.port, args.host)


if __name__ == "__main__":
    main()
