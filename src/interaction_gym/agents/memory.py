"""A short-term memory of pictures for prompt caching, shared by the assistant (``watcher.ScreenToolAgent``) and the
CUA caller's looks (``cua.caller.CUACaller``).

The history keeps every picture it was sent, in order, for at least ``memory_ms`` of simulated time; older ones go
``step_ms`` at a time (with older tool results). Between two steps the prompt only grows at its end, so each call
reads all of the last one from the cache (an explicit breakpoint at the end of the history: ``ToolChat(cache=True)``)
and writes only what is new; at a step it is written once more from the first dropped picture on. History messages
are chat messages with private keys: ``_frames`` (a message of pictures, each part with its time ``_t``) and ``_t`` (a
tool result's time)."""

from __future__ import annotations

import asyncio
import base64
import hashlib

DROPPED = "(an earlier page; dropped: see the newest screen)"


def cutoff(t: int, memory_ms: int, step_ms: int) -> int:
    """The oldest time the memory holds at ``t``: it moves ``step_ms`` at a time and keeps at least ``memory_ms``."""
    return (t - memory_ms) // step_ms * step_ms


def capped(history: list[dict], cut: int, step_ms: int, max_pictures: int | None) -> int:
    """``cut`` moved on a step at a time until the memory holds at most ``max_pictures`` (a model's context: a busy
    screen streams more distinct frames than a quiet one); None: no cap."""
    if max_pictures is None:
        return cut
    times = sorted(p["_t"] for m in history if m.get("_frames") for p in m["content"] if "_t" in p and p.get("type") != "text")
    while sum(1 for x in times if x >= cut) > max_pictures:
        cut += step_ms
    return cut


class Pictures:
    """Picture parts for one conversation: by file id when ``llm`` uploads pictures (``ToolChat(upload=True)``), each
    uploaded once and deleted once out of the memory; else inline."""

    def __init__(self, llm):
        self.llm = llm
        self.files: dict[str, str] = {}  # picture (sha1) -> file id (pictures in the history)
        self.early: dict[str, asyncio.Future] = {}  # picture (sha1) -> its upload, started when it arrived

    def prefetch(self, png: bytes) -> None:
        """Start uploading a picture now (it arrived), so the call that sends it need not wait for the upload."""
        if getattr(self.llm, "upload_images", False):
            h = hashlib.sha1(png).hexdigest()
            if h not in self.files and h not in self.early:
                self.early[h] = asyncio.ensure_future(self.llm.upload(png))

    async def part(self, png: bytes) -> dict:
        if not getattr(self.llm, "upload_images", False):
            return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}
        h = hashlib.sha1(png).hexdigest()
        if h not in self.files:
            up = self.early.pop(h, None)
            try:
                self.files[h] = await up if up is not None else await self.llm.upload(png)
            except Exception:  # noqa: BLE001 — (an early upload that failed: once more now)
                self.files[h] = await self.llm.upload(png)
        return {"type": "image_file", "file_id": self.files[h]}

    def forget_early(self, keep: set[str]) -> None:
        """Early uploads of pictures that will not be sent (``keep``: the hashes still to come): deleted."""
        for h in [h for h in self.early if h not in keep]:
            up = self.early.pop(h)
            up.add_done_callback(lambda f: f.exception() is None and asyncio.ensure_future(self.llm.delete(f.result())))

    async def message(self, frames: list[tuple[int, bytes]], text=lambda ft: f"[screen at {ft / 1000:.1f} s]") -> dict:
        """A history message of pictures, each followed by its time (so the message ends in text: a breakpoint can sit there)."""
        pics = await asyncio.gather(*(self.part(png) for _, png in frames))
        parts = [p for (ft, _), pic in zip(frames, pics) for p in ({**pic, "_t": ft}, {"type": "text", "text": text(ft), "_t": ft})]
        return {"role": "user", "content": parts, "_frames": True}

    def render(self, history: list[dict], cut: int) -> tuple[list[dict], list[dict]]:
        """(the messages to send, the history still in memory): pictures before ``cut`` gone, older tool results
        shortened, private keys stripped; uploads no longer in use deleted."""
        out, kept, live = [], [], set()
        for m in history:
            if m.get("_frames"):
                parts = [p for p in m["content"] if p.get("_t", cut) >= cut]
                if not parts:
                    continue
                live |= {p["file_id"] for p in parts if p.get("type") == "image_file"}
                out.append({"role": m["role"], "content": [{k: v for k, v in p.items() if k != "_t"} for p in parts]})
                kept.append({**m, "content": parts})
                continue
            if m.get("role") == "tool" and m.get("_t", cut) < cut:
                out.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": DROPPED})
            else:
                out.append({k: v for k, v in m.items() if not k.startswith("_")})
            kept.append(m)
        for h, fid in [(h, fid) for h, fid in self.files.items() if fid not in live]:
            del self.files[h]
            asyncio.ensure_future(self.llm.delete(fid))
        return out, kept
