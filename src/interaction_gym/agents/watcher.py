"""Agents that see a video stream (e.g. a shared screen), hear the user's transcript and speak through a TTS:
``ScreenWatchAgent`` only watches; ``ScreenToolAgent`` also operates the page with tools."""

from __future__ import annotations

import base64
import hashlib
import json
import random
import re
import time

from ..core import AgentSpec, Chunk, Frame, Segment
from ..tools import CALL, ToolCall, ToolResult
from ..video import SCREEN, VideoFrame
from .cascaded import speakable
from .memory import Pictures, capped, cutoff

SILENT = "SILENT"
LOOK = ("(Your view of the caller's screen has changed: the image above is what it shows now. If something on it needs the "
        "caller's attention right now, say it in one short sentence. Otherwise reply with exactly " + SILENT + ".)")


# a sentence in which the agent narrates its own work ("I'll click...", "Let me open...", "I can see the menu")
NARRATION = re.compile(r"^\s*(?:ok(?:ay)?,?\s+|now,?\s+|next,?\s+|first,?\s+|then,?\s+)?(?:i'?ll|i will|i'm going to|i am going to|"
                       r"let me|let's|i can see|i see|i'm|i need to|i should|i will now|to do this)\b", re.I)


FILLER = re.compile(r"^\s*(?:great|good|perfect|excellent|ok(?:ay)?|alright|done|nice|got it|sure)\s*[.!]*\s*$", re.I)


def _asr(text: str) -> str:
    """Words as a streaming ASR gives them: lower case, no punctuation (the transcript's full stops would tell where a
    sentence ends, which an agent listening to a voice has to work out)."""
    return re.sub(r"[^\w\s'+%-]", " ", text.lower())


def quiet(text: str) -> str:
    """What is worth saying of the words that came with tool calls: the sentences that are not narration of the agent's
    own work (a question, something the caller asked to be told, a problem)."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())

    def keep(p: str) -> bool:
        if p.rstrip().endswith("?") or re.search(r"\d{3,}", p):  # a question; a number worth hearing (a code, a value)
            return True
        if FILLER.match(p):  # "Great!", "Perfect!", "Good."
            return False
        return not NARRATION.match(p)
    return " ".join(p for p in parts if p and keep(p)).strip()


def _image(png: bytes) -> dict:
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}


class ScreenWatchAgent:
    """Watches ``screen`` and listens. Two kinds of LLM round, each taking ``llm_ms`` of simulated time:

    - **reply**: when a user turn ends, answer it, with the screen as it is now;
    - **look**: when the screen has changed and the agent last looked at least ``look_ms`` ago (so at most
      ``1000 / look_ms`` looks per second, like sampling the video at that rate), decide whether to say something
      (anything but ``SILENT``).

    Only the newest picture goes to the model; earlier ones are dropped from the history (the words stay). No round
    starts while the user or the agent is talking; the agent stops when the user starts talking."""

    def __init__(self, spec: AgentSpec, llm, llm_ms: int = 800, look_ms: int = 1000, tts=None, voice: str = "aiden",
                 language: str = "English", screen: str = SCREEN, wps: float = 2.8):
        self.spec, self.llm, self.llm_ms, self.look_ms, self.tts, self.voice, self.language = spec, llm, llm_ms, look_ms, tts, voice, language
        self.screen, self.wps = screen, wps
        self.system, self.history, self.heard, self.inbox = "", [], {}, []
        self.frame: VideoFrame | None = None
        self.frame_t, self.looked_t, self.last_look, self.n, self.looks = -1, -1, -10**9, 0, 0
        self.speaking: Segment | None = None
        self.trace: list[dict] = []  # every round: when, kind, what it said (SILENT included)

    def describe(self) -> dict:
        return {"name": "vision LLM watching the screen" + (" (TTS out)" if self.tts else " (text)"), "kind": "cascaded" if self.tts else "text",
                "model": getattr(self.llm, "model", None), "hears": "the user's transcript (no ASR)", "sees": f"{self.screen} (newest frame, "
                f"at most one look per {self.look_ms} ms)", "llm_ms": self.llm_ms, "tts": getattr(self.tts, "model", None),
                "voice": self.voice if self.tts else None}

    async def act(self, t: int, obs: list[Frame]) -> list[Frame]:
        out = []
        for f in obs:
            if f.stream == "session":
                self.system = f.data.instructions
            elif f.stream == self.screen and isinstance(f.data, VideoFrame):
                self.frame, self.frame_t = f.data, f.t
            elif isinstance(f.data, Chunk):
                # it reads the user's words: a sound without words (a noise, a cough) neither stops it nor holds it up
                if f.data.text.strip() or f.data.id in self.heard:
                    if self.speaking is not None and t < self.speaking.end:  # the user is talking: stop, or never start
                        at = max(t, self.speaking.t0)
                        out.append(Frame(self.spec.out, at, self.speaking.cut(at)))
                        self.speaking = None
                    self.heard[f.data.id] = self.heard.get(f.data.id, "") + f.data.text
                if f.data.last and f.data.id in self.heard:
                    said = self.heard.pop(f.data.id).strip()
                    if said:
                        self.inbox.append(said)
        if self.heard or (self.speaking is not None and t < self.speaking.end):
            return out
        if self.inbox:
            words = " ".join(self.inbox)
            self.inbox = []
            self.history.append({"role": "user", "content": words})
            text = await self._round(t, "reply", None)
        elif self.frame is not None and self.frame_t > self.looked_t and t - self.last_look >= self.look_ms:
            text = await self._round(t, "look", LOOK)
            self.looks += 1
        else:
            return out
        if text:
            out.append(await self._say(t + self.llm_ms, text))
        return out

    async def _round(self, t: int, kind: str, note: str | None) -> str:
        msgs = [{"role": "system", "content": self.system}] + self.history
        if self.frame is not None:  # the newest picture, with the last user message (or a look's own note)
            parts = [_image(self.frame.png)]
            if note is None:
                last = msgs.pop()
                parts.append({"type": "text", "text": last["content"]})
                msgs.append({"role": "user", "content": parts})
            else:
                parts.append({"type": "text", "text": note})
                msgs.append({"role": "user", "content": parts})
        elif note is not None:
            msgs.append({"role": "user", "content": note})
        self.looked_t, self.last_look = self.frame_t, t
        raw = await self.llm.chat(msgs)
        text = speakable(raw or "")
        silent = kind == "look" and (not text or re.fullmatch(rf"\W*{SILENT}\W*", text, re.I) or SILENT in text.upper())
        self.trace.append({"t": t, "kind": kind, "frame_t": self.frame_t, "said": None if silent else text})
        if silent:
            return ""
        if kind == "look":  # a remark of its own: kept in the history as the agent's line
            self.history.append({"role": "user", "content": "(You looked at the caller's screen.)"})
        self.history.append({"role": "assistant", "content": text})
        return text

    async def _say(self, t0: int, text: str) -> Frame:
        self.n += 1
        if self.tts is not None:
            audio = await self.tts.synth(text, self.voice, None, language=self.language)
            seg = Segment(f"a{self.n}", t0, audio.dur_ms, audio, text=text)
        else:
            seg = Segment(f"a{self.n}", t0, max(400, int(len(text.split()) / self.wps * 1000)), text)
        self.speaking = seg
        return Frame(self.spec.out, t0, seg)


GLANCE = ("(Your screen has changed and you did not do it: the image above is what it shows now. If you need to act or "
          "say something now, do; otherwise reply with exactly " + SILENT + ".)")
NOW = "(The image above is your screen now.)"
TICK = ("(A regular look, every {s:g} s: the text above is the readout now, the image your screen now. If something needs "
        "doing now, do it; otherwise reply with exactly " + SILENT + ".)")
EARLY = ("(The caller is still speaking. So far you have heard: \"{heard}\". Do not wait for the end of the request: as "
         "soon as you can tell a useful first step — the app, settings page or menu it will need, a search to start — "
         "start moving, with tools only and saying nothing; you will hear the rest. Nothing that cannot be undone "
         "(deleting, sending, submitting, buying, overwriting a file) before you have heard all of it. If the next step "
         "needs a detail you have not heard yet, stop there and call no tool until it comes. If what you hear next does "
         "not fit what you started, change course at once. If no step is clear yet, call no tool. Never give up on it "
         "while you are still hearing it.)")
GIVE_UP = ("fail", "done", "finish", "give_up")  # tools an early round is not offered: a request half heard is not one to end
HOLD = ("(The caller has paused. If their words so far are clearly an unfinished sentence — they stopped mid-thought — "
        "say nothing and call no tool: they will go on. Otherwise answer.)")
MEMORY = ("(The images above are your screen as it streamed in, oldest first, each followed by its time; the last one is "
          "now. Only the last few seconds of the screen are kept.)")
STREAM = "(The images above are your screen as it streamed in since you last looked, oldest first; the last one is now.)"
GLANCE_STREAM = ("(Your screen has changed and you did not do it. If you need to act or say something now, do; otherwise reply "
                 "with exactly " + SILENT + ".)")


# This assistant's manners on a call where it works a shared screen: its own, whatever the environment (the session's
# instructions say only what is operated and how: the device, the tools). ``ScreenToolAgent(rules=...)`` replaces them.
RULES = (
    "You are an assistant on a voice call, working the caller's screen for them; the caller watches it. "
    "Do what the caller asks. Work quietly: an action needs no words. Speak only when you have something for the caller: "
    "an answer, a question, a problem, that their request is done, or what they asked you to tell them; in plain words "
    "(never mention tools, coordinates or element ids), one short sentence. "
    "If something you need is missing or unclear, ask instead of guessing. Before an action that cannot be undone "
    "(sending, submitting, paying, deleting), make sure it is what the caller wants, and give them a moment to look. Never "
    "do what the caller says they will do themselves. When the caller asks you something, answer as soon as you know; do "
    "not redo steps you have already done. "
    "Before you say a request is done, check its result (for a file: that it is saved where and as asked, with what was "
    "asked in it); if you cannot check it, say so instead. To set an exact value, type it into its field rather than "
    "clicking small up/down arrows. If an action has not changed the screen after a few tries, try another way. When you "
    "finish what they asked, tell them briefly.")


class ScreenToolAgent:
    """A tool-using vision LLM on a shared screen: it operates the page with the session's tools, sees the page as
    the video stream ``screen`` (or ``spec.video``, sampled at the agent's ``fps``), hears the user's transcript and speaks
    through a TTS. The other side may act on the same page.

    The stream comes in like audio: every distinct frame since the agent's last round is buffered (also while it is
    busy thinking) and goes with its next LLM call, oldest first, each with its time — so a banner that showed and went
    while it thought is still seen, late, as a streaming omni model would ingest it. ``max_frames`` caps a call's
    pictures (the newest are kept; the server's ``--limit-mm-per-prompt`` must allow as many); earlier calls' pictures
    are dropped from the history. ``quiet``: words that come with tool calls are said only where they are meant for the
    caller (``quiet``: narration such as "I'll click ..." is dropped; questions are kept); a reply without calls is said.

    Rounds, each taking ``llm_ms`` of simulated time (``"measured"``: as long as the LLM call, and the TTS of its words,
    really took — the agent as fast as it is; a ``SILENT`` glance too), during which it starts no other round (what
    arrives meanwhile waits for the next): at the end of a user turn; when all tool results are back; and
    a **glance** when the screen changed without the agent's doing (the other side acted) and it last glanced at least
    ``look_ms`` ago (reply ``SILENT`` to do nothing). Speech and actions are separate channels: a round's tool calls go
    out as soon as it is thought out, also while the agent is still speaking, and the next round may be thought while it
    speaks; its words queue behind any speech still playing. The agent is stepped every ``spec.chunk_ms`` (200 ms in the
    CUA demos), like a duplex model's time chunk. While the user
    is talking, the agent starts no new round, and stops (or never starts) speaking. ``keep_results``: only the newest
    so many tool results are sent in full (older pages are dropped from the history, like older pictures). ``rules``: its
    manners (``RULES``), put before the session's instructions (what it operates and how); "" for those alone.

    ``memory_ms`` (a short-term memory, for prompt caching): the history keeps every picture it was sent, in order,
    for at least ``memory_ms`` of simulated time; older ones go ``step_ms`` at a time (older tool results too). So
    between two steps the prompt only grows at its end and each call reads all of the last one from the cache; at a
    step it is written once more from the first dropped picture on. ``max_frames`` and ``keep_results`` then do not
    apply. With an LLM that uploads pictures (``ToolChat(upload=True)``) they are sent by file id, and deleted once
    out of the memory.

    ``tick_ms`` (a fixed rate): once the caller has asked, the agent is woken every ``tick_ms`` of simulated time (or
    when its last round ends, if that is later) with the current readout and picture — the harness calls ``tick_tool``
    (an action that only looks, e.g. ``wait`` with ``ms: 0``) for it — and acts or replies ``SILENT``. It is not offered
    ``tick_tool`` itself, and the results of its own calls do not wake it: they are in its history at the next tick —
    except those of ``tick_wakes`` (tools it asks something of, e.g. ``python``: it goes on thinking with the answer)."""

    def __init__(self, spec: AgentSpec, llm, llm_ms: int | str = 800, look_ms: int = 1000, max_rounds: int = 12, tts=None,
                 voice: str = "aiden", language: str = "English", screen: str = SCREEN, wps: float = 2.8, keep_results: int | None = None,
                 max_frames: int = 6, quiet: bool = False, early: bool = False, early_words: int = 3, early_ms: int = 400,
                 endpoint_ms: tuple | None = None, asr_like: bool = False, seed: int = 0, hold_unfinished: bool = False,
                 rules: str = RULES, memory_ms: int | None = None, step_ms: int = 5000, memory_frames: int | None = None,
                 wait_for_ask: bool = False, tick_ms: int | None = None, tick_tool: str = "wait", tick_wakes: tuple = (),
                 act_while_listening: bool = False):
        self.rules = rules
        self.tick_ms, self.tick_tool, self.next_tick, self.ticking = tick_ms, tick_tool, 0, None
        self.tick_wakes = tuple(tick_wakes)
        # a game: its work rounds go on while the caller talks (a player does not let go of the stick to listen); what
        # the caller says still comes in once they finish, as a reply round (2026-12-21: Tyrian, a caller shouting tips)
        self.act_while_listening = act_while_listening
        self.wait_for_ask, self.asked = wait_for_ask, False  # (no glances before the caller's first words)
        self.memory_ms, self.step_ms, self.memory_frames = memory_ms, step_ms, memory_frames
        self.pictures = Pictures(llm)
        self.shown_t = -1  # the newest picture in the history
        self.spec, self.llm, self.llm_ms, self.look_ms, self.max_rounds = spec, llm, llm_ms, look_ms, max_rounds
        self.quiet = quiet
        # semantic endpointing: while the user talks, act on what has been heard once it is a request (tools only, silent)
        self.early, self.early_words, self.early_ms = early, early_words, early_ms
        self.early_t, self.early_n, self.early_acted = -10**9, 0, set()
        # speaking after the user: not at once but after an endpointing gap drawn per user turn (mean, sd, min) in ms
        self.endpoint_ms, self.speak_after = endpoint_ms, 0
        self.rng = random.Random(seed)
        self.asr_like = asr_like  # the words as a streaming ASR gives them: lower case, no punctuation
        # this assistant's own manners: when the user pauses mid-sentence it waits for the rest instead of answering
        self.hold_unfinished = hold_unfinished
        self.max_frames = max_frames
        self.unseen: list[tuple[int, VideoFrame]] = []  # distinct frames since the last round, buffered like audio
        self.keep_results = keep_results
        self.tts, self.voice, self.language, self.screen, self.wps = tts, voice, language, screen, wps
        self.msgs, self.tools, self.pending, self.n, self.rounds = [], [], set(), 0, 0
        self.heard: dict[str, str] = {}
        self.inbox: list[str] = []
        self.speaking: Segment | None = None
        self.frame: VideoFrame | None = None
        self.frame_t, self.seen_t, self.glanced = -1, -1, -10**9
        self.own_t = -1  # the newest frame that came with one of its own results
        self.ready_t = 0  # the end of its last round: busy thinking until then
        self.trace: list[dict] = []

    def describe(self) -> dict:
        return {"name": "vision LLM + tools on a shared screen" + (" (TTS out)" if self.tts else " (text)"), "kind": "cascaded" if self.tts else "text",
                "model": getattr(self.llm, "model", None), "hears": "the user's transcript (no ASR)",
                "sees": f"{self.spec.video or self.screen} ({f'{self.spec.fps:g} frames/s, ' if self.spec.video else ''}every distinct frame since its last call, "
                + (f"all kept for {self.memory_ms / 1000:g}-{(self.memory_ms + self.step_ms) / 1000:g} s" if self.memory_ms is not None else f"at most {self.max_frames}")
                + f"; a glance when the other side changes it, at most one per {self.look_ms} ms)",
                "video": {"stream": self.spec.video or self.screen, "fps": self.spec.fps if self.spec.video else None, "max_frames": self.max_frames},
                "acts": "the session's tools", "llm_ms": self.llm_ms, "tts": getattr(self.tts, "model", None), "voice": self.voice if self.tts else None}

    async def act(self, t: int, obs: list[Frame]) -> list[Frame]:
        out, results = [], False
        for f in obs:
            if f.stream == "session":
                self.tools = [s.openai() for s in f.data.tools
                              if not (self.tick_ms and s.name == self.tick_tool)]  # (woken at a fixed rate: no waiting of its own)
                self.msgs = [{"role": "system", "content": "\n\n".join(x for x in (self.rules, f.data.instructions) if x)}]
            elif f.stream in (self.screen, self.spec.video) and isinstance(f.data, VideoFrame):
                if self.frame is not None and f.data.png == self.frame.png:  # sampled at its rate: the same picture again
                    continue
                self.frame, self.frame_t = f.data, f.t
                self.unseen.append((f.t, f.data))
                if self.memory_ms is not None:  # (uploaded now, while it waits for the next round)
                    self.pictures.prefetch(f.data.png)
                if f.data.note.startswith("agent:"):
                    self.own_t = f.t
            elif isinstance(f.data, Chunk):
                # it reads the user's words: a sound without words (a noise, a cough) neither stops it nor holds it up
                if f.data.text.strip() or f.data.id in self.heard:
                    if self.speaking is not None and t < self.speaking.end:  # the user is talking: stop, or never start
                        at = max(t, self.speaking.t0)
                        out.append(Frame(self.spec.out, at, self.speaking.cut(at)))
                        self.speaking = None
                    self.heard[f.data.id] = self.heard.get(f.data.id, "") + (_asr(f.data.text) if self.asr_like else f.data.text)
                if f.data.last and f.data.id in self.heard:
                    said = re.sub(r"\s+", " ", self.heard.pop(f.data.id)).strip()
                    self.early_n = len(" ".join(self.heard.values()).split())  # (new words are counted per turn)
                    if said:
                        self.inbox.append(("(the caller finished:) " + said) if f.data.id in self.early_acted else said)
                        end = f.data.t0 + f.data.dur
                        if self.endpoint_ms:  # the agent may speak only an endpointing gap after the user stops
                            mu, sd, lo = (tuple(self.endpoint_ms) + (150,))[:3]
                            self.speak_after = max(self.speak_after, end + max(lo, round(self.rng.gauss(mu, sd))))
            elif isinstance(f.data, ToolResult) and f.data.id == self.ticking:  # (the harness's look, for a tick)
                self.ticking = None
                self.msgs.append({"role": "user", "content": f"(t = {t / 1000:.2f} s) {f.data.content}", "_t": t, "_tick": True})
                results = "tick"
            elif isinstance(f.data, ToolResult) and f.data.id in self.pending:
                self.msgs.append({"role": "tool", "tool_call_id": f.data.id, "content": f.data.content, "_t": t})
                self.pending.discard(f.data.id)
                wakes = self.tick_ms and f.data.name in self.tick_wakes
                results = results if results in ("tick", "wake") else "wake" if wakes else True
        if self.early and self.heard and not self.pending and t >= self.ready_t:
            return out + await self._early(t, results)
        if self.pending or (self.heard and not self.act_while_listening) or t < self.ready_t:  # finish the tool round and the last round, and let the user finish talking, first
            return out
        if self.tick_ms and self.asked and not self.inbox:
            if results == "tick":
                kind = "tick"
            elif results == "wake" and self.rounds < self.max_rounds:  # (an answer it asked for: on with it, at once)
                kind = "results"
            else:
                if self.ticking is None and t >= self.next_tick:  # (time to look: the harness asks for the readout)
                    self.n += 1
                    self.ticking = f"c{self.n}"
                    self.next_tick = t + self.tick_ms
                    out.append(Frame(CALL["agent"], t, ToolCall(self.ticking, self.tick_tool, {"ms": 0})))
                return out
        else:
            kind = None
        if self.inbox:
            self.asked = True
            self.msgs += [{"role": "user", "content": u} for u in self.inbox]
            if self.hold_unfinished:
                self.msgs[-1] = {"role": "user", "content": self.msgs[-1]["content"] + "\n\n" + HOLD}
            self.inbox, self.rounds, kind = [], 0, "reply"
        elif kind in ("tick", "results"):
            pass
        elif results and self.rounds < self.max_rounds:
            kind = "results"
        elif (self.frame is not None and self.frame_t > self.seen_t and self.frame_t > self.own_t and t - self.glanced >= self.look_ms
              and not (self.speaking is not None and t < self.speaking.end) and (self.asked or not self.wait_for_ask)):
            kind = "glance"
            self.glanced = t
        if kind is None:
            return out
        self.rounds += 1
        t0 = time.monotonic()
        frames = self._take(t)
        r = await self.llm.complete(await self._prompt(kind, frames, t), self.tools)
        self.seen_t = self.frame_t
        shown = [ft for ft, _ in frames]
        text = speakable(r["content"] or "")
        ticked = kind == "tick" or (self.tick_ms and kind == "results")
        if (kind == "glance" or ticked) and (re.search(rf"\b{SILENT}\b", text, re.I) or not text) and not r["tool_calls"]:
            took = round((time.monotonic() - t0) * 1000)
            self.ready_t = t + (took if self.llm_ms == "measured" else self.llm_ms)
            self.trace.append({"t": t, "kind": kind, "frame_t": self.frame_t, "frames": shown, "said": None, "calls": [], "ms": took,
                               **({"usage": r["usage"]} if r.get("usage") else {})})
            return out
        if ticked or self.tick_ms:  # (woken at a fixed rate, it keeps to SILENT for a reply too: a tip it just follows)
            text = re.sub(rf"\b{SILENT}\b", "", text, flags=re.I).strip()
        if kind == "glance":
            text = re.sub(rf"\b{SILENT}\b", "", text, flags=re.I).strip()
            self.msgs.append({"role": "user", "content": "(Your screen changed: the caller did something on the page.)"})
        if self.quiet and r["tool_calls"]:  # working: only what is meant for the caller is said (the rest stays in its history)
            text = quiet(text)
        if self.heard:  # (act_while_listening: a round while the caller talks acts but does not talk over them)
            text = ""
        audio = await self.tts.synth(text, self.voice, None, language=self.language) if text and self.tts is not None else None
        took = round((time.monotonic() - t0) * 1000)
        self.trace.append({"t": t, "kind": kind, "frame_t": self.frame_t, "frames": shown, "said": text or None, "calls": [c["name"] for c in r["tool_calls"]],
                           "ms": took, **({"usage": r["usage"]} if r.get("usage") else {})})
        t_act = self.ready_t = t + (took if self.llm_ms == "measured" else self.llm_ms)
        # speech and actions are separate channels: the calls go out as soon as the round is thought out, whether or not
        # it is still speaking; its words follow any speech still playing
        t_out = max(t_act, self.speaking.end if text and self.speaking is not None else 0, self.speak_after if text else 0)
        msg = {"role": "assistant", "content": r["content"] or ""}
        if r["tool_calls"]:
            msg["tool_calls"] = []
            for c in r["tool_calls"]:
                self.n += 1
                call = ToolCall(f"c{self.n}", c["name"], c["arguments"] if isinstance(c["arguments"], dict) else {})
                msg["tool_calls"].append({"id": call.id, "type": "function", "function": {"name": call.name, "arguments": json.dumps(call.arguments)}})
                self.pending.add(call.id)
                out.append(Frame(CALL["agent"], t_act, call))
        self.msgs.append(msg)
        if text:
            self.n += 1
            if audio is not None:
                seg = Segment(f"a{self.n}", t_out, audio.dur_ms, audio, text=text)
            else:
                seg = Segment(f"a{self.n}", t_out, max(400, int(len(text.split()) / self.wps * 1000)), text)
            self.speaking = seg
            out.append(Frame(self.spec.out, t_out, seg))
        return out

    async def _early(self, t: int, results: bool) -> list[Frame]:
        """While the user is still talking: once enough new words came (or its own early calls' results), ask the model
        whether what has been heard is already a request to start on — tool calls only, nothing said."""
        heard = re.sub(r"\s+", " ", " ".join(self.heard.values())).strip()
        n = len(heard.split())
        if not results and (n - self.early_n < self.early_words or t - self.early_t < self.early_ms):
            return []
        self.early_t, self.early_n = t, n
        t0 = time.monotonic()
        frames = self._take(t)
        note = EARLY.format(heard=heard)
        msgs = await self._prompt("early", frames, t, note)
        last = msgs[-1] if msgs else {"role": None}
        if self.memory_ms is not None:
            pass  # (the note is already the last message, after the history)
        elif last["role"] == "user" and isinstance(last["content"], list):
            end = last["content"][-1]
            msgs[-1] = {"role": "user", "content": last["content"][:-1] + [{"type": "text", "text": end["text"] + "\n\n" + note}]}
        else:
            msgs.append({"role": "user", "content": note})
        if self.memory_ms is not None:  # the same tools as every round (they come before the history: another list misses the cache)
            r = await self.llm.complete(msgs, self.tools)
            r = {**r, "tool_calls": [c for c in r["tool_calls"] if c["name"] not in GIVE_UP]}
        else:
            r = await self.llm.complete(msgs, [x for x in self.tools if x.get("function", {}).get("name") not in GIVE_UP])
        took = round((time.monotonic() - t0) * 1000)
        t_act = self.ready_t = t + (took if self.llm_ms == "measured" else self.llm_ms)
        self.trace.append({"t": t, "kind": "early", "frame_t": self.frame_t, "frames": [ft for ft, _ in frames], "said": None,
                           "calls": [c["name"] for c in r["tool_calls"]], "ms": took, "heard": heard, **({"usage": r["usage"]} if r.get("usage") else {})})
        if not r["tool_calls"]:
            return []
        self.early_acted |= set(self.heard)
        self.msgs.append({"role": "user", "content": f"(the caller is still speaking; heard so far:) {heard}"})
        out, msg = [], {"role": "assistant", "content": "", "tool_calls": []}
        for c in r["tool_calls"]:
            self.n += 1
            call = ToolCall(f"c{self.n}", c["name"], c["arguments"] if isinstance(c["arguments"], dict) else {})
            msg["tool_calls"].append({"id": call.id, "type": "function", "function": {"name": call.name, "arguments": json.dumps(call.arguments)}})
            self.pending.add(call.id)
            out.append(Frame(CALL["agent"], t_act, call))
        self.msgs.append(msg)
        return out

    def _take(self, t: int) -> list[tuple[int, VideoFrame]]:
        """The frames for this call: those buffered since the last one (the newest ``max_frames``), or, with nothing new,
        the current picture. With a memory: all of them still in it, or, with nothing new, the current picture again
        (as seen now) only once the history no longer holds it."""
        if self.memory_ms is not None:
            cut = cutoff(t, self.memory_ms, self.step_ms)
            frames = [(ft, fr) for ft, fr in self.unseen if ft >= cut]
            self.pictures.forget_early({hashlib.sha1(fr.png).hexdigest() for _, fr in frames})
            if not frames and self.frame is not None and self.shown_t < cut:
                frames = [(t, self.frame)]
        else:
            frames = self.unseen[-self.max_frames:] if self.unseen else ([(self.frame_t, self.frame)] if self.frame is not None else [])
        self.unseen = []
        return frames

    async def _prompt(self, kind: str, frames: list[tuple[int, VideoFrame]], t: int, note: str | None = None) -> list[dict]:
        """This call's messages: with a memory (``agents.memory``), the frames join the history for good and the
        call's note follows it."""
        if self.memory_ms is None:
            return self._with_screen(kind, frames)
        if frames:
            self.msgs.append(await self.pictures.message([(ft, fr.png) for ft, fr in frames]))
            self.shown_t = max(ft for ft, _ in frames)
        cut = capped(self.msgs, cutoff(t, self.memory_ms, self.step_ms), self.step_ms, self.memory_frames)
        msgs, self.msgs = self.pictures.render(self.msgs, cut)
        if note is None:
            note = MEMORY + (" " + GLANCE_STREAM if kind == "glance" else "")
        return msgs + [{"role": "user", "content": note}]

    def _with_screen(self, kind: str, frames: list[tuple[int, VideoFrame]]) -> list[dict]:
        """The history for this call, with the frames since the last call (and, for a glance, its question) last."""
        ticks = [k for k, m in enumerate(self.msgs) if m.get("_tick")]
        old = set(ticks[: -(self.keep_results or 2)])  # (a fixed rate: only the newest readouts are kept)
        msgs = [{k: v for k, v in m.items() if not k.startswith("_")} for i, m in enumerate(self.msgs) if i not in old]
        if self.keep_results is not None:
            old = [k for k, m in enumerate(msgs) if m["role"] == "tool"][: -self.keep_results or None]
            for k in old:
                msgs[k] = {**msgs[k], "content": "(an earlier page; dropped: see the newest result)"}
        if not frames:
            if kind == "tick" and msgs and msgs[-1]["role"] == "user" and isinstance(msgs[-1]["content"], str):
                msgs[-1] = {"role": "user", "content": msgs[-1]["content"] + "\n\n" + TICK.format(s=self.tick_ms / 1000)}
            return msgs
        if len(frames) > 1:
            parts = [p for ft, fr in frames for p in ({"type": "text", "text": f"[screen at {ft / 1000:.1f} s]"}, _image(fr.png))]
            note = STREAM + (" " + GLANCE_STREAM if kind == "glance" else "")
        else:
            parts, note = [_image(frames[0][1].png)], GLANCE if kind == "glance" else TICK.format(s=self.tick_ms / 1000) if kind == "tick" else NOW
        if msgs and msgs[-1]["role"] == "user" and isinstance(msgs[-1]["content"], str):  # the user's words, with the pictures
            msgs[-1] = {"role": "user", "content": parts + [{"type": "text", "text": msgs[-1]["content"] + "\n\n" + note}]}
        else:
            msgs.append({"role": "user", "content": parts + [{"type": "text", "text": note}]})
        return msgs
