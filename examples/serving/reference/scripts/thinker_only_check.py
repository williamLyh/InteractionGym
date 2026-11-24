"""Thinker-only (text-only) MiniCPM-o 4.5 duplex session check: lockstep + token trace against a Stage-0-only server.

Opens a session with modalities ["text"], clock "input" and trace_tokens true, streams speech + silence in 200 ms
appends (each after the previous acknowledgement) and checks: one acknowledgement per append, no audio deltas, at least
one response with a transcript, every traced unit has a thinker stage and none a talker stage, no unit settled by a
timeout. Exit code 0 when every check passes.
  python thinker_only_check.py --url ws://127.0.0.1:8767/v1/realtime?duplex=1 --model /path/MiniCPM-o-4_5 --wav a.wav b.wav
"""
from __future__ import annotations

import argparse, asyncio, base64, collections, json, sys, time, wave
from pathlib import Path

import websockets

APPEND_MS, SR = 200, 16_000


def _pcm(path: Path) -> bytes:
    with wave.open(str(path), "rb") as w:
        assert w.getframerate() == SR and w.getnchannels() == 1 and w.getsampwidth() == 2, path
        return w.readframes(w.getnframes())


def _program(wavs: list[Path], gap_s: float) -> list[bytes]:
    pcm = b"".join(_pcm(p) + bytes(int(gap_s * SR) * 2) for p in wavs)
    step = SR * APPEND_MS // 1000 * 2
    pcm += bytes((-len(pcm)) % step)
    return [pcm[i : i + step] for i in range(0, len(pcm), step)]


async def run(url: str, model: Path, chunks: list[bytes], tail_s: float) -> list[dict]:
    events: list[dict] = []
    acks = 0
    error = None
    cond = asyncio.Condition()
    async with websockets.connect(url, max_size=64 * 1024 * 1024) as ws:
        ref = base64.b64encode((model / "assets" / "HT_ref_audio.wav").read_bytes()).decode()
        await ws.send(json.dumps({"type": "session.update", "session": {
            "model": str(model), "modalities": ["text"], "input_audio_format": "pcm16",
            "audio": {"input": {"sample_rate_hz": SR}}, "turn_detection": None,
            "ref_audio": "data:audio/wav;base64," + ref,
            "extra_body": {"auto_response": True, "clock": "input", "trace_tokens": True}}}))

        async def reader():
            nonlocal acks, error
            async for raw in ws:
                ev = json.loads(raw)
                ev["_t"] = time.monotonic()
                if ev.get("type") == "response.output_audio.delta":
                    ev = {**ev, "delta_bytes": len(base64.b64decode(ev.get("delta", ""))), "delta": None}
                events.append(ev)
                async with cond:
                    if ev.get("type") == "input_audio_buffer.processed":
                        acks += 1
                    if ev.get("type") == "error":
                        error = ev
                    cond.notify_all()

        task = asyncio.create_task(reader())
        for n, pcm in enumerate(chunks, start=1):
            await ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm).decode(),
                                      "format": "pcm16", "sample_rate_hz": SR}))
            async with cond:
                await asyncio.wait_for(cond.wait_for(lambda: acks >= n or error is not None), 120)
            if error is not None:
                print("SERVER ERROR", error)
                break
        await asyncio.sleep(tail_s)
        await ws.send(json.dumps({"type": "session.close"}))
        task.cancel()
    return events


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--wav", nargs="+", required=True, type=Path)
    ap.add_argument("--gap-s", type=float, default=8.0)
    ap.add_argument("--tail-s", type=float, default=6.0)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    chunks = _program(a.wav, a.gap_s)
    t0 = time.monotonic()
    events = asyncio.run(run(a.url, a.model, chunks, a.tail_s))
    wall = time.monotonic() - t0
    if a.out:
        a.out.write_text("\n".join(json.dumps(e) for e in events))
    types_ = collections.Counter(e.get("type") for e in events)
    acks = [e for e in events if e.get("type") == "input_audio_buffer.processed"]
    units = [u for e in acks for u in e.get("units", [])]
    traces = [e for e in events if e.get("type") == "debug.unit_tokens"]
    stages = collections.Counter(s.get("stage") for t in traces for s in t.get("stages", []))
    text = "".join(e.get("delta") or "" for e in events if e.get("type") in ("response.output_text.delta", "response.output_audio_transcript.delta"))
    responses = types_.get("response.done", 0)
    checks = {
        "one ack per append": len(acks) == len(chunks),
        "no audio deltas": types_.get("response.output_audio.delta", 0) == 0,
        "at least one response with text": responses >= 1 and len(text) > 0,
        "units decided by the model (no timeouts)": bool(units) and not any(u.get("decision") == "timed_out" for u in units),
        "every traced unit has a thinker stage": bool(traces) and all(any(s.get("stage") == "thinker" for s in t.get("stages", [])) for t in traces),
        "no talker stage in the trace": stages.get("talker", 0) == 0,
        "traces precede their acknowledgement": all(
            any(ack.get("_t", 0) >= t.get("_t", 0) for ack in acks) for t in traces),
        "no server error": types_.get("error", 0) == 0,
    }
    print(json.dumps({"appends": len(chunks), "acks": len(acks), "units": len(units),
                      "decisions": dict(collections.Counter(u.get("decision") for u in units)),
                      "responses": responses, "text_chars": len(text), "text_head": text[:120],
                      "traces": len(traces), "trace_stages": dict(stages), "event_types": dict(types_),
                      "wall_s": round(wall, 1)}, ensure_ascii=False, indent=1))
    for k, v in checks.items():
        print(("PASS " if v else "FAIL ") + k)
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
