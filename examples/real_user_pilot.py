"""Pilot: a real recording as the user's first turn, the rest of the call in the same voice and the same room.

The first user turn is a wav file with its transcript; the later user turns are written by an LLM (or scripted) and
cloned from the recording; the recording's own noise floor continues under the whole call
(docs/notes/REAL_USER_AUDIO.md). The agent is a canned one, so the point is what the microphone track sounds like.

    # text-only timing (no TTS, no audio): check the trajectory fields
    uv run python examples/real_user_pilot.py --wav turn1.wav --text "are there any alarms for today"

    # with a cloning TTS (vLLM-Omni Qwen3-TTS Base, or anything that takes ref_audio) and the room off
    IG_CLONE_URL=http://host:8005/v1 IG_CLONE_MODEL=Qwen/Qwen3-TTS-12Hz-1.7B-Base \\
      uv run python examples/real_user_pilot.py --wav turn1.wav --text "..." --out pilot/

Writes the episode (JSON) and the microphone track (`mic.wav`) under ``--out``; prints the turns with their ``source``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path

from interaction_gym import AgentSpec, Env, Task
from interaction_gym.agents import CannedAgent
from interaction_gym.audio import Audio
from interaction_gym.clients import FakeSpeech, OpenAISpeech
from interaction_gym.traj import episode
from interaction_gym.user import ResponseDelay, ScriptSource, TurnTaking, UserSim, Voice

SR = 16000
FOLLOW_UPS = ["Move it to half past seven, and add a second one for tomorrow morning at six.",
              "Actually, cancel tomorrow's one. I won't need it after all."]
REPLIES = ["You have one alarm today, at seven in the evening.",
           "Done. Your alarm is now at seven thirty tonight, and a new one is set for six tomorrow morning.",
           "Cancelled. Only tonight's alarm remains."]


def voice() -> Voice:
    url, model = os.getenv("IG_CLONE_URL"), os.getenv("IG_CLONE_MODEL", "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    if url:
        clone = OpenAISpeech(url, model, sr=SR)
        return Voice(clone, clone=clone)
    return Voice(FakeSpeech(sr=SR))  # timing only: the cloned turns are silence on the continued floor


async def run(wav: str, text: str, follow_ups: list[str], real_bed: bool = True, acoustics=None):
    rec = Audio.read_wav(wav)
    if rec.sr != SR:
        rec = rec.resample(SR)
    turns = [{"audio": rec, "text": text}] + follow_ups
    user = UserSim(ScriptSource(turns), voice=voice(), listener=None, interrupt=None, behaviours=[],
                   timing=TurnTaking(response_delay=ResponseDelay(), yield_after_ms=None), real_bed=real_bed)
    spec = AgentSpec(chunk_ms=200, audio="user.audio", sr=SR)
    env = Env({"user": user}, spec, max_ms=60_000, end_idle_ms=3000, acoustics=acoustics)
    agent = CannedAgent(REPLIES, spec, reply_after=400)
    obs, mic = await env.reset(Task(id=Path(wav).stem, scenario={}), seed=0), []
    while not env.done and not env.truncated:
        obs, _, _ = await env.step(agent.act(env.t, obs))
        mic += [f.data for f in obs if f.stream == "user.audio"]
    track = mic[0]
    for m in mic[1:]:
        track = track + m
    return episode(env, "pilot"), track


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wav", required=True, help="the recorded first turn (mono 16-bit wav)")
    ap.add_argument("--text", required=True, help="its transcript")
    ap.add_argument("--follow", nargs="*", default=FOLLOW_UPS, help="the later user turns (scripted)")
    ap.add_argument("--no-bed", action="store_true", help="do not continue the recording's noise floor")
    ap.add_argument("--room", default=None, help="an acoustics room (e.g. kitchen); default: none, the recording's own")
    ap.add_argument("--out", default="pilot_out")
    a = ap.parse_args()
    ep, track = asyncio.run(run(a.wav, a.text, a.follow, real_bed=not a.no_bed, acoustics={"room": a.room} if a.room else None))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    track.write_wav(out / "mic.wav")
    (out / "episode.json").write_text(json.dumps(ep, ensure_ascii=False, indent=1))
    for t in ep["turns"]:
        print(f'{t["start_time"]:6d}-{t["end_time"]:6d} ms  {t["role"]:5s} {t.get("source", "-"):5s}  {t["text"]}')
    print("real turn:", ep["meta"]["user"].get("real_turn"))
    print("background:", [b.get("type") for b in ep["meta"].get("env", {}).get("background", ep["meta"].get("background", []))])
    print(f"wrote {out / 'mic.wav'} ({track.dur_ms / 1000:.1f} s) and {out / 'episode.json'}")


if __name__ == "__main__":
    main()
