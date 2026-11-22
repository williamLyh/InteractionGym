"""Render a user clip and an agent clip through a room (``interaction_gym.acoustics``), to listen to and to check.

The two clips are laid on one timeline (the user speaks, the agent answers ``--gap-ms`` after the user's last
sample). Written to ``--out``:

- ``user_dry.wav`` / ``agent_dry.wav``: the two channels as synthesised, on the shared timeline;
- per scene (``<room>/`` or ``<room>-<user spot>/``):
  - ``user_at_mic.wav``: the user's channel as the device microphone hears it (reverb; onsets unchanged);
  - ``agent_at_user.wav``: the agent's channel as the user hears it from the device's loudspeaker;
  - ``mic.wav``: what the agent receives: the user at the mic + the echo of its own playback (``--echo-ser``; omit
    for a headset) + the background (``--surroundings``; omit for none);
  - ``stats.json``: the scene (``RoomMic.spec``: positions, path, RT60 / DRR / C50) and the levels.

    uv run --extra acoustics python scripts/room_acoustics.py --user u.wav --agent a.wav --out out/room \\
        --room living_room --at sofa --echo-ser 0
    ... --all-rooms                       # every sample room at its default spots
    ... --room living_room --walk kitchen@0,sofa@4000   # the user walks from the kitchen to the sofa
    ... --room living_room --device held  # a phone in the user's hand
    ... --rooms-json rooms.json           # real rooms (scripts/swiss_dwellings_rooms.py), each with a plan.svg

Clips: mono 16-bit WAV, any rate (resampled to ``--sr``); convert an MP3 first (``ffmpeg -i x.mp3 -ac 1 x.wav``).
"""

from __future__ import annotations

import argparse
import json
from array import array
from pathlib import Path

from interaction_gym import acoustics as A
from interaction_gym.audio import Audio, active_level, normalize_level, trim_silence
from interaction_gym.soundscape import SPEECH_DBFS, background_spec, render_background


def place(a: Audio, at: int, total: int) -> Audio:
    """``a`` starting ``at`` samples into an otherwise silent track of ``total`` samples."""
    s = array("h", bytes(2 * total))
    s[at: at + len(a)] = a.samples
    return Audio(s, a.sr)


def walk(spec: str) -> list[tuple[int, str]]:
    """``kitchen@0,sofa@4000`` -> ``[(0, "kitchen"), (4000, "sofa")]``."""
    out = []
    for part in spec.split(","):
        spot, _, t = part.partition("@")
        out.append((int(t or 0), spot))
    return out


def render(out: Path, mic: A.RoomMic, user_t: Audio, agent_t: Audio | None, noise: Audio | None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    user_mic = mic.render_tracks(user_t)
    user_mic.write_wav(out / "user_at_mic.wav")
    if agent_t is not None:
        ear = mic.path[-1][1]
        A.reverberate(A.loudspeaker(agent_t), mic.room, mic.speaker, ear, tail=False, seed=mic.seed).write_wav(out / "agent_at_user.wav")
    full = mic.render_tracks(user_t, agent_t, noise)
    full.write_wav(out / "mic.wav")
    stats = {**mic.spec(), "surroundings_noise": noise is not None,
             "levels_dbfs": {"user_dry": active_level(user_t), "user_at_mic": active_level(user_mic), "mic": active_level(full)}}
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--user", required=True, help="the user's clip (TTS output), mono WAV")
    ap.add_argument("--agent", help="the agent's clip, mono WAV (optional)")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--room", default=A.LIVING_ROOM.name, choices=sorted(A.ROOMS))
    ap.add_argument("--all-rooms", action="store_true", help="every sample room, at its default spots")
    ap.add_argument("--rooms-json", type=Path, default=None,
                    help="rooms as data (e.g. scripts/swiss_dwellings_rooms.py's output): every one, at its default spots")
    ap.add_argument("--device", default=None, help="a spot of the room, or 'held' (a phone in the user's hand)")
    ap.add_argument("--at", default=None, help="the user's spot (default: the room's)")
    ap.add_argument("--walk", default=None, help="the user's path: spot@ms,spot@ms,... (overrides --at)")
    ap.add_argument("--sr", type=int, default=16000)
    ap.add_argument("--gap-ms", type=int, default=300, help="from the end of the user's clip to the agent's start")
    ap.add_argument("--echo-ser", type=float, default=None, help="signal-to-echo ratio in dB (hands-free); omit: headset")
    ap.add_argument("--surroundings", default=None, help="background as in soundscape (quiet, home, office, car, cafe, street)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sr = args.sr
    user = normalize_level(trim_silence(Audio.read_wav(args.user).resample(sr)), SPEECH_DBFS)
    agent = normalize_level(trim_silence(Audio.read_wav(args.agent).resample(sr)), SPEECH_DBFS) if args.agent else None
    lead, gap, tail = round(0.3 * sr), round(args.gap_ms * sr / 1000), sr  # 0.3 s before, 1 s after: room for the tail
    start_agent = lead + len(user) + gap
    total = start_agent + (len(agent) if agent else 0) + tail
    user_t = place(user, lead, total)
    agent_t = place(agent, start_agent, total) if agent else None
    user_t.write_wav(out / "user_dry.wav")
    if agent_t is not None:
        agent_t.write_wav(out / "agent_dry.wav")
    noise = None
    if args.surroundings:
        bg = render_background(background_spec(None, args.surroundings, bank="synthetic"), sr, args.seed)
        if bg is not None:
            noise = Audio(array("h", (max(-32768, min(32767, round(x))) for x in bg.slice(0, round(total * 1000 / sr)))), sr)

    scenes = []
    if args.rooms_json:
        for d in json.loads(args.rooms_json.read_text()):
            scenes.append((d["name"], A.RoomMic(d, args.device, args.at, None, args.echo_ser, sr, args.seed)))
            if args.walk:
                try:
                    scenes.append((d["name"] + "-walk", A.RoomMic(d, args.device, walk(args.walk), None, args.echo_ser, sr, args.seed)))
                except KeyError as e:  # this room has no such spot
                    print(f"{d['name']}: no walk ({e})")
    elif args.all_rooms:
        scenes = [(r, A.RoomMic(r, args.device, None, None, args.echo_ser, sr, args.seed)) for r in sorted(A.ROOMS)]
    else:
        user_at = walk(args.walk) if args.walk else args.at
        name = args.room + ("-walk" if args.walk else f"-{args.at}" if args.at else "") + (f"-{args.device}" if args.device else "")
        scenes = [(name, A.RoomMic(args.room, args.device, user_at, None, args.echo_ser, sr, args.seed))]
    suffix = (f"-echo{args.echo_ser:g}" if args.echo_ser is not None else "") + (f"-{args.surroundings}" if noise else "")
    summary = {}
    for name, mic in scenes:
        name += suffix
        st = render(out / name, mic, user_t, agent_t, noise)
        (out / name / "plan.svg").write_text(A.plan_svg(st))
        summary[name] = st["user_to_mic"]
        print(f"{name:28s} {st['user_to_mic']}")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
