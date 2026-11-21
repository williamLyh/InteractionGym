"""Render a user clip and an agent clip through the room (``interaction_gym.acoustics``), to listen to and to check.

The two clips are laid on one timeline (the user speaks, the agent answers ``--gap-ms`` after the user's last
sample) and rendered as:

- ``user_dry.wav`` / ``agent_dry.wav``: the two channels as synthesised, on the shared timeline;
- ``user_at_mic.wav``: the user's channel as the device microphone hears it (reverb, onsets unchanged);
- ``agent_at_user.wav``: the agent's channel as the user hears it from the device's loudspeaker (loudspeaker colouring
  + reverb), the post-hoc counterpart for the agent;
- ``mic.wav``: what the agent receives: the user at the mic + the echo of its own playback (``--echo-ser``; omit for a
  headset) + the episode background (``--surroundings``; omit for none);
- ``stats.json``: RT60 / DRR / C50 of the user-to-mic and speaker-to-mic responses, the placement, the levels.

    uv run --extra acoustics python scripts/room_acoustics.py --user u.wav --agent a.wav --out out/room --echo-ser 0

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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--user", required=True, help="the user's clip (TTS output), mono WAV")
    ap.add_argument("--agent", help="the agent's clip, mono WAV (optional)")
    ap.add_argument("--out", required=True, help="output directory")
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

    room, pl = A.LIVING_ROOM, A.PLACEMENT
    user_t.write_wav(out / "user_dry.wav")
    user_mic = A.reverberate(user_t, room, pl.user, pl.mic, tail=False, seed=args.seed)
    user_mic.write_wav(out / "user_at_mic.wav")
    noise = None
    if args.surroundings:
        spec = background_spec(None, args.surroundings, bank="synthetic")
        bg = render_background(spec, sr, args.seed)
        if bg is not None:
            noise = Audio(array("h", (max(-32768, min(32767, round(x))) for x in bg.slice(0, round(total * 1000 / sr)))), sr)
    if agent_t is not None:
        agent_t.write_wav(out / "agent_dry.wav")
        A.reverberate(A.loudspeaker(agent_t), room, pl.speaker, pl.user, tail=False, seed=args.seed).write_wav(out / "agent_at_user.wav")
    mic = A.mic_track(user_t, agent_t, room, pl, echo_ser_db=args.echo_ser, noise=noise, seed=args.seed)
    mic.write_wav(out / "mic.wav")

    stats = {
        "room": room.name, "placement": vars(pl),
        "user_to_mic": A.rir_stats(A.rir(room, pl.user, pl.mic, sr, args.seed), sr),
        "speaker_to_mic": A.rir_stats(A.rir(room, pl.speaker, pl.mic, sr, args.seed), sr),
        "echo_ser_db": args.echo_ser, "surroundings": args.surroundings,
        "levels_dbfs": {"user_dry": active_level(user), "user_at_mic": active_level(user_mic), "mic": active_level(mic)},
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
