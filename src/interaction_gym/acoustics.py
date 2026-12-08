"""Room acoustics for the env: the agent's microphone in a room, by RealEcho (github.com/williamLyh/RealEcho).

RealEcho does the acoustics (rooms with materials and named spots, impulse responses, a scene rendered window by
window with a moving talker and the echo of the device's loudspeaker, the scene's drawing). This module puts it on
the gym's ``Audio`` and level conventions:

- ``scene`` / ``RoomMic``: one episode's scene (``Env`` with ``acoustics`` renders the microphone through it, see
  ``core._room_mix``); ``render_tracks``: the same post-hoc on whole ``Audio`` tracks;
- ``reverberate`` / ``echo`` / ``loudspeaker`` / ``mic_track`` / ``mix``: post-hoc on ``Audio`` with one placement;
- ``Room``, ``ROOMS``, ``rir``, ``rir_stats``, ``plan_svg``: RealEcho's, re-exported.

Levels: the user's voice keeps its level through the room, so ``soundscape``'s SNRs keep their reference
(``SPEECH_DBFS``); the echo's signal-to-echo ratio is against the same nominal speech level.

Needs the ``acoustics`` extra (``realecho``); the rest of the package does not.
"""

from __future__ import annotations

from array import array

from .audio import Audio, active_level, gain
from .soundscape import SPEECH_DBFS

try:
    import numpy as np
    import realecho as _re
    from realecho import (LIVING_ROOM, PLACEMENT, ROOMS, SR, STEP_M, Placement, Room, RoomMic, direct_index, edc_db,
                          plan_svg, rir, rir_stats, room, scene)
except ImportError as e:  # pragma: no cover - depends on the extra
    raise ImportError("interaction_gym.acoustics needs the 'acoustics' extra (realecho): "
                      "pip install 'interaction-gym[acoustics]'") from e

assert _re.REF_DBFS == SPEECH_DBFS, "RealEcho's nominal speech level must be the soundscape's"

__all__ = ["LIVING_ROOM", "PLACEMENT", "ROOMS", "ROOM_FOR_SURROUNDINGS", "SR", "STEP_M", "Placement", "Room", "RoomMic",
           "direct_index", "echo", "edc_db", "loudspeaker", "mic_track", "mix", "plan_svg", "render_tracks", "reverberate",
           "rir", "rir_stats", "room", "room_for", "scene"]

# the room for where the user is calling from (the persona's ``surroundings``), for ``acoustics.room: "auto"``: a home
# is one of the bank's furnished living rooms, kitchens or bedrooms (the kind drawn by the seed; nobody calls from the
# bathroom by default), a quiet caller is in one of its bedrooms, the rest RealEcho's sample rooms of that kind; a
# street has no room: the roofless courtyard stands for outdoors between facades
ROOM_FOR_SURROUNDINGS = {"quiet": "procthor:bedroom", "home": ("procthor:living", "procthor:kitchen", "procthor:bedroom"),
                         "office": "open_office", "car": "car", "cafe": "cafe", "street": "courtyard"}


def room_for(surroundings: str | None, seed: int = 0) -> str:
    """The room spec for a persona's ``surroundings`` (``ROOM_FOR_SURROUNDINGS``; where several kinds fit, one drawn by
    ``seed``; unknown or None: any bank room)."""
    import random

    spec = ROOM_FOR_SURROUNDINGS.get(surroundings or "", "procthor")
    return spec if isinstance(spec, str) else random.Random(f"room:{seed}").choice(spec)


def _to_np(audio: Audio):
    return np.frombuffer(audio.samples.tobytes(), dtype=np.int16).astype(np.float64)


def _from_np(x, sr: int) -> Audio:
    return Audio(array("h", np.clip(np.round(x), -32768, 32767).astype(np.int16).tobytes()), sr)


def _headroom(y) -> float:
    """A scale that keeps ``y`` inside int16 before the level is set (``gain`` then peak-limits)."""
    peak = float(np.abs(y).max()) if len(y) else 0.0
    return 1.0 if peak <= 32000 else 32000 / peak


def reverberate(audio: Audio, room_: Room | str = LIVING_ROOM, src=PLACEMENT.user, rcv=PLACEMENT.mic,
                tail: bool = True, keep_level: bool = True, seed: int = 0) -> Audio:
    """``audio`` as heard at ``rcv`` when played at ``src`` (``realecho.reverberate``): onsets unchanged; ``tail``:
    keep the reverb past the end; ``keep_level``: the same active-speech level, peak-limited at -1 dBFS."""
    if not len(audio):
        return audio
    y = _re.reverberate(_to_np(audio), audio.sr, room_, src, rcv, tail=tail, keep_level=False, seed=seed)
    out = _from_np(y * _headroom(y), audio.sr)
    if keep_level:
        lv_in, lv_out = active_level(audio), active_level(out)
        if lv_in is not None and lv_out is not None:
            out = gain(out, lv_in - lv_out)
    return out


def loudspeaker(audio: Audio) -> Audio:
    """``audio`` through a small device loudspeaker (``realecho.loudspeaker``)."""
    return audio if not len(audio) else _from_np(_re.loudspeaker(_to_np(audio), audio.sr), audio.sr)


def echo(agent: Audio, room_: Room | str = LIVING_ROOM, placement: Placement = PLACEMENT, ser_db: float = 0.0,
         delay_ms: int = 0, seed: int = 0) -> Audio:
    """The agent's track as the device microphone picks it up from the device's loudspeaker, ``ser_db`` below
    nominal speech (``realecho.echo``). Same length as ``agent``."""
    if not len(agent):
        return agent
    return _from_np(_re.echo(_to_np(agent), agent.sr, room_, placement, ser_db, SPEECH_DBFS, delay_ms, seed), agent.sr)


def mix(*tracks: Audio) -> Audio:
    """The sum of ``tracks`` (same rate), as long as the longest, clipped to int16."""
    tracks = [t for t in tracks if t is not None and len(t)]
    if not tracks:
        return Audio(array("h"), SR)
    sr = tracks[0].sr
    assert all(t.sr == sr for t in tracks), "mix: tracks at different rates"
    y = np.zeros(max(len(t) for t in tracks))
    for t in tracks:
        y[: len(t)] += _to_np(t)
    return _from_np(y, sr)


def mic_track(user: Audio, agent: Audio | None = None, room_: Room | str = LIVING_ROOM, placement: Placement = PLACEMENT,
              echo_ser_db: float | None = None, noise: Audio | None = None, seed: int = 0) -> Audio:
    """The device microphone over one episode, post-hoc: the user's track reverberated from ``placement.user``, the
    agent's echoed when ``echo_ser_db`` is set (None: a headset), plus ``noise`` as it is. As long as ``user``."""
    parts = [reverberate(user, room_, placement.user, placement.mic, tail=False, seed=seed)]
    if agent is not None and echo_ser_db is not None:
        parts.append(echo(agent, room_, placement, echo_ser_db, seed=seed))
    if noise is not None:
        parts.append(noise)
    return mix(*parts)[: len(user)]


def render_tracks(mic: RoomMic, user: Audio, agent: Audio | None = None, noise: Audio | None = None) -> Audio:
    """``mic.render_tracks`` on ``Audio`` (at the scene's rate): whole tracks to the microphone's track."""
    to = lambda a: None if a is None else _to_np(a)
    return _from_np(mic.render_tracks(_to_np(user), to(agent), to(noise)), mic.sr)
