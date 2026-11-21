"""Room acoustics: a voice as a microphone across the room hears it (reverb), and the agent's own playback leaking
from the device's loudspeaker back into its microphone (echo).

- ``Room``: a floor plan (a polygon, metres, anticlockwise) extruded to a ceiling height, with a material per wall
  and for the floor and ceiling (names from pyroomacoustics' database, octave bands 125 Hz - 8 kHz). ``LIVING_ROOM``
  is the one plan for now: an L-shaped living room with an open kitchen nook and a window wall.
- ``rir``: the impulse response from a point to a point, by pyroomacoustics' hybrid simulator (image sources for the
  early reflections, ray tracing for the tail, air absorption). Cached per (room, source, receiver, rate).
- ``reverberate``: a recording (TTS output, user or agent) convolved with a room response. Post-hoc, on a whole
  track: the direct path is put back where the dry onset was (timestamps and labels are unchanged) and the active
  speech level is kept (so ``soundscape``'s SNRs keep their reference, ``SPEECH_DBFS``).
- ``echo``: the agent's track as the device's microphone picks it up from the device's own loudspeaker: a small
  loudspeaker's band and soft clipping, the speaker-to-mic response (propagation delay kept), at a signal-to-echo
  ratio relative to nominal speech.
- ``mic_track``: the device microphone's track for one episode: reverberant user + echo of the agent (+ any noise).
- ``rir_stats``: RT60 (from T30), DRR and C50 of a response, to check a room against measured ones.

Needs the ``acoustics`` extra (pyroomacoustics, numpy); imported lazily, the rest of the package does not need it.
"""

from __future__ import annotations

import math
from array import array
from dataclasses import dataclass
from functools import lru_cache

from .audio import Audio, active_level, gain
from .soundscape import SPEECH_DBFS

Point = tuple[float, float, float]


@dataclass(frozen=True)
class Room:
    """A floor plan extruded to ``height``. ``walls``: one material name for every wall, or one per wall in corner
    order (wall i runs from corner i to corner i+1). Furniture and people are not modelled as objects: their
    absorption is folded into the floor (a rug) and ``scattering``."""

    name: str
    corners: tuple[tuple[float, float], ...]
    height: float
    walls: str | tuple[str, ...] = "plasterboard"
    floor: str = "linoleum_on_concrete"
    ceiling: str = "ceiling_plasterboard"
    scattering: float = 0.3

    def wall_materials(self) -> tuple[str, ...]:
        n = len(self.corners)
        w = (self.walls,) * n if isinstance(self.walls, str) else tuple(self.walls)
        assert len(w) == n, f"{self.name}: {len(w)} wall materials for {n} walls"
        return w

    def contains(self, p: Point) -> bool:
        """Whether ``p`` is inside the room (ray casting on the plan; strictly between floor and ceiling)."""
        x, y, z = p
        inside, c = False, self.corners
        for (x1, y1), (x2, y2) in zip(c, c[1:] + c[:1]):
            if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
                inside = not inside
        return inside and 0 < z < self.height


# An L-shaped living room (6 x 3 m, plus a 3.5 x 2 m kitchen nook), 2.6 m ceiling, ~42 m^2 floor. The east wall is a
# window; a rug and soft furniture cover the floor (``carpet_cotton``). RT60 ~0.5-0.55 s (furnished living rooms
# measure 0.3-0.6 s); DRR ~-10 dB at the default 2 m.
#
#   y 5 +--------+
#       | kitchen|
#     3 |        +--------------+
#       |   living room         | <- window wall
#     0 +-----------------------+
#       0       3.5             6  x
LIVING_ROOM = Room(
    name="living_room",
    corners=((0.0, 0.0), (6.0, 0.0), (6.0, 3.0), (3.5, 3.0), (3.5, 5.0), (0.0, 5.0)),
    height=2.6,
    walls=("plasterboard", "glass_window", "plasterboard", "plasterboard", "ceramic_tiles", "plasterboard"),
    floor="carpet_cotton",
)


@dataclass(frozen=True)
class Placement:
    """Where things are in the room: the device (its microphone and its loudspeaker) and the user's mouth / ears."""

    mic: Point = (1.5, 1.2, 0.8)  # a phone / smart speaker on the coffee table
    speaker: Point = (1.5, 1.3, 0.8)  # the device's loudspeaker, 10 cm from its microphone
    user: Point = (3.5, 1.6, 1.2)  # seated on the sofa, ~2 m away


PLACEMENT = Placement()

SR = 16000
ISM_ORDER = 3  # image sources up to this order for the early part; ray tracing does the tail
N_RAYS = 10000


def _np():
    try:
        import numpy as np
        import pyroomacoustics as pra
    except ImportError as e:  # pragma: no cover - depends on the extra
        raise ImportError("interaction_gym.acoustics needs the 'acoustics' extra: pip install 'interaction-gym[acoustics]'") from e
    return np, pra


@lru_cache(maxsize=256)
def _rir(room: Room, src: Point, rcv: Point, sr: int, seed: int):
    np, pra = _np()
    for p, what in ((src, "source"), (rcv, "receiver")):
        assert room.contains(p), f"{what} {p} is outside {room.name}"
    pra.random.seed(seed)  # seeds both numpy's and the C++ ray tracer's generators
    walls = [pra.Material(m, room.scattering) for m in room.wall_materials()]
    r = pra.Room.from_corners(np.array(room.corners, dtype=float).T, fs=sr, materials=walls, max_order=ISM_ORDER,
                              ray_tracing=True, air_absorption=True)
    r.extrude(room.height, materials={"floor": pra.Material(room.floor, room.scattering),
                                      "ceiling": pra.Material(room.ceiling, room.scattering)})
    r.set_ray_tracing(receiver_radius=0.5, n_rays=N_RAYS, energy_thres=1e-7)
    r.add_source(list(src))
    r.add_microphone(list(rcv))
    r.compute_rir()
    h = np.asarray(r.rir[0][0], dtype=np.float64)
    h.setflags(write=False)
    return h


def rir(room: Room = LIVING_ROOM, src: Point = PLACEMENT.user, rcv: Point = PLACEMENT.mic, sr: int = SR, seed: int = 0):
    """The impulse response from ``src`` to ``rcv`` in ``room`` (a read-only float numpy array at ``sr``). It starts
    at time 0 of the emission: the direct path arrives after the propagation delay. Deterministic per ``seed``."""
    return _rir(room, tuple(map(float, src)), tuple(map(float, rcv)), sr, seed)


def direct_index(h) -> int:
    """The sample where the direct path arrives (the strongest early peak)."""
    np, _ = _np()
    return int(np.argmax(np.abs(h)))


def _to_np(audio: Audio):
    np, _ = _np()
    return np.frombuffer(audio.samples.tobytes(), dtype=np.int16).astype(np.float64)


def _from_np(x, sr: int) -> Audio:
    np, _ = _np()
    return Audio(array("h", np.clip(np.round(x), -32768, 32767).astype(np.int16).tobytes()), sr)


def _convolve(x, h):
    from scipy.signal import fftconvolve

    return fftconvolve(x, h)


def reverberate(audio: Audio, room: Room = LIVING_ROOM, src: Point = PLACEMENT.user, rcv: Point = PLACEMENT.mic,
                tail: bool = True, keep_level: bool = True, seed: int = 0) -> Audio:
    """``audio`` as heard at ``rcv`` when played at ``src`` in ``room``. The direct path stays where the dry samples
    were (the propagation delay is dropped, so onsets and labels do not move); ``tail``: keep the reverb tail past the
    end (else cut to the input length); ``keep_level``: same active-speech level as the input (an AGC'd microphone).
    For a whole episode track, pass the track: tails then run into whatever follows, as they would in the room."""
    if not len(audio):
        return audio
    h = rir(room, src, rcv, audio.sr, seed)
    y = _convolve(_to_np(audio), h[direct_index(h):])
    if not tail:
        y = y[: len(audio)]
    out = _from_np(y * _headroom(y), audio.sr)
    if keep_level:
        lv_in, lv_out = active_level(audio), active_level(out)
        if lv_in is not None and lv_out is not None:
            out = gain(out, lv_in - lv_out)
    return out


def _headroom(y) -> float:
    """A scale that keeps ``y`` inside int16 before the level is set (``gain`` then peak-limits)."""
    peak = float(abs(y).max()) if len(y) else 0.0
    return 1.0 if peak <= 32000 else 32000 / peak


def loudspeaker(audio: Audio, low_hz: float = 200.0, high_hz: float = 7000.0, drive: float = 1.5) -> Audio:
    """``audio`` through a small device loudspeaker: little below ``low_hz`` or above ``high_hz`` (2nd-order
    Butterworth band-pass) and soft clipping (tanh; ``drive`` > 1 clips harder at full scale)."""
    np, _ = _np()
    from scipy.signal import butter, sosfilt

    if not len(audio):
        return audio
    high_hz = min(high_hz, 0.45 * audio.sr)
    sos = butter(2, [low_hz, high_hz], btype="bandpass", fs=audio.sr, output="sos")
    x = sosfilt(sos, _to_np(audio) / 32768)
    y = np.tanh(drive * x) / math.tanh(drive)
    return _from_np(y * 32767, audio.sr)


def echo(agent: Audio, room: Room = LIVING_ROOM, placement: Placement = PLACEMENT, ser_db: float = 0.0,
         ref_dbfs: float = SPEECH_DBFS, delay_ms: int = 0, seed: int = 0) -> Audio:
    """The agent's track ``agent`` as the device microphone picks it up from the device's loudspeaker: loudspeaker
    colouring, the speaker-to-mic response with its propagation delay, ``delay_ms`` more (playout latency), and
    scaled so that nominal speech (``ref_dbfs``) is ``ser_db`` dB above the echo's active level (signal-to-echo
    ratio; real hands-free devices: about -10 to +10 dB). Same length as ``agent`` (the tail past it is cut)."""
    np, _ = _np()
    if not len(agent):
        return agent
    h = rir(room, placement.speaker, placement.mic, agent.sr, seed)
    x = _to_np(loudspeaker(agent))
    d = round(delay_ms * agent.sr / 1000)
    y = _convolve(np.concatenate([np.zeros(d), x]), h)[: len(agent)]
    out = _from_np(y * _headroom(y), agent.sr)
    lv = active_level(out)
    return out if lv is None else gain(out, ref_dbfs - ser_db - lv)


def mix(*tracks: Audio) -> Audio:
    """The sum of ``tracks`` (same rate), as long as the longest, clipped to int16."""
    np, _ = _np()
    tracks = [t for t in tracks if t is not None and len(t)]
    if not tracks:
        return Audio(array("h"), SR)
    sr = tracks[0].sr
    assert all(t.sr == sr for t in tracks), "mix: tracks at different rates"
    y = np.zeros(max(len(t) for t in tracks))
    for t in tracks:
        y[: len(t)] += _to_np(t)
    return _from_np(y, sr)


def mic_track(user: Audio, agent: Audio | None = None, room: Room = LIVING_ROOM, placement: Placement = PLACEMENT,
              echo_ser_db: float | None = None, noise: Audio | None = None, seed: int = 0) -> Audio:
    """The device microphone over one episode: the user's track (speech and the silences between, on the episode
    clock) reverberated from ``placement.user``, plus the agent's track echoed from the device's loudspeaker when
    ``echo_ser_db`` is set (None: a headset, no echo path), plus ``noise`` (e.g. a ``soundscape`` background, already
    at its level). Cut to the user track's length so that the timeline is unchanged."""
    parts = [reverberate(user, room, placement.user, placement.mic, tail=False, seed=seed)]
    if agent is not None and echo_ser_db is not None:
        parts.append(echo(agent, room, placement, echo_ser_db, seed=seed))
    if noise is not None:
        parts.append(noise)
    return mix(*parts)[: len(user)]


def rir_stats(h, sr: int = SR) -> dict:
    """``{"rt60_s", "drr_db", "c50_db"}`` of an impulse response: RT60 extrapolated from the -5..-35 dB slope of the
    Schroeder decay (T30), the direct-to-reverberant ratio (direct = +-2.5 ms around the direct peak) and the clarity
    C50 (energy up to 50 ms after the direct path over the rest). RT60 is a property of the room: read it off a
    far-field pair; next to the source the direct path dominates the decay and T30 comes out short."""
    np, pra = _np()
    h = np.asarray(h, dtype=np.float64)
    i0, w = direct_index(h), round(0.0025 * sr)
    e = h ** 2
    total = e.sum()
    direct = e[max(0, i0 - w): i0 + w + 1].sum()
    early = e[: i0 + round(0.05 * sr)].sum()
    db = lambda a, b: 10 * math.log10(a / b) if a > 0 and b > 0 else float("inf")
    return {"rt60_s": round(float(pra.experimental.measure_rt60(h, fs=sr, decay_db=30)), 3),
            "drr_db": round(db(direct, total - direct), 1), "c50_db": round(db(early, total - early), 1)}
