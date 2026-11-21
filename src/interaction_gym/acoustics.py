"""Room acoustics: a voice as a microphone across the room hears it (reverb), and the agent's own playback leaking
from the device's loudspeaker back into its microphone (echo).

- ``Room``: a floor plan (a polygon, metres, anticlockwise) extruded to a ceiling height, with a material per wall
  and for the floor and ceiling (names from pyroomacoustics' database, octave bands 125 Hz - 8 kHz, or a number: an
  energy absorption for every band, e.g. 0.99 for an open sky) and named spots (where a device sits, where a person
  is, where a noise comes from). ``ROOMS``: a few sample plans, from a dead bedroom to a tiled bathroom and a roofless
  courtyard. No schema for floor plans yet: a plan is just this dataclass.
- ``rir``: the impulse response from a point to a point, by pyroomacoustics' hybrid simulator (image sources for the
  early reflections, ray tracing for the tail, air absorption). Deterministic per seed, cached.
- ``RoomMic``: one episode's acoustic scene (room, device, the user's spot or path, a noise spot, echo or not),
  rendered window by window as the episode runs (``Env`` with ``acoustics``; tails carry over in a state that forks
  with the episode), or in one go on whole tracks (``render``). A moving user: responses at points every ``step_m``
  along the path, cross-faded sample by sample by where the user is (no Doppler: walking speed).
- ``reverberate`` / ``echo`` / ``mic_track``: the same, post-hoc on whole tracks with a fixed placement.
- ``rir_stats``: RT60 (from T30), DRR and C50 of a response, to check a room against measured ones.

Levels: the user's voice keeps its level through the room (an AGC'd microphone: ``soundscape``'s SNRs keep their
reference, ``SPEECH_DBFS``); the echo is set by its signal-to-echo ratio against nominal speech. The direct path of
voices and noises is put back where the dry onset was, so timestamps and labels do not move; the echo keeps its
propagation delay.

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
Material = str | float


@dataclass(frozen=True)
class Room:
    """A floor plan extruded to ``height``. ``walls``: one material for every wall, or one per wall in corner order
    (wall i runs from corner i to corner i+1). Furniture and people are not modelled as objects: their absorption is
    folded into the surfaces (a rug, curtains) and ``scattering``. ``spots``: named points; ``device``, ``user`` and
    ``noise`` name the default ones."""

    name: str
    corners: tuple[tuple[float, float], ...]
    height: float
    walls: Material | tuple[Material, ...] = "plasterboard"
    floor: Material = "linoleum_on_concrete"
    ceiling: Material = "ceiling_plasterboard"
    scattering: float = 0.3
    spots: tuple[tuple[str, Point], ...] = ()
    device: str = ""
    user: str = ""
    noise: str = ""
    about: str = ""

    def wall_materials(self) -> tuple[Material, ...]:
        n = len(self.corners)
        w = (self.walls,) * n if isinstance(self.walls, (str, int, float)) else tuple(self.walls)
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

    def spot(self, where) -> Point:
        """A point for ``where``: a spot name or coordinates."""
        if isinstance(where, str):
            d = dict(self.spots)
            if where not in d:
                raise KeyError(f"{self.name} has no spot {where!r}; its spots are {', '.join(d)}")
            return d[where]
        p = tuple(float(v) for v in where)
        assert len(p) == 3, f"a point is (x, y, z), got {where!r}"
        return p

    def placement(self, device=None, user=None) -> Placement:
        """Where the device's microphone and loudspeaker are and where the user is. ``device``: a spot, a point, or
        ``"held"`` (a phone in the user's hand, ~30 cm from the mouth); ``user``: a spot or a point."""
        u = self.spot(user or self.user)
        if device == "held":
            mic = self._near(u, (0.25, 0.0, -0.15))
        else:
            mic = self.spot(device or self.device)
        return Placement(mic=mic, speaker=self._near(mic, (0.0, 0.1, 0.0)), user=u)

    def _near(self, p: Point, d: Point) -> Point:
        """``p`` moved by ``d``, or by ``d`` turned about the vertical, whichever keeps it inside the room."""
        for sx, sy in ((1, 1), (-1, -1), (1, -1), (-1, 1)):
            for dx, dy in ((d[0], d[1]), (d[1], d[0])):
                q = (p[0] + sx * dx, p[1] + sy * dy, p[2] + d[2])
                if self.contains(q):
                    return q
        raise ValueError(f"{self.name}: no room next to {p}")


@dataclass(frozen=True)
class Placement:
    """Where things are in the room: the device (its microphone and its loudspeaker) and the user's mouth / ears."""

    mic: Point = (1.5, 1.2, 0.8)  # a phone / smart speaker on the coffee table
    speaker: Point = (1.5, 1.3, 0.8)  # the device's loudspeaker, 10 cm from its microphone
    user: Point = (3.5, 1.6, 1.2)  # seated on the sofa, ~2 m away


# ---------------------------------------------------------------- sample floor plans

# An L-shaped living room (6 x 3 m, plus a 3.5 x 2 m kitchen nook), 2.6 m ceiling, ~42 m^2 floor. The east wall is a
# window, the kitchen wall tiled; a rug and soft furniture cover the floor. RT60 ~0.55 s (furnished living rooms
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
    spots=(("coffee_table", (1.5, 1.2, 0.8)), ("tv_stand", (0.3, 1.5, 0.6)), ("kitchen_counter", (0.4, 4.4, 0.95)),
           ("sofa", (3.5, 1.6, 1.2)), ("armchair", (1.2, 2.6, 1.1)), ("kitchen", (1.5, 4.3, 1.6)),
           ("window", (5.5, 1.5, 1.6)), ("tv", (0.3, 1.5, 1.0))),
    device="coffee_table", user="sofa", noise="tv",
    about="L-shaped living room with a kitchen nook, rug and sofa; RT60 ~0.55 s",
)

ROOMS: dict[str, Room] = {r.name: r for r in (
    LIVING_ROOM,
    # a thick carpet, curtains, a wardrobe and a bed: the deadest room of a home
    Room(name="bedroom", corners=((0.0, 0.0), (3.6, 0.0), (3.6, 3.2), (0.0, 3.2)), height=2.5,
         walls=("curtains_cotton_0.5", "wooden_lining", "curtains_velvet", "plasterboard"), floor="carpet_hairy",
         ceiling="plasterboard", scattering=0.5,
         spots=(("nightstand", (0.4, 0.5, 0.6)), ("desk", (3.2, 2.8, 0.8)), ("bed", (1.4, 1.0, 0.8)),
                ("at_desk", (3.0, 2.5, 1.2)), ("door", (3.3, 0.3, 1.6)), ("hallway", (3.4, 0.2, 1.0))),
         device="nightstand", user="bed", noise="hallway",
         about="carpeted bedroom with curtains and a wardrobe; RT60 ~0.35 s"),
    # a tiled splashback, wooden cabinets, a window with blinds, appliances (scattering): hard and lively
    Room(name="kitchen", corners=((0.0, 0.0), (3.2, 0.0), (3.2, 4.0), (0.0, 4.0)), height=2.5,
         walls=("ceramic_tiles", "wooden_lining", "plasterboard", "blinds_half_open"), floor="linoleum_on_concrete",
         ceiling="plasterboard", scattering=0.6,
         spots=(("counter", (0.4, 2.0, 0.95)), ("table", (2.2, 3.2, 0.75)), ("stove", (2.7, 0.6, 1.6)),
                ("at_table", (2.0, 2.8, 1.2)), ("sink", (0.5, 3.4, 1.6)), ("hood", (2.8, 0.3, 1.8))),
         device="counter", user="stove", noise="hood",
         about="kitchen with a tiled wall and cabinets; RT60 ~0.7 s"),
    # tiles everywhere but the door: the most reverberant room of a home
    Room(name="bathroom", corners=((0.0, 0.0), (2.2, 0.0), (2.2, 2.6), (0.0, 2.6)), height=2.4,
         walls=("ceramic_tiles", "wooden_door", "ceramic_tiles", "ceramic_tiles"), floor="ceramic_tiles",
         ceiling="plasterboard", scattering=0.3,
         spots=(("shelf", (0.2, 1.3, 1.2)), ("sink", (1.0, 0.4, 1.6)), ("shower", (1.7, 2.1, 1.7)),
                ("shower_head", (1.8, 2.3, 2.0))),
         device="shelf", user="sink", noise="shower_head",
         about="tiled bathroom; RT60 ~1.6 s"),
    # a large open-plan office: absorbing ceiling, carpet tiles, glass facades
    Room(name="open_office", corners=((0.0, 0.0), (12.0, 0.0), (12.0, 8.0), (0.0, 8.0)), height=3.0,
         walls=("glass_window", "plasterboard", "glass_window", "plasterboard"), floor="carpet_tufted_9.5mm",
         ceiling="ceiling_fibre_absorber", scattering=0.5,
         spots=(("desk", (3.0, 3.0, 0.75)), ("at_desk", (3.0, 2.6, 1.2)), ("next_desk", (4.6, 3.2, 1.2)),
                ("meeting_table", (9.5, 6.0, 1.2)), ("coworkers", (6.0, 4.5, 1.2))),
         device="desk", user="at_desk", noise="coworkers",
         about="12 x 8 m open-plan office with an absorbing ceiling; RT60 ~0.5 s, long distances"),
    # semi-open: four brick facades and no roof (the sky absorbs everything)
    Room(name="courtyard", corners=((0.0, 0.0), (10.0, 0.0), (10.0, 8.0), (0.0, 8.0)), height=8.0,
         walls="brickwork", floor="concrete_floor", ceiling=0.99, scattering=0.3,
         spots=(("bench", (3.0, 3.0, 0.5)), ("on_bench", (3.4, 3.0, 1.1)), ("far_corner", (8.5, 6.5, 1.6)),
                ("gate", (9.8, 4.0, 1.5))),
         device="bench", user="on_bench", noise="gate",
         about="roofless brick courtyard (semi-open space): echoes between the facades, no ceiling; RT60 ~1.3 s"),
)}


def room(name_or_room) -> Room:
    if isinstance(name_or_room, Room):
        return name_or_room
    if name_or_room not in ROOMS:
        raise KeyError(f"no room {name_or_room!r}; the sample rooms are {', '.join(ROOMS)}")
    return ROOMS[name_or_room]


PLACEMENT = LIVING_ROOM.placement()

SR = 16000
ISM_ORDER = 3  # image sources up to this order for the early part; ray tracing does the tail
N_RAYS = 10000
STEP_M = 0.3  # a moving source: one response every this many metres along its path


def _np():
    try:
        import numpy as np
        import pyroomacoustics as pra
    except ImportError as e:  # pragma: no cover - depends on the extra
        raise ImportError("interaction_gym.acoustics needs the 'acoustics' extra: pip install 'interaction-gym[acoustics]'") from e
    return np, pra


@lru_cache(maxsize=1024)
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


@lru_cache(maxsize=8)
def _pink(sr: int, level: float = SPEECH_DBFS, seconds: float = 2.0):
    """Seeded pink noise at an RMS of ``level`` dBFS: the speech-like probe that calibrates the gains."""
    np, _ = _np()
    rng = np.random.default_rng(0)
    n = round(seconds * sr)
    spec = np.fft.rfft(rng.standard_normal(n))
    spec[1:] /= np.sqrt(np.arange(1, len(spec)))
    x = np.fft.irfft(spec, n)
    x *= 32768 * 10 ** (level / 20) / np.sqrt(np.mean(x ** 2))
    x.setflags(write=False)
    return x


def _rms(x) -> float:
    np, _ = _np()
    return float(np.sqrt(np.mean(np.asarray(x) ** 2)))


def _unity(h, sr: int):
    """``h`` scaled so that speech-like noise comes out at the level it went in (an AGC'd microphone)."""
    x = _pink(sr)
    return h * (_rms(x) / _rms(_convolve(x, h)[: len(x)]))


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


SPEAKER_BAND = (200.0, 7000.0)  # a small device loudspeaker: little below / above (Hz)
SPEAKER_DRIVE = 1.5  # soft clipping (tanh): > 1 clips harder at full scale


def _speaker_sos(sr: int):
    from scipy.signal import butter

    return butter(2, [SPEAKER_BAND[0], min(SPEAKER_BAND[1], 0.45 * sr)], btype="bandpass", fs=sr, output="sos")


def _speaker(x, sos, zi=None):
    """Float samples (int16 scale) through the loudspeaker: band-pass then soft clipping. Returns (y, zi)."""
    np, _ = _np()
    from scipy.signal import sosfilt

    if zi is None:
        y = sosfilt(sos, x / 32768)
    else:
        y, zi = sosfilt(sos, x / 32768, zi=zi)
    return np.tanh(SPEAKER_DRIVE * y) / math.tanh(SPEAKER_DRIVE) * 32767, zi


def loudspeaker(audio: Audio) -> Audio:
    """``audio`` through a small device loudspeaker: little below / above ``SPEAKER_BAND`` (2nd-order Butterworth
    band-pass) and soft clipping (tanh)."""
    if not len(audio):
        return audio
    return _from_np(_speaker(_to_np(audio), _speaker_sos(audio.sr))[0], audio.sr)


def _echo_path(h, sr: int, ser_db: float, ref_dbfs: float = SPEECH_DBFS):
    """``h`` (speaker to mic, delay kept) scaled so that nominal speech played through the loudspeaker arrives
    ``ser_db`` below ``ref_dbfs``."""
    y = _convolve(_speaker(_pink(sr, ref_dbfs), _speaker_sos(sr))[0], h)[: len(_pink(sr, ref_dbfs))]
    return h * (32768 * 10 ** ((ref_dbfs - ser_db) / 20) / _rms(y))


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


# ---------------------------------------------------------------- one episode's scene, rendered as it runs


def _dist(p: Point, q: Point) -> float:
    return math.dist(p, q)


def _path(room: Room, user) -> tuple[tuple[int, Point], ...]:
    """The user's position over time as waypoints ``((t_ms, point), ...)``: a spot or a point (standing still), or a
    list of waypoints ``{"t": ms, "at": spot | point}`` / ``(ms, spot | point)``; linear in between, still before
    the first and after the last."""
    if user is None or isinstance(user, str) or (len(user) == 3 and all(isinstance(v, (int, float)) for v in user)):
        return ((0, room.spot(user or room.user)),)
    wps = []
    for w in user:
        t, at = (w["t"], w["at"]) if isinstance(w, dict) else w
        wps.append((int(t), room.spot(at)))
    assert wps and all(a[0] < b[0] for a, b in zip(wps, wps[1:])), f"waypoint times must increase: {user!r}"
    return tuple(wps)


class RoomMic:
    """One episode's acoustic scene and its renderer. ``user``: a spot, a point or a path (``_path``); ``device``: a
    spot, a point or ``"held"``; ``noise``: where surrounding noises (a TV, a door, someone else talking) come from;
    ``echo_ser_db``: the device plays the agent out loud at this signal-to-echo ratio (None: a headset)."""

    def __init__(self, room_: Room | str = LIVING_ROOM, device=None, user=None, noise=None, echo_ser_db: float | None = None,
                 sr: int = SR, seed: int = 0, step_m: float = STEP_M):
        np, _ = _np()
        self.room = room(room_)
        self.sr, self.seed, self.echo_ser_db, self.step_m = sr, seed, echo_ser_db, step_m
        self.path = _path(self.room, user)
        if device == "held":  # the phone moves with the user: one fixed short response for the whole path
            self.path = (self.path[0],)
        first = self.room.placement(device, self.path[0][1])
        self.mic, self.speaker = first.mic, first.speaker
        self.device = device or self.room.device
        # points every step_m along the path; arc length of each waypoint
        self._wp_t = np.array([t for t, _ in self.path], dtype=float)
        self._wp_s = np.concatenate([[0.0], np.cumsum([_dist(a[1], b[1]) for a, b in zip(self.path, self.path[1:])])])
        length = float(self._wp_s[-1])
        k = max(1, math.ceil(length / step_m - 1e-9)) if length > 0 else 0
        self._arcs = np.linspace(0.0, length, k + 1) if k else np.array([0.0])
        self.points = [self._at_arc(s) for s in self._arcs]
        self.user_h = [self._voice_h(p) for p in self.points]
        self.noise_at = self.room.spot(noise or self.room.noise)
        self.noise_h = self._voice_h(self.noise_at)
        self.echo_h = None
        if echo_ser_db is not None:
            self.echo_h = _echo_path(rir(self.room, self.speaker, self.mic, sr, seed), sr, echo_ser_db)
            self._sos = _speaker_sos(sr)
        self._len = max(len(h) for h in self.user_h + [self.noise_h] + ([self.echo_h] if self.echo_h is not None else []))

    def _voice_h(self, p: Point):
        h = rir(self.room, p, self.mic, self.sr, self.seed)
        return _unity(h[direct_index(h):], self.sr)

    def _at_arc(self, s: float) -> Point:
        np, _ = _np()
        i = int(np.searchsorted(self._wp_s, s, side="right")) - 1
        if i >= len(self.path) - 1:
            return self.path[-1][1]
        a, b = self.path[i][1], self.path[i + 1][1]
        seg = self._wp_s[i + 1] - self._wp_s[i]
        f = 0.0 if seg <= 0 else (s - self._wp_s[i]) / seg
        return tuple(round(x + f * (y - x), 4) for x, y in zip(a, b))

    @property
    def moving(self) -> bool:
        return len(self.points) > 1

    def spec(self) -> dict:
        """What the scene is, for the trajectory: room, positions, path, echo, and the user-to-mic figures."""
        d = {"room": self.room.name, "device": self.device, "mic": list(self.mic), "user": [list(p) for _, p in self.path],
             "noise": list(self.noise_at), "echo_ser_db": self.echo_ser_db, "seed": self.seed}
        if len(self.path) > 1:
            d["path_ms"] = [t for t, _ in self.path]
            d["path_points"] = len(self.points)
        h = rir(self.room, self.path[0][1], self.mic, self.sr, self.seed)
        d["user_to_mic"] = rir_stats(h, self.sr)
        return d

    def init_state(self) -> dict:
        """The renderer's per-episode state: the tails still to come, the loudspeaker filter's memory."""
        np, _ = _np()
        st = {"acc": np.zeros(0)}
        if self.echo_h is not None:
            st["zi"] = np.zeros((self._sos.shape[0], 2))
        return st

    def _u(self, t0_ms: float, n: int):
        """Fractional index into ``points`` for each of ``n`` samples from ``t0_ms``."""
        np, _ = _np()
        t = t0_ms + np.arange(n) * 1000 / self.sr
        s = np.interp(t, self._wp_t, self._wp_s)
        return np.interp(s, self._arcs, np.arange(len(self._arcs), dtype=float))

    def render(self, state: dict, t0_ms: float, n: int, voice=None, noise=None, played=None):
        """``n`` microphone samples from ``t0_ms``: the dry ``voice`` (the user: speech, its own coughs) through the
        user's response(s), ``noise`` (surrounding sounds) through the noise spot's, the agent's ``played`` audio
        through the loudspeaker and the echo path; plus the tails of earlier windows. Float arrays (int16 scale) of
        ``n`` samples or None. Updates ``state``."""
        np, _ = _np()
        y = np.zeros(n + self._len)
        if voice is not None and voice.any():
            if not self.moving:
                y[: n + len(self.user_h[0]) - 1] += _convolve(voice, self.user_h[0])
            else:
                u = self._u(t0_ms, n)
                for k in range(int(u.min()), min(len(self.points) - 1, int(u.max()) + 1) + 1):
                    w = np.clip(1 - np.abs(u - k), 0, None)
                    if w.any():
                        y[: n + len(self.user_h[k]) - 1] += _convolve(voice * w, self.user_h[k])
        if noise is not None and noise.any():
            y[: n + len(self.noise_h) - 1] += _convolve(noise, self.noise_h)
        if self.echo_h is not None:
            x, state["zi"] = _speaker(played if played is not None else np.zeros(n), self._sos, state["zi"])
            if x.any():
                y[: n + len(self.echo_h) - 1] += _convolve(x, self.echo_h)
        acc = state["acc"]
        if len(acc):
            y[: len(acc)] += acc
        state["acc"] = np.trim_zeros(y[n:], "b")
        return y[:n]

    def render_tracks(self, user: Audio, agent: Audio | None = None, noise: Audio | None = None) -> Audio:
        """Post-hoc, in one go: whole tracks on the episode clock (same rate as the scene) to the microphone's track,
        as long as ``user``."""
        np, _ = _np()
        n = len(user)
        fit = lambda a: None if a is None else np.pad(_to_np(a)[:n], (0, max(0, n - len(a))))
        return _from_np(self.render(self.init_state(), 0, n, _to_np(user), fit(noise), fit(agent)), self.sr)


def scene(cfg: dict, seed: int = 0, sr: int = SR) -> RoomMic:
    """A ``RoomMic`` from a config dict: ``{"room", "device", "user", "noise", "echo_ser_db", "step_m", "seed"}``
    (all optional; ``seed`` defaults to the episode's)."""
    known = {"room", "device", "user", "noise", "echo_ser_db", "step_m", "seed"}
    unknown = set(cfg) - known
    if unknown:
        raise KeyError(f"acoustics: unknown keys {sorted(unknown)}; known: {sorted(known)}")
    return RoomMic(cfg.get("room", LIVING_ROOM.name), cfg.get("device"), cfg.get("user"), cfg.get("noise"),
                   cfg.get("echo_ser_db"), sr, int(cfg.get("seed", seed)), float(cfg.get("step_m", STEP_M)))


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
