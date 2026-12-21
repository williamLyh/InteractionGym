"""The robot's eyes for ``juggle``: its head camera's colour image and the depth aligned to it, rendered as the camera
takes them, and a tracker that turns them into where each ball is, how it moves and where it will come down.

Nothing here reads the simulator's state of the balls. The tracker reads only rendered pixels, the robot's own
joints (where its cups are: forward kinematics) and its own commands (when a hand threw, at what velocity its cup
was moving; when it fed the third ball from the fixed feeder). A ball's identity is its colour.

Two cameras (``SENSORS``), as they stream, depth aligned to colour (librealsense's ``align``), depth noise the D400
series' RMS error z² · subpixel / (focal · baseline) (subpixel 0.08, the depth imager's focal length at 848 px across
its 87°):

- ``d435i``: the G1's head RealSense D435i as mounted — colour 424x240 at 60 fps over its 69°x42° (every colour mode
  below 1920x1080 runs at 60 fps), baseline 50 mm (~0.7 mm of depth noise at the hands, 0.45 m away);
- ``d455``: a RealSense D455 on a tripod — global-shutter colour 640x360 at 90 fps (90 fps for 640x360 and below),
  90°x65° at 16:10, 59.7° high at 16:9, baseline 95 mm (~3.7 mm of depth noise at 1.4 m; minimum depth 0.4 m);
- a frame reaches the tracker ``latency_s`` after it was taken (default 50 ms: at least one frame time, 17 ms, from
  the camera itself; ~100 ms measured end to end for aligned 1280x720 depth on a desktop);
- not modelled: rolling-shutter skew and motion blur (a ball at 3 m/s moves ~1.5 cm in a 5 ms exposure), depth holes.

The head camera's stock mount looks 47.6° down: it sees the hands, and a ball only for the first ~0.04 s after a throw
and the last ~0.05 s before the catch (its arc goes above the camera); the tripod sees whole arcs. A ball in the air
is predicted from the hand's own throw (the cup's velocity at the release) and corrected by what the camera sees of it.
"""

from __future__ import annotations

import math

SUBPIXEL = 0.08  # D400 depth RMS error model (Intel's tuning guide)
F_DEPTH = 848 / (2 * math.tan(math.radians(87) / 2))  # the depth imager's focal length (px) at 848 px wide
SENSORS = {"d435i": {"size": (424, 240), "fps": 60.0, "baseline": 0.050},
           "d455": {"size": (640, 360), "fps": 90.0, "baseline": 0.095}}
SIGMA_OBS = 0.006  # what a detection's centre is trusted to (m): the centroid on a few dozen pixels, the depth
SIGMA_REL_P, SIGMA_REL_V = 0.01, 0.15  # a throw's prior: the ball at the cup at the release (m), at the cup's velocity
# give or take the contact's own error (m/s; a toss leaves the cup within ~5% of the cup's ~3 m/s)
SIGMA_FEED_P, SIGMA_FEED_V = 0.005, 0.05  # the feeder lets go of its ball at a known point, at rest
MIN_PX = 12  # a colour blob smaller than this is not a ball


def _classify(px, np):
    """Per colour, the mask of its pixels (float RGB in 0..1): ratios between channels, which shading keeps."""
    r, g, b = px[..., 0], px[..., 1], px[..., 2]
    return {
        "red": (r > 0.25) & (r > 2.2 * g) & (r > 2.2 * b),
        "blue": (b > 0.25) & (b > 1.9 * r) & (b > 1.5 * g),
        "yellow": (r > 0.25) & (g > 0.25) & (b < 0.45 * np.minimum(r, g)) & (np.abs(r - g) < 0.25 * np.maximum(r, g)),
        "green": (g > 0.25) & (g > 1.8 * r) & (g > 1.8 * b),
    }


class _Track:
    def __init__(self, where="unknown"):
        self.where = where  # "unknown", "feeder", "air", "floor", "lost", or a hand (in its cup)
        self.by = None  # who threw it ("right", "left", "feeder"), while in the air
        self.t0 = 0.0  # the fit's reference time (the release)
        self.prior = None  # (p, v, sigma_p, sigma_v) at t0
        self.obs: list = []  # (t, p) seen since t0
        self.p0 = self.v0 = None  # the ballistic fit at t0
        self.seen_t = None  # when it was last seen, where
        self.seen_p = None
        self.offs: list = []  # in a cup: its last offsets from the cup's floor
        self.out = 0  # in a cup: frames in a row seen outside it
        self.into = (None, 0)  # in the air: (hand, frames in a row seen inside that hand's cup)


class Eyes:
    """The head camera's frames and the tracker on them. ``step()`` after each physics step takes a frame when one is
    due and hands the tracker the frames whose latency has passed."""

    def __init__(self, w, camera: str, sensor: str = "d435i", latency_s=0.05, seed=0, ball_r=0.034, g=9.81, seat=0.04):
        np = w.np
        size, fps, self.baseline = SENSORS[sensor]["size"], SENSORS[sensor]["fps"], SENSORS[sensor]["baseline"]
        self.seat = seat  # a ball's centre above its cup's floor, sitting in the funnel
        self.w, self.np, self.camera, self.size = w, np, camera, size
        self.dt, self.latency, self.ball_r, self.g = 1.0 / fps, latency_s, ball_r, g
        self.rng = np.random.default_rng(seed)
        self.f = size[1] / 2 / math.tan(math.radians(float(w.m.cam_fovy[w.m.camera(camera).id])) / 2)
        self.cam = w.m.camera(camera).id
        self.renderer = None
        self.next_t, self.queue = 0.0, []
        self.tracks = {c: _Track() for c in w.balls}
        self.catches, self.frames_seen = 0, 0

    def start(self):
        """Before the run the robot stands looking at its hands: what that shows it is known from the start."""
        seen, cups = self._capture()
        self._update(self.w.t, seen, cups)
        self.next_t = self.w.t + self.dt

    # ---- the camera

    def _capture(self):
        """One frame as the camera takes it: each ball colour's blob, its centre in the world (the robot's own
        kinematics place the camera: its base is fixed), and the cups' positions at that moment."""
        np, w, mj = self.np, self.w, self.w.mj
        W, H = self.size
        if self.renderer is None:
            self.renderer = mj.Renderer(w.m, H, W)
        mj.mj_kinematics(w.m, w.d)
        mj.mj_camlight(w.m, w.d)
        r = self.renderer
        r.disable_depth_rendering()
        r.update_scene(w.d, self.camera)
        rgb = r.render().astype(np.float32) / 255.0
        r.enable_depth_rendering()
        r.update_scene(w.d, self.camera)
        depth = r.render()
        r.disable_depth_rendering()
        cp, cR = w.d.cam_xpos[self.cam].copy(), w.d.cam_xmat[self.cam].reshape(3, 3).copy()
        out = {}
        masks = _classify(rgb, np)
        for c in self.tracks:
            m = masks.get(c)
            if m is None:
                continue
            vs, us = np.nonzero(m)
            if len(us) < MIN_PX:
                continue
            uc, vc = float(np.median(us)), float(np.median(vs))
            keep = (us - uc) ** 2 + (vs - vc) ** 2 < (3.0 * math.sqrt(len(us) / math.pi)) ** 2  # (one blob)
            us, vs = us[keep], vs[keep]
            if len(us) < MIN_PX:
                continue
            z = depth[vs, us].astype(np.float64)
            z = z + self.rng.normal(0.0, 1.0, z.shape) * z * z * SUBPIXEL / (F_DEPTH * self.baseline)
            zs = float(np.median(z))
            z = z[np.abs(z - zs) < 2 * self.ball_r]  # (pixels of the ball, not past its edge)
            if len(z) < MIN_PX:
                continue
            # the ball's centre: the visible surface's median depth is the centre's minus R·√½ (half the
            # visible disk is nearer than that), along the ray through the blob's centre
            zc = float(np.median(z)) + self.ball_r * math.sqrt(0.5)
            # (part of it hidden, behind a cup's rim or a hand: its blob's centre is off the ball's by up to a few cm,
            # good enough to say which cup it is in, not to fit a flight to)
            whole = len(us) >= 0.6 * math.pi * (self.f * self.ball_r / zc) ** 2
            uc, vc = float(np.mean(us)), float(np.mean(vs))
            ray = np.array([(uc + 0.5 - W / 2) / self.f, -(vc + 0.5 - H / 2) / self.f, -1.0])
            out[c] = (cp + cR @ (ray * zc), whole)
        cups = {p: a.cup() for p, a in w.arms.items()}
        return out, cups

    def step(self):
        w = self.w
        if w.t + 1e-9 >= self.next_t:
            seen, cups = self._capture()
            self.queue.append((w.t + self.latency, w.t, seen, cups))
            self.next_t += self.dt
        while self.queue and self.queue[0][0] <= w.t + 1e-9:
            _, t, seen, cups = self.queue.pop(0)
            self._update(t, seen, cups)
            self.frames_seen += 1

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    # ---- what the robot itself knows

    def released(self, hand, t, cup_p, cup_v):
        """A hand's throw reached its release: the ball the tracker had in that cup flies from the cup at its
        velocity (proprioception: the arm's own joints)."""
        np = self.np
        for c, k in self.tracks.items():
            if k.where == hand:
                off = np.array([0.0, 0.0, self.seat])  # (where a ball sits in the funnel: the cup's own geometry)
                self._fly(k, t, hand, (cup_p + off, np.array(cup_v, dtype=float), SIGMA_REL_P, SIGMA_REL_V))
                return c
        return None

    def fed(self, t, at):
        np = self.np
        for k in self.tracks.values():
            if k.where == "feeder":
                self._fly(k, t, "feeder", (np.array(at, dtype=float), np.zeros(3), SIGMA_FEED_P, SIGMA_FEED_V))
                return

    def in_feeder(self, c):
        self.tracks[c].where = "feeder"

    def _fly(self, k, t, by, prior):
        k.where, k.by, k.t0, k.prior, k.obs = "air", by, t, prior, []
        k.into, k.offs, k.out = (None, 0), [], 0
        self._fit(k)

    # ---- the tracker

    def _fit(self, k):
        """The ballistic path (gravity known) through the throw's prior and what was seen since: per axis a
        weighted least-squares fit of the position and velocity at t0."""
        np = self.np
        p0, v0 = np.zeros(3), np.zeros(3)
        for ax in range(3):
            A, y, wts = [], [], []
            if k.prior is not None:
                pp, pv, sp, sv = k.prior
                A += [[1.0, 0.0], [0.0, 1.0]]
                y += [pp[ax], pv[ax]]
                wts += [1.0 / sp, 1.0 / sv]
            for t, p in k.obs:
                tau = t - k.t0
                A.append([1.0, tau])
                y.append(p[ax] + (0.5 * self.g * tau * tau if ax == 2 else 0.0))
                wts.append(1.0 / SIGMA_OBS)
            if len(A) < 2:
                return
            A, y, wts = np.array(A), np.array(y), np.array(wts)
            sol, *_ = np.linalg.lstsq(A * wts[:, None], y * wts, rcond=None)
            p0[ax], v0[ax] = sol
        k.p0, k.v0 = p0, v0

    def path(self, k, t):
        """Where a ball in the air is at t and how it moves, by the fit (None: not enough to go on)."""
        if k.p0 is None:
            return None
        tau = t - k.t0
        p = k.p0 + k.v0 * tau
        p[2] -= 0.5 * self.g * tau * tau
        v = k.v0.copy()
        v[2] -= self.g * tau
        return p, v

    def _inside(self, p, cup, cup_r, cup_h, margin=0.0):
        rel = p - cup
        return math.hypot(rel[0], rel[1]) < cup_r + margin and -0.01 - margin < rel[2] < cup_h + self.ball_r + margin

    def _update(self, t, seen, cups):
        from .juggle import CUP_H, CUP_R
        np = self.np
        for c, k in self.tracks.items():
            p, whole = seen.get(c, (None, False))
            if p is not None:
                k.seen_t, k.seen_p = t, p
            inside = next((h for h, cup in cups.items() if p is not None and self._inside(p, cup, CUP_R, CUP_H)), None)
            if k.where == "air":
                if p is None:
                    est = self.path(k, t)
                    if est is not None and est[0][2] < -0.1:  # (it would be through the floor: not where it went)
                        k.where = "lost"
                    continue
                if t < k.t0:
                    continue
                if inside is not None and inside != k.by:
                    h, n = k.into
                    k.into = (inside, n + 1 if h == inside else 1)
                    if k.into[1] >= 2:  # (two frames in a row in a cup: caught)
                        self._caught(c, k, inside, p, cups[inside])
                        continue
                else:
                    k.into = (None, 0)
                    if whole:
                        k.obs.append((t, p))
                        self._fit(k)
                if p[2] < 0.3 and inside is None:
                    k.where = "floor"
            elif k.where in cups:
                if p is None:
                    continue  # (hidden in the cup: it stays there)
                if inside == k.where:
                    k.out = 0
                    k.offs = (k.offs + [p - cups[k.where]])[-4:]
                elif self._inside(p, cups[k.where], CUP_R, CUP_H, margin=0.03):
                    k.out = 0  # (near enough: the hand or the rim hides part of it and its centre is off)
                else:
                    k.out += 1
                    if k.out >= 4:  # (it left the cup without a throw: bounced out)
                        self._fly(k, t, None, None)
                        k.obs.append((t, p))
            elif k.where in ("unknown", "lost"):
                if p is None:
                    continue
                if inside is not None:
                    k.where, k.offs, k.out = inside, [p - cups[inside]], 0
                elif p[2] < 0.3:
                    k.where = "floor"
                else:
                    self._fly(k, t, None, None)
                    k.obs.append((t, p))

    def _caught(self, c, k, hand, p, cup):
        by = k.by
        k.where, k.by, k.prior, k.obs, k.p0, k.v0 = hand, None, None, [], None, None
        k.offs, k.out, k.into = [p - cup], 0, (None, 0)
        if by in ("right", "left") and not any(x.where == "feeder" for x in self.tracks.values()):
            self.catches += 1

    # ---- what the skills and the readout ask

    def held(self, hand):
        """The balls the tracker has in this cup, and whether each sits still in it (its last offsets agree)."""
        np = self.np
        out = []
        for c, k in self.tracks.items():
            if k.where == hand:
                settled = len(k.offs) >= 3 and float(np.ptp(np.array(k.offs[-3:]), axis=0).max()) < 0.006
                out.append((c, settled))
        return out

    def going_to(self, k, t):
        if k.by in ("right", "left"):
            return "left" if k.by == "right" else "right"
        if k.by == "feeder":
            return "left"
        est = self.path(k, t)
        if est is None:
            return None
        return "right" if est[1][1] < 0 else "left"

    def incoming(self, hand, t, zc):
        """The next ball coming down to this hand: (seconds until it is at height zc, where it is then)."""
        np = self.np
        best = None
        for k in self.tracks.values():
            if k.where != "air" or self.going_to(k, t) != hand:
                continue
            est = self.path(k, t)
            if est is None:
                continue
            p, v = est
            disc = v[2] * v[2] + 2 * self.g * (p[2] - zc)
            if disc < 0:
                continue
            dt = (v[2] + math.sqrt(disc)) / self.g
            if dt <= 0:
                continue
            if best is None or dt < best[0]:
                best = (dt, np.array([p[0] + v[0] * dt, p[1] + v[1] * dt]))
        return best

    def in_air(self):
        return any(k.where == "air" for k in self.tracks.values())

    def feeder(self):
        return next((c for c, k in self.tracks.items() if k.where == "feeder"), None)

    def lines(self, t):
        """The balls not in a cup or the feeder, as the readout gives them: the tracker's estimates."""
        out = []
        for c, k in self.tracks.items():
            if k.where == "air":
                est = self.path(k, t)
                if est is None:
                    out.append(f"Ball {c}: in the air, just seen.")
                    continue
                p, v = est
                by = k.by or ("left" if v[1] < 0 else "right")
                age = t - k.seen_t if k.seen_t is not None and k.seen_t >= k.t0 else None
                seen = "in view" if age is not None and age < 2.5 * self.dt + self.latency else "out of view, predicted"
                out.append(f"Ball {c}: in the air ({'from the feeder' if by == 'feeder' else 'thrown by ' + by}), at "
                           f"({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f}) m, velocity ({v[0]:.2f}, {v[1]:.2f}, {v[2]:.2f}) m/s ({seen}).")
            elif k.where == "floor":
                out.append(f"Ball {c}: on the floor.")
            elif k.where == "lost":
                p = k.seen_p
                out.append(f"Ball {c}: lost (not where it was going)" + (f", last seen at ({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f}) m." if p is not None else "."))
            elif k.where == "unknown":
                out.append(f"Ball {c}: not seen yet.")
        return out
