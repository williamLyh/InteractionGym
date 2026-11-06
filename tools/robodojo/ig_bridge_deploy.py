"""IG_Bridge: RoboDojo as a lockstep physics scene for InteractionGym's ``node/robot_world``.

RoboDojo's eval loop resets a layout and calls ``eval_one_episode(TASK_ENV, model_client)``. Here that call serves a
small JSON-over-HTTP API until the client ends the episode; the simulation advances only on ``/tick`` (one RoboDojo
control step = 40 ms of simulated time), so the caller's clock owns time.

    GET  /info                 the episode's layout: objects and places (label, category, pose), the arms' grasp points
    POST /move   {arm, point, side?}   plan the arm to put its grasp point at ``point`` (world, m), gripper pointing down
    POST /grip   {arm, open}   open (true) or close the gripper
    POST /halt   {arm?}        drop the planned path: the arm holds where it is commanded now
    POST /place  {label, pos, rot?}   set an object's pose (world): what the person at the table does with their hands
    POST /tick   {n}           advance n control steps; returns the state (arms, objects)
    GET  /frame?cam=cam_head   the camera picture now (PNG, base64) — renders
    POST /end                  end the episode (RoboDojo then resets the next layout)

Poses are world frame (RoboDojo's: table top z = 0.765, arm bases at y = -0.45). A grasp point is the centre of the
gripping face, 0.1501 m out from the flange along its tool axis (GPT_6_Astra_Direct_EEF/pose.py).
"""

from __future__ import annotations

import base64
import http.server
import io
import json
import os
import time
from urllib.parse import parse_qs, urlparse

import numpy as np

from XPolicyLab.policy.GPT_6_Astra_Direct_EEF import pose as P

PORT = int(os.environ.get("IG_BRIDGE_PORT", "18770"))
ARMS = ("left", "right")
MAX_JOINT_STEP = float(os.environ.get("IG_MAX_JOINT_STEP", "0.035"))  # rad per 40 ms control step (~0.9 rad/s)
GRIP_STEPS = int(os.environ.get("IG_GRIP_STEPS", "8"))  # control steps to open or close fully
YAWS = (0.0, 90.0, -90.0, 45.0, -45.0)  # wrist turns tried, in order, for a top-down pose
SETTLE = 0.02  # rad: commanded vs measured joints, below which the arm counts as arrived


def _arr(x) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64).reshape(-1)


class Bridge:
    def __init__(self, env):
        self.env, self.rm = env, env.robot_manager
        self.lm = env.scene_manager.layout_manager
        self.robots = {a: self.rm.get_robot_by_arm_name(f"{a}_arm") for a in ARMS}
        self.q = {a: self._joints(a) for a in ARMS}  # the commanded joints
        self.grip_goal = {a: 1.0 for a in ARMS}
        self.grip_cmd = {a: self._grip_read(a) for a in ARMS}
        self.path = {a: [] for a in ARMS}
        self.steps = 0
        self.ended = False
        self.wall_tick = 0.0

    # ---- reading the sim

    def _joints(self, arm) -> np.ndarray:
        return _arr(self.rm.get_joint(self.robots[arm], env_idx_list=[0])[0])

    def _grip_read(self, arm) -> float:
        v = self.rm.get_end_effector_real_val(self.robots[arm], env_idx_list=[0])[0]
        v = _arr(v)
        lo, hi = self.robots[arm].gripper_scale
        g = float((v[0] - lo) / (hi - lo)) if hi != lo else 0.0
        return g if self.robots[arm].gripper_move["sign"] == 1 else 1.0 - g

    def _flange(self, arm) -> np.ndarray:
        return _arr(self.rm.get_real_endpose(self.robots[arm], env_idx_list=[0])[0])[:7]

    def _grasp_point(self, arm) -> list[float]:
        v = P.pose_to_values(self._flange(arm))
        return [v["x"], v["y"], v["z"]]

    def _labels(self) -> list[tuple[str, str, dict]]:
        out = []
        for t in ("Rigid", "Geometry"):
            for rec in self.lm.object_records_by_type[t].layout_records_by_env[0]:
                if rec.get("label"):
                    out.append((t, rec["label"], rec))
        return out

    def _pose(self, label) -> tuple[list[float], list[float]]:
        pos, rot = self.lm.get_instance_pose(env_idx=0, label=label)
        return [round(float(x), 4) for x in _arr(pos)[:3]], [round(float(x), 4) for x in _arr(rot)[:4]]

    def state(self) -> dict:
        arms = {}
        for a in ARMS:
            q = self._joints(a)
            moving = bool(self.path[a]) or bool(abs(self.grip_cmd[a] - self.grip_goal[a]) > 1e-6) or bool(float(np.abs(q - self.q[a]).max()) > SETTLE)
            arms[a] = {"point": [round(x, 4) for x in self._grasp_point(a)], "grip": round(self._grip_read(a), 3),
                       "grip_cmd": round(float(self.grip_cmd[a]), 3), "moving": moving, "path_left": len(self.path[a])}
        objs = {}
        for t, label, _rec in self._labels():
            if t == "Rigid":
                pos, rot = self._pose(label)
                objs[label] = {"pos": pos, "rot": rot}
        return {"steps": self.steps, "t_ms": self.steps * 40, "arms": arms, "objects": objs, "wall_tick_ms": round(self.wall_tick * 1000, 1)}

    def info(self) -> dict:
        objects, places = [], []
        for t, label, rec in self._labels():
            pos, rot = self._pose(label)
            item = {"label": label, "category": rec.get("category"), "category_idx": rec.get("category_idx"), "pos": pos, "rot": rot,
                    "ig": rec.get("ig", {})}
            if label == "camera_stand":
                continue
            (objects if t == "Rigid" and not rec.get("ig", {}).get("place") else places).append(item)
        task = next((rec["ig"]["task"] for _t, _l, rec in self._labels() if rec.get("ig", {}).get("task")), None)
        return {"objects": objects, "places": places, "arms": {a: {"point": self._grasp_point(a), "joints": self.q[a].tolist()} for a in ARMS},
                "table_z": P.TABLE_SURFACE_Z, "ig_task": task, "step_ms": 40}

    # ---- commands

    def move(self, arm, point, side=False) -> dict:
        """Plan the grasp point to ``point``, the gripper pointing down (``side``: sideways, toward the middle). A
        top-down grasp of a cube is the same at any yaw, and the arm reaches more poses at some: when the planner finds
        no path, try the wrist turned (yaw 45 / 90 deg either way) before giving up."""
        robot = self.robots[arm]
        planner = self.rm.planner.get(robot.robot_name)
        if planner is None:
            return {"ok": False, "status": "no planner"}
        t0, res, yaw, tried = time.time(), {}, 0.0, []
        for start in ("commanded", "measured"):  # (a closed grip can leave the arm short of its command)
            q0 = self.q[arm] if start == "commanded" else self._joints(arm)
            for yaw in YAWS:
                quat = (P.angles_to_quat(0.0, 0.0, yaw) if not side
                        else P.angles_to_quat(0.0, 90.0 if arm == "left" else -90.0, yaw))
                flange = np.asarray(point, dtype=np.float64) - P.GRASP_POINT_OFFSET_M * P.tool_axis(quat)
                res = planner.plan_path(q0, np.concatenate([flange, quat]), real_robot_pose=robot.entity_origin_pose)
                tried.append(f"{start}/{yaw:g}:{res.get('status')}")
                if res.get("status") == "Success" and res.get("position") is not None:
                    break
            else:
                continue
            if start == "measured":
                self.q[arm] = q0
            break
        ms = round((time.time() - t0) * 1000)
        if res.get("status") != "Success" or res.get("position") is None:
            print(f"[IG_Bridge] no plan for {arm} to {np.round(point, 3).tolist()}: {tried}", flush=True)
            return {"ok": False, "status": str(res.get("status")), "plan_ms": ms, "tried": tried}
        path = np.asarray(res["position"], dtype=np.float64)
        travel = np.abs(np.diff(np.vstack([self.q[arm], path]), axis=0)).sum(axis=0)
        n = max(1, int(np.ceil(travel.max() / MAX_JOINT_STEP)))
        src = np.linspace(0.0, 1.0, len(path))
        dst = np.linspace(0.0, 1.0, n + 1)[1:]
        self.path[arm] = [np.array([np.interp(s, src, path[:, j]) for j in range(path.shape[1])]) for s in dst]
        return {"ok": True, "steps": n, "plan_ms": ms, "yaw": yaw}

    def grip(self, arm, open_) -> dict:
        self.grip_goal[arm] = 1.0 if open_ else 0.0
        return {"ok": True}

    def halt(self, arm=None) -> dict:
        for a in ([arm] if arm else ARMS):
            self.path[a] = []
            self.q[a] = self._joints(a)  # hold where the arm is, not where it was told to be
            self.grip_goal[a] = self.grip_cmd[a]
        return {"ok": True}

    def place(self, label, pos, rot=None) -> dict:
        """Set an object where a person puts it (world pose, at rest): the user's hands, as the scene sees them."""
        inst = self.lm.get_instance_name(0, label)
        obj = self.lm.get_scene_object(0, inst) if inst else None
        if obj is None or not hasattr(obj, "set_local_pose"):
            return {"ok": False, "status": f"no movable object {label!r}"}
        _, rot0 = self._pose(label)
        import torch

        obj.set_local_pose(translation=torch.tensor(pos, dtype=torch.float32), orientation=torch.tensor(rot or rot0, dtype=torch.float32))
        for f in ("set_linear_velocity", "set_angular_velocity"):
            if hasattr(obj, f):
                getattr(obj, f)(torch.zeros(3))
        return {"ok": True}

    def tick(self, n) -> dict:
        t0 = time.time()
        for _ in range(int(n)):
            act = {}
            for a in ARMS:
                if self.path[a]:
                    self.q[a] = self.path[a].pop(0)
                g, goal = self.grip_cmd[a], self.grip_goal[a]
                step = 1.0 / GRIP_STEPS
                self.grip_cmd[a] = goal if abs(goal - g) <= step else g + step * np.sign(goal - g)
                act[f"{a}_arm_joint_state"] = self.q[a].astype(np.float32)
                act[f"{a}_ee_joint_state"] = np.asarray([self.grip_cmd[a]], dtype=np.float32)  # the command, not the reading
            self.env.take_action(act)
            self.steps += 1
        self.wall_tick = (time.time() - t0) / max(1, int(n))
        return self.state()

    def frame(self, cam) -> dict:
        t0 = time.time()
        obs = self.env.get_obs()
        vis = obs["vision"]
        name = cam if cam in vis else next(iter(vis))
        rgb = np.asarray(vis[name]["color"])
        boxes = self._boxes(vis[name], rgb.shape[1], rgb.shape[0])
        from PIL import Image

        buf = io.BytesIO()
        Image.fromarray(rgb.astype(np.uint8)[..., :3]).save(buf, format="PNG")
        return {"cam": name, "cams": list(vis), "png": base64.b64encode(buf.getvalue()).decode(), "w": int(rgb.shape[1]), "h": int(rgb.shape[0]), "boxes": boxes,
                "render_ms": round((time.time() - t0) * 1000)}


    def _boxes(self, cam: dict, w: int, h: int) -> list[dict]:
        """Each labelled object's bbox projected into the picture: {label, u0, u1, v0, v1, depth} (pixels; depth m)."""
        K, E = cam.get("intrinsic_matrix"), cam.get("extrinsic_matrix")
        if K is None or E is None:
            return []
        K, E = np.asarray(K, dtype=np.float64).reshape(3, 3), np.asarray(E, dtype=np.float64).reshape(4, 4)
        out = []
        for _t, label, rec in self._labels():
            if label == "camera_stand":
                continue
            inst = self.lm.get_instance_name(0, label)
            try:
                v = np.asarray(self.lm.get_instance_bbox_vertices(inst, 0), dtype=np.float64).reshape(-1, 3)
            except Exception:  # noqa: BLE001
                continue
            pos, rot = self._pose(label)  # the metadata's box is in the object's own frame
            v = v @ P.quat_to_matrix(np.asarray(rot)).T + np.asarray(pos)
            pc = (E @ np.c_[v, np.ones(len(v))].T)[:3]
            if (pc[2] <= 0.01).any():
                continue
            uv = (K @ pc)[:2] / pc[2]
            u0, u1, v0, v1 = float(uv[0].min()), float(uv[0].max()), float(uv[1].min()), float(uv[1].max())
            if u1 < 0 or v1 < 0 or u0 > w or v0 > h:
                continue
            out.append({"label": label, "u0": u0, "u1": u1, "v0": v0, "v1": v1, "depth": float(pc[2].mean())})
        return out


def _serve(bridge: Bridge) -> None:
    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, obj, code=200):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            u = urlparse(self.path)
            try:
                if u.path == "/info":
                    return self._send(bridge.info())
                if u.path == "/state":
                    return self._send(bridge.state())
                if u.path == "/frame":
                    cam = parse_qs(u.query).get("cam", ["cam_head"])[0]
                    return self._send(bridge.frame(cam))
                self._send({"error": f"no {u.path}"}, 404)
            except Exception as e:  # noqa: BLE001 — the error goes back to the client
                import traceback

                traceback.print_exc()
                self._send({"error": repr(e)}, 500)

        def do_POST(self):
            u = urlparse(self.path)
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            try:
                if u.path == "/move":
                    return self._send(bridge.move(body["arm"], body["point"], bool(body.get("side"))))
                if u.path == "/grip":
                    return self._send(bridge.grip(body["arm"], bool(body["open"])))
                if u.path == "/halt":
                    return self._send(bridge.halt(body.get("arm")))
                if u.path == "/place":
                    return self._send(bridge.place(body["label"], body["pos"], body.get("rot")))
                if u.path == "/tick":
                    return self._send(bridge.tick(body.get("n", 1)))
                if u.path == "/end":
                    bridge.ended = True
                    return self._send({"ok": True, "steps": bridge.steps})
                self._send({"error": f"no {u.path}"}, 404)
            except Exception as e:  # noqa: BLE001
                import traceback

                traceback.print_exc()
                self._send({"error": repr(e)}, 500)

    http.server.HTTPServer.allow_reuse_address = True
    srv = http.server.HTTPServer(("127.0.0.1", PORT), H)
    srv.timeout = 1.0
    print(f"[IG_Bridge] serving on 127.0.0.1:{PORT}", flush=True)
    try:
        while not bridge.ended:  # one request at a time, on this (the simulation's) thread
            srv.handle_request()
    finally:
        srv.server_close()


def eval_one_episode(TASK_ENV, model_client):
    model_client.call(func_name="reset")
    bridge = Bridge(TASK_ENV)
    _serve(bridge)


def eval_one_episode_batch(TASK_ENV, model_client):
    eval_one_episode(TASK_ENV, model_client)
