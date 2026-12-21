"""The robot world (docs/WORLDSIM.md): scene, camera, references, the user's reactions, the information boundary,
forks, replay, the Cosmos client's consistency check, and the bundle end to end."""

import asyncio
import base64
import hashlib
import json
import math
import random
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from interaction_gym.core import Frame, Task
from interaction_gym.plugins import Composition, compose
from interaction_gym.plugins.builtin.drivers import run_episode
from interaction_gym.plugins.cli import main
from interaction_gym.plugins.registry import EpisodeContext
from interaction_gym.tools import ToolCall
from interaction_gym.video import VideoFrame
from interaction_gym.world import png
from interaction_gym.world.node import CAMERA, EVENT, VIEW, RobotWorld
from interaction_gym.world.refer import refer, view
from interaction_gym.world.render import Camera, CosmosTransfer, check_colors, rasterize
from interaction_gym.world.scene import TabletopScene
from interaction_gym.world.tasks import KINDS, make_task

SCENE = Task("t", initial_state={
    "objects": [{"id": "mug_l", "cls": "mug", "color": "red", "pos": [-0.15, 0.32, 0]},
                {"id": "mug_r", "cls": "mug", "color": "red", "pos": [0.15, 0.32, 0]},
                {"id": "mug_b", "cls": "mug", "color": "blue", "pos": [0.0, 0.45, 0]},
                {"id": "apple", "cls": "apple", "color": "green", "pos": [0.25, 0.45, 0], "height": 0.07}],
    "places": [{"id": "sink", "cls": "sink", "color": "grey", "pos": [0.3, 0.14, 0]}]})


def _view(task=SCENE):
    st = {"scene": TabletopScene().reset(task, random.Random(0)), "skill": None}
    return view(st, rasterize(st["scene"], Camera()))


def run(task_id: str, *sets: str, seed: int = 0, bundle: str = "robot_voice"):
    comp = Composition.bundle(bundle)
    for s in sets:
        comp.set(s)
    r = compose(comp.resolve())
    task = next(t for t in r.tasks if task_id in t.id)
    return asyncio.run(run_episode(r, EpisodeContext(task, seed, None, {}, "test")))


# ---------------------------------------------------------------- camera and references


def test_the_camera_sees_every_object_and_png_round_trips():
    sc = TabletopScene().reset(SCENE, random.Random(0))
    r = rasterize(sc, Camera())
    px = r.pixels()
    assert {"mug_l", "mug_r", "mug_b", "apple", "sink", "gripper"} <= set(px)
    w, h, pixels = png.decode(r.png())
    assert (w, h) == (128, 96) and [c for p in pixels for c in p] == r.rgb


def test_references_single_out_the_object_or_are_ambiguous_on_purpose():
    v = _view()
    assert [o["id"] for o in v["objects"]][:2] == ["mug_l", "mug_b"] or v["objects"][0]["id"] == "mug_l"  # left to right
    assert refer(v, "apple") == "the apple"
    assert refer(v, "mug_b") == "the blue mug"
    assert refer(v, "mug_l") == "the red mug on the left"
    assert refer(v, "mug_r", "zh") == "右边那个红色的杯子"
    assert refer(v, "mug_r", ambiguous=True) == "the mug"
    assert refer(v, "sink", "zh") == "水槽"


def test_an_object_hidden_from_the_camera_cannot_be_referred_to():
    hidden = Task("h", initial_state={**SCENE.initial_state, "objects": SCENE.initial_state["objects"] + [
        {"id": "cube", "cls": "cube", "color": "yellow", "pos": [0.0, 0.47, 0], "height": 0.03, "size": 0.02}]})
    v = _view(hidden)  # the small cube stands right behind the blue mug
    assert "cube" not in {o["id"] for o in v["objects"]} and refer(v, "cube") is None


# ---------------------------------------------------------------- the episode


def test_a_wrong_pick_is_corrected_and_the_motion_cut_within_a_second():
    ep, env, agent = run("spatial-zh", "agent.wrong_first=true")
    out = ep["eval"]["outcome"]
    (r,) = out["reactions"]
    assert r["label"] == "correct_target" and r["cut"] and r["stop_ms"] < 1000
    assert out["success"] and out["wrong_starts"] == 1
    fix = next(t for t in ep["turns"] if t.get("label") == "correct_target")
    assert fix["text"].startswith("不对，是") and fix.get("intent") == "correction"
    started = next(e["t"] for e in ep["world"]["events"] if e["type"] == "skill_started")
    assert 250 <= fix["start_time"] - started <= 1200  # a visual reaction, not an instant one
    motions = ep["world"]["motion"]
    assert motions[0]["end_time"] - motions[0]["start_time"] < 2000 and not any(t["role"] == "robot" for t in ep["turns"])


@pytest.mark.parametrize("kind", KINDS)
def test_every_kind_of_task_is_solved_by_the_rule_baseline(kind):
    ep, env, agent = run(f"{kind}-en")
    out = ep["eval"]["outcome"]
    assert out["success"], (kind, out)
    assert not any(t["role"] == "user" and t.get("label") == "confirm_done" for t in ep["turns"])  # no thanks
    users = [t for t in ep["turns"] if t["role"] == "user"]
    assert all(b["start_time"] - a["end_time"] >= 400 or b.get("label") == "shout_stop"
               for a, b in zip(users, users[1:]))  # never two lines back to back
    if kind == "ambiguous":
        assert out["clarified"]
    if kind in ("miss", "slip"):
        (f,) = out["failures"]
        assert f["reported_ms"] is not None and f["reported_ms"] < 4000
    if kind == "change":
        assert out["reactions"][0]["label"] == "change_mind" and out["reactions"][0]["cut"]


def test_the_agent_never_sees_the_world_state():
    class Spy:
        def __init__(self, inner):
            self.inner, self.streams, self.views = inner, set(), []

        def describe(self):
            return self.inner.describe()

        def act(self, t, obs):
            for f in obs:
                self.streams.add(f.stream)
                if isinstance(f.data, VideoFrame):
                    self.views.append(f.data.view)
            return self.inner.act(t, obs)

    comp = Composition.bundle("robot_voice")
    r = compose(comp.resolve())
    make = r.agent_factory
    spies = []
    r.agent_factory = lambda ep: spies.append(Spy(make(ep))) or spies[-1]
    task = next(t for t in r.tasks if "change-en" in t.id)
    asyncio.run(run_episode(r, EpisodeContext(task, 0, None, {}, "spy")))
    (spy,) = spies
    assert spy.streams <= {"session", "user.speech", CAMERA, "tool.result"} and CAMERA in spy.streams
    assert spy.views and all(v is None for v in spy.views)


def test_a_fixed_seed_replays_frame_for_frame():
    def trace():
        ep, env, _ = run("slip-zh", seed=3)
        return [(f.t, f.stream, hashlib.sha1(f.data.png).hexdigest() if isinstance(f.data, VideoFrame) else repr(f.data))
                for f in env.log if f.stream in (CAMERA, EVENT, VIEW, "user.speech", "policy.speech")]
    assert trace() == trace()


def test_fork_at_the_start_is_exact_and_a_generative_renderer_refuses_mid_episode():
    task = make_task(0, "unique", "en")
    world = RobotWorld()
    st = world.init_state(task, random.Random(1))
    a, b = world.fork(st, 2)

    async def go(s):
        out = []
        for t, inbox in ((0, []), (100, [Frame("policy.tool_call", 100, ToolCall("c1", "put", {"object": task.criteria["goal"]["object"], "target": "sink"}))])):
            out += (await world.step(s, t, inbox))[0]
        t = 100
        while s["skill"] is not None:
            t += world.tick_ms
            out += (await world.step(s, t, []))[0]
        return [(f.t, f.stream, f.data.png if isinstance(f.data, VideoFrame) else f.data) for f in out]
    assert asyncio.run(go(a)) == asyncio.run(go(b))

    gen = RobotWorld(render=CosmosTransfer("http://127.0.0.1:9"))
    s = gen.init_state(task, random.Random(1))
    assert len(gen.fork(s, 2)) == 2  # at t=0: fine
    s["t"] = 500
    with pytest.raises(RuntimeError, match="fork at t=0"):
        gen.fork(s, 2)


# ---------------------------------------------------------------- Cosmos client


class _Server:
    """A stand-in render server: echoes the raster's own RGB, or (``recolor`` times) returns it with red turned blue."""

    def __init__(self, recolor: int = 0):
        self.recolor, self.calls = recolor, []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
                outer.calls.append((self.path, body))
                if self.path == "/sessions":
                    out = {"session": "s1"}
                else:
                    frames = body["rgb"]
                    if outer.recolor > 0:
                        outer.recolor -= 1
                        frames = [_recolor(x) for x in frames]
                    out = {"frames": frames, "compute_ms": 240}
                data = json.dumps(out).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_DELETE(self):
                outer.calls.append(("DELETE", self.path))
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

        self.httpd = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"


def _recolor(b64: str) -> str:
    w, h, px = png.decode(base64.b64decode(b64))
    flat = [c for p in px for c in ((p[2], p[1], p[0]) if p[0] > p[1] + 40 and p[0] > p[2] + 40 else p)]
    return base64.b64encode(png.encode(w, h, flat)).decode()


def test_colours_are_named_by_hue_whatever_the_light():
    from interaction_gym.world.render import COLORS, color_name, same_color

    for name, rgb in COLORS.items():
        for k in (1.0, 0.6):  # lit and in shade
            dim = tuple(c * k for c in rgb)
            assert same_color(name, dim), (name, k)
            if name not in ("brown", "grey", "white", "black"):
                assert color_name(dim) == name
    assert not same_color("yellow", COLORS["orange"]) and not same_color("red", COLORS["orange"])


def test_an_object_still_drawn_where_it_started_after_it_moved_is_a_ghost():
    from interaction_gym.world.render import check_ghosts, interior

    task = Task("g", initial_state={"objects": [{"id": "cube", "cls": "cube", "color": "blue", "pos": [-0.15, 0.40, 0], "height": 0.05}],
                                    "places": [{"id": "tray", "cls": "tray", "color": "green", "pos": [0.20, 0.20, 0]}]})
    world = RobotWorld()
    st = world.init_state(task, random.Random(0))
    sc, cam = st["scene"], Camera()
    before = rasterize(sc, cam)
    origin = interior(before, {"cube"})
    sc["objects"]["cube"]["pos"], sc["objects"]["cube"]["in"] = [0.20, 0.20, 0.0], "tray"  # moved into the tray
    after = rasterize(sc, cam)
    assert check_ghosts(after.png(), after, sc, origin) == {}  # drawn where it is now
    assert set(check_ghosts(before.png(), after, sc, origin)) == {"cube"}  # still drawn where it started


def test_cosmos_chunks_that_change_an_objects_colour_are_resampled():
    srv = _Server(recolor=1)
    try:
        world = RobotWorld(render=CosmosTransfer(srv.url, retries=2))
        st = world.init_state(SCENE, random.Random(0))
        frames, _ = asyncio.run(world.step(st, 0, []))
        cam = next(f for f in frames if f.stream == CAMERA)
        (rep,) = st["renders"]
        assert rep["tries"] == 2 and rep["check"]["ok"]  # the first try turned the red mugs blue: asked again
        assert check_colors(cam.data.png, rasterize(st["scene"], Camera()), st["scene"])["ok"]
        opened = srv.calls[0][1]
        assert "A red ceramic coffee mug" in opened["prompt"] and "left of the table" in opened["prompt"] and (opened["width"], opened["height"]) == (128, 96)
    finally:
        srv.httpd.shutdown()


def test_a_chunk_that_stays_wrong_is_kept_and_flagged():
    srv = _Server(recolor=5)
    try:
        world = RobotWorld(render=CosmosTransfer(srv.url, retries=1))
        st = world.init_state(SCENE, random.Random(0))
        asyncio.run(world.step(st, 0, []))
        (rep,) = st["renders"]
        assert rep["tries"] == 2 and not rep["check"]["ok"]
        mug = rep["check"]["objects"]["mug_l"]
        assert mug["expected"] == "red" and not mug["ok"]
    finally:
        srv.httpd.shutdown()


# ---------------------------------------------------------------- the bundle


def test_the_bundle_runs_from_the_cli(tmp_path):
    assert main(["run", "robot_voice", "--out", str(tmp_path), "--limit", "3", "--set", "viewer.disabled=true"]) == 0
    eps = [json.loads(x) for x in (tmp_path / "episodes.jsonl").read_text().splitlines()]
    assert len(eps) == 3 and all(e["eval"]["outcome"]["success"] for e in eps)
    e = eps[0]
    assert e["video"][0]["stream"] == CAMERA and (tmp_path / e["video"][0]["image"]["uri"]).exists()
    assert {"events", "views", "motion"} <= set(e["world"]) and e["meta"]["roles"]["user"]["perceives"] == ["policy.speech", EVENT, VIEW]
    for b in ("robot_voice_ab", "robot_voice_vlm"):
        assert main(["run", b, "--dump-config"]) == 0


def test_the_ab_bundle_runs_both_arms_against_the_mock_render_server(tmp_path, monkeypatch):
    from tools.cosmos_render_server import MockSession, serve

    httpd = serve(0, lambda req: MockSession(req, 1))  # every session's first chunk comes back recoloured
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    monkeypatch.setenv("IG_RENDER_URL", f"http://127.0.0.1:{httpd.server_address[1]}")
    try:
        assert main(["run", "robot_voice_ab", "--out", str(tmp_path), "--ids", "robot-002-spatial-zh", "--set", "viewer.disabled=true"]) == 0
    finally:
        httpd.shutdown()
    (native,) = [json.loads(x) for x in next(tmp_path.glob("*/native/episodes.jsonl")).read_text().splitlines()]
    (cosmos,) = [json.loads(x) for x in next(tmp_path.glob("*/cosmos/episodes.jsonl")).read_text().splitlines()]
    assert native["eval"]["outcome"]["success"] and cosmos["eval"]["outcome"]["success"]
    renders = cosmos["eval"]["outcome"]["world"]["renders"]
    assert renders[0]["tries"] == 2 and all(r["check"]["ok"] for r in renders)  # the recoloured first chunk was re-sampled
    assert cosmos["eval"]["outcome"]["world"]["render"]["name"] == "cosmos_transfer"
    # the same start: what the user said first is the same in both arms; the frames differ (blurred) and land later
    assert native["turns"][0]["text"] == cosmos["turns"][0]["text"]
    assert cosmos["video"][1]["t"] > native["video"][1]["t"]



def test_the_cascaded_agent_hears_the_user_sees_the_camera_and_reports(monkeypatch):
    """robot_voice_cascaded with fake servers: the user's TTS is a tone as long as the words, the ASR hands back the
    user's lines in order, the VLM puts the goal object away when asked and says so when the robot reports."""
    import array as _array
    import math

    from interaction_gym.agents.cascaded import ToolChat
    from interaction_gym.audio import Audio
    from interaction_gym.clients import OpenAISpeech, OpenAITranscribe

    said, calls = [], []

    async def synth(self, text, voice="default", instructions=None, ref_audio=None, ref_text=None, language=None, seed=None):
        if voice != "robo":
            said.append(text)
        n = round(len(text.split()) / 3.0 * 16000)
        return Audio(_array.array("h", (int(4000 * math.sin(i / 8)) for i in range(n))), 16000)

    async def transcribe(self, audio, language=None):
        return said.pop(0) if said else ""

    async def complete(self, messages, tools, **kw):
        calls.append(messages)
        last = messages[-1]["content"]
        text = last[-1]["text"] if isinstance(last, list) else last
        if text.startswith("[robot]"):
            return {"content": "Done." if "finished" in text else "", "tool_calls": [], "completion_tokens": 3, "wall_ms": 1}
        if "Put" in text or "put" in text:
            g = goal
            return {"content": "Okay.", "tool_calls": [{"name": "put", "arguments": {"object": g["object"], "target": g["place"]}}],
                    "completion_tokens": 20, "wall_ms": 1}
        return {"content": "", "tool_calls": [], "completion_tokens": 1, "wall_ms": 1}

    monkeypatch.setattr(OpenAISpeech, "synth", synth)
    monkeypatch.setattr(OpenAITranscribe, "transcribe", transcribe)
    monkeypatch.setattr(ToolChat, "complete", complete)
    comp = Composition.bundle("robot_voice_cascaded")
    comp.set("agent.voices={en: robo, zh: robo}")
    r = compose(comp.resolve())
    task = next(t for t in r.tasks if "unique-en" in t.id)
    goal = task.criteria["goal"]
    ep, env, agent = asyncio.run(run_episode(r, EpisodeContext(task, 0, None, {}, "test")))
    out = ep["eval"]["outcome"]
    assert out["success"] and out["false_claims"] == 0, out
    assert ep["eval"]["interaction"]["completed"] and not agent.busy  # it ends by itself, not at max_ms
    robot = next(e for e in agent.events if e["kind"] == "robot")
    assert "finished" in robot["notes"][0]  # the robot's report started a round of its own: it answered "Done." (here the
    assert any(e["kind"] == "llm" and e["content"] == "Done." and e["t"] >= robot["t"] for e in agent.events)  # user's thanks cut it)
    first = calls[0][-1]["content"]
    assert first[0]["type"] == "image_url" and "put" in first[1]["text"].lower()
    assert all(sum(1 for m in c for p in (m["content"] if isinstance(m["content"], list) else []) if p.get("type") == "image_url") == 1 for c in calls)


def test_a_skill_with_nothing_to_do_answers_at_once():
    world = RobotWorld()
    st = world.init_state(SCENE, random.Random(0))
    asyncio.run(world.step(st, 0, []))
    st["scene"]["gripper"]["held"] = "apple"
    out, wake = asyncio.run(world.step(st, 33, [Frame("policy.tool_call", 33, ToolCall("c1", "pick", {"object": "apple"}))]))
    (res,) = [f.data for f in out if f.stream != CAMERA]
    assert "nothing to do" in res.content and not res.error and st["skill"] is None and wake is None



def test_the_render_session_is_closed_when_the_episode_ends(monkeypatch):
    srv = _Server()
    try:
        monkeypatch.setattr("interaction_gym.world.render.NativeRender", lambda: CosmosTransfer(srv.url, retries=0))
        ep, env, agent = run("unique-en")  # the driver closes every node: the world closes its render session
        assert ep["eval"]["outcome"]["success"] and [c for c in srv.calls if c[0] == "DELETE"] == [("DELETE", "/sessions/s1")]
    finally:
        srv.httpd.shutdown()


def _steps(world, st, t, calls=()):
    out, wake = asyncio.run(world.step(st, t, [Frame("policy.tool_call", t, c) for c in calls]))
    return [f.data for f in out if f.stream not in (CAMERA, VIEW)], wake


def test_a_paused_skill_holds_still_and_resumes_or_is_cancelled():
    skills = ("put", "pick", "stop", "pause", "resume")
    world = RobotWorld(skills=skills)
    st = world.init_state(SCENE, random.Random(0))
    _steps(world, st, 0)
    _steps(world, st, 0, [ToolCall("c1", "put", {"object": "apple", "target": "sink"})])
    t = 0
    for _ in range(10):
        t += 33
        _steps(world, st, t)
    out, wake = _steps(world, st, t, [ToolCall("p1", "pause", {})])
    assert wake is None and st["skill"] is None and st["paused"]["id"] == "c1"
    assert any(getattr(o, "content", "").startswith("paused put(") for o in out)
    assert any(isinstance(o, dict) and o["type"] == "skill_paused" for o in out)
    pos = list(st["scene"]["gripper"]["pos"])
    assert "call resume()" in world.session(SCENE)["instructions"]
    out, wake = _steps(world, st, t + 500, [ToolCall("r1", "resume", {})])
    assert wake is not None and "started put(" in next(o.content for o in out if getattr(o, "id", "") == "r1")
    t += 500
    while wake is not None:  # it carries on from where it stopped and finishes under the original call id
        t = wake
        out, wake = _steps(world, st, t)
    assert pos != list(st["scene"]["gripper"]["pos"]) and st["scene"]["objects"]["apple"]["in"] == "sink"
    assert any(getattr(o, "id", "") == "c1:done" and "finished" in o.content for o in out)

    st = world.init_state(SCENE, random.Random(0))
    _steps(world, st, 0)
    _steps(world, st, 0, [ToolCall("c1", "put", {"object": "apple", "target": "sink"})])
    _steps(world, st, 33)
    _steps(world, st, 66, [ToolCall("p1", "pause", {})])
    out, _ = _steps(world, st, 99, [ToolCall("c2", "put", {"object": "mug_b", "target": "sink"})])
    assert [o.id for o in out if hasattr(o, "id")][:2] == ["c1:done", "c2"] and "cancelled" in out[0].content and "paused" not in st


def test_a_barge_in_pauses_the_arm_like_it_cuts_speech(monkeypatch):
    """change-en with fake servers: the user changes their mind while the first put runs; the barge-in that would cut
    the agent's speech pauses the arm (before the words are transcribed), then the VLM redirects it."""
    import array as _array
    import math

    from interaction_gym.agents.cascaded import ToolChat
    from interaction_gym.audio import Audio
    from interaction_gym.clients import OpenAISpeech, OpenAITranscribe

    said, calls = [], []

    async def synth(self, text, voice="default", instructions=None, ref_audio=None, ref_text=None, language=None, seed=None):
        if voice != "robo":
            said.append(text)
        n = round(len(text.split()) / 3.0 * 16000)
        return Audio(_array.array("h", (int(4000 * math.sin(i / 8)) for i in range(n))), 16000)

    async def transcribe(self, audio, language=None):
        return said.pop(0) if said else ""

    async def complete(self, messages, tools, **kw):
        calls.append(messages)
        last = messages[-1]["content"]
        text = last[-1]["text"] if isinstance(last, list) else last
        if text.startswith("[robot]"):
            return {"content": "Done." if "finished" in text else "", "tool_calls": [], "completion_tokens": 3, "wall_ms": 1}
        g = None
        if "instead" in text.lower() or "changed my mind" in text.lower() or "actually" in text.lower():
            g = new
        elif "put" in text.lower() or "move" in text.lower():
            g = first
        if g is None:
            return {"content": "", "tool_calls": [], "completion_tokens": 1, "wall_ms": 1}
        return {"content": "OK.", "tool_calls": [{"name": "put", "arguments": {"object": g["object"], "target": g["place"]}}],
                "completion_tokens": 20, "wall_ms": 1}

    monkeypatch.setattr(OpenAISpeech, "synth", synth)
    monkeypatch.setattr(OpenAITranscribe, "transcribe", transcribe)
    monkeypatch.setattr(ToolChat, "complete", complete)
    comp = Composition.bundle("robot_voice_cascaded")
    comp.set("agent.voices={en: robo, zh: robo}")
    r = compose(comp.resolve())
    task = next(t for t in r.tasks if "change-en" in t.id)
    first = task.criteria["goal"]
    new = {**first, **task.scenario["change_mind"]}
    ep, env, agent = asyncio.run(run_episode(r, EpisodeContext(task, 0, None, {}, "test")))
    out = ep["eval"]["outcome"]
    turn = next(t for t in ep["turns"] if t.get("label") == "change_mind")
    reflex = next(e for e in agent.events if e["kind"] == "reflex")
    barge = agent.ep.barge_in_ms + agent.hold_ms
    assert reflex["name"] == "pause" and barge - 40 <= reflex["t"] - turn["start_time"] <= barge + 100  # (20 ms VAD frames)
    (r,) = out["reactions"]
    assert out["success"] and r["cut"] and r["stop_ms"] <= barge + 100, r
    assert any(e["type"] == "skill_paused" for e in ep["world"]["events"])


# ---------------------------------------------------------------- the chunk interface (actions: chunk)


@pytest.mark.parametrize("kind", KINDS)
def test_every_kind_of_task_is_solved_streaming_actions(kind):
    """The rule agent servoing its own skills on robot.state, one robot.action per step: the same tasks as with skill
    calls, the user reacting to what it reads off the motion."""
    ep, env, agent = run(f"{kind}-en", bundle="robot_voice_chunk")
    out = ep["eval"]["outcome"]
    assert out["success"], (kind, out)
    assert not any(t.get("text", "").startswith("It's not done yet") for t in ep["turns"])  # it saw the arm working
    calls = [f for f in env.log if f.stream == "policy.tool_call"]
    assert not calls and any(f.stream == "robot.action" for f in env.log)
    if kind == "ambiguous":
        assert out["clarified"]
    if kind in ("miss", "slip"):
        (f,) = out["failures"]
        assert f["reported_ms"] is not None and f["reported_ms"] < 4000
    if kind == "change":
        (r,) = out["reactions"]
        assert r["label"] == "change_mind" and r["cut"] and r["stop_ms"] < 1000


def test_streaming_actions_a_wrong_pick_is_corrected_and_put_back():
    ep, env, agent = run("spatial-zh", "agent.wrong_first=true", bundle="robot_voice_chunk")
    out = ep["eval"]["outcome"]
    (r,) = out["reactions"]
    assert out["success"] and r["label"] == "correct_target" and r["cut"] and r["stop_ms"] < 1000
    inferred = [e for e in ep["world"]["events"] if e["type"] == "skill_started" and e.get("skill") == "pick"]
    assert inferred[0]["inferred"] and inferred[0]["target"] != out["goal"]["object"]  # read off the motion


def test_a_stalled_action_stream_stops_the_arm():
    world = RobotWorld(actions="chunk", action_hold_ms=300)
    st = world.init_state(SCENE, random.Random(0))
    asyncio.run(world.step(st, 0, []))
    out, wake = asyncio.run(world.step(st, 0, [Frame("robot.action", 0, {"v": [0.2, 0.0, 0.0]})]))
    assert any(f.stream == "robot.state" for f in out) or wake is not None
    x0 = st["scene"]["gripper"]["pos"][0]
    t = wake
    while wake is not None and t < 2000:
        out, wake = asyncio.run(world.step(st, t, []))
        t = wake if wake is not None else t
    moved = st["scene"]["gripper"]["pos"][0] - x0
    assert wake is None and 0.05 < moved < 0.2 * 0.40  # ~300 ms at 0.2 m/s, then it holds still
    assert world.session(SCENE, st)["tools"] == [] and world.session(SCENE, st)["context"]["action"]["hold_ms"] == 300


def test_the_cascaded_robot_sends_one_skill_per_reply(monkeypatch):
    from interaction_gym.core import AgentSpec
    from interaction_gym.world.agents import CascadedRobotAgent

    async def seen(self, messages):
        return {"content": "OK.", "tool_calls": [{"name": "put_back", "arguments": {}}, {"name": "put", "arguments": {"object": "a", "target": "b"}}],
                "completion_tokens": 5, "wall_ms": 1}

    monkeypatch.setattr(CascadedRobotAgent, "_complete_seen", seen)
    agent = CascadedRobotAgent(AgentSpec(audio="user.audio", sr=16000), None, None, None)
    res = asyncio.run(agent._complete([{"role": "user", "content": "go"}]))
    assert [c["name"] for c in res["tool_calls"]] == ["put_back"]
    assert any(e["kind"] == "dropped_calls" and e["dropped"] == ["put"] for e in agent.events)


def test_a_second_pause_can_still_be_resumed(monkeypatch):
    """A resumed motion is still the call it carries on: paused again, resume() is not "already running" (ms1: the
    arm sat paused for 36 s, every resume() dropped)."""
    from interaction_gym.core import AgentSpec
    from interaction_gym.tools import ToolResult
    from interaction_gym.world.agents import CascadedRobotAgent

    async def seen(self, messages):
        return {"content": "", "tool_calls": [{"name": "resume", "arguments": {}}], "completion_tokens": 1, "wall_ms": 1}

    async def passthrough(self, f):
        pass

    monkeypatch.setattr(CascadedRobotAgent, "_complete_seen", seen)
    monkeypatch.setattr(CascadedRobotAgent.__mro__[1], "_on_result", passthrough)
    agent = CascadedRobotAgent(AgentSpec(audio="user.audio", sr=16000), None, None, None)
    agent.running = ("put", {"object": "a", "target": "b"})
    agent.history = [{"role": "assistant", "content": "", "tool_calls": [{"id": "c3", "function": {"name": "resume", "arguments": "{}"}}]}]
    agent.awaiting = {"c3": None}
    asyncio.run(agent._on_result(Frame("robot.result", 0, ToolResult("c3", "resume", "started put(a, b) again (resumed)"))))
    assert agent.running == ("put", {"object": "a", "target": "b"})
    agent.moving, agent.paused = False, True
    res = asyncio.run(agent._complete([{"role": "user", "content": "go on"}]))
    assert [c["name"] for c in res["tool_calls"]] == ["resume"]


def test_a_put_while_holding_another_object_puts_that_one_back_first():
    world = RobotWorld()
    st = world.init_state(SCENE, random.Random(0))
    _steps(world, st, 0)
    sc = st["scene"]
    sc["gripper"]["held"], sc["gripper"]["open"] = "apple", False
    sc["objects"]["apple"]["origin"] = list(sc["objects"]["apple"]["pos"])
    out, wake = _steps(world, st, 0, [ToolCall("c1", "put", {"object": "mug_b", "target": "sink"})])
    ack = next(o for o in out if getattr(o, "id", "") == "c1")
    assert not ack.error and "putting apple back first" in ack.content
    t = 0
    while wake is not None and t < 20000:
        t = wake
        out, wake = _steps(world, st, t)
    assert sc["objects"]["mug_b"]["in"] == "sink" and sc["objects"]["apple"]["in"] is None and sc["gripper"]["held"] is None
    assert math.dist(sc["objects"]["apple"]["pos"][:2], SCENE.initial_state["objects"][3]["pos"][:2]) < 0.01


def test_a_missed_grasp_is_retried_without_a_word_and_the_user_does_not_ask(monkeypatch):
    import array as _array

    from interaction_gym.agents.cascaded import ToolChat
    from interaction_gym.audio import Audio
    from interaction_gym.clients import OpenAISpeech, OpenAITranscribe

    said = []

    async def synth(self, text, voice="default", instructions=None, ref_audio=None, ref_text=None, language=None, seed=None):
        if voice != "robo":
            said.append(text)
        n = round(len(text.split()) / 3.0 * 16000)
        return Audio(_array.array("h", (int(4000 * math.sin(i / 8)) for i in range(n))), 16000)

    async def transcribe(self, audio, language=None):
        return said.pop(0) if said else ""

    async def complete(self, messages, tools, **kw):
        last = messages[-1]["content"]
        text = last[-1]["text"] if isinstance(last, list) else last
        put = [{"name": "put", "arguments": {"object": goal["object"], "target": goal["place"]}}]
        if text.startswith("[robot]") and "failed" in text:
            return {"content": "Sorry, I missed it. Trying again.", "tool_calls": put, "completion_tokens": 9, "wall_ms": 1}
        if text.startswith("[robot]"):
            return {"content": "Done." if "finished" in text else "", "tool_calls": [], "completion_tokens": 3, "wall_ms": 1}
        if "put" in text.lower():
            return {"content": "OK.", "tool_calls": put, "completion_tokens": 20, "wall_ms": 1}
        return {"content": "", "tool_calls": [], "completion_tokens": 1, "wall_ms": 1}

    monkeypatch.setattr(OpenAISpeech, "synth", synth)
    monkeypatch.setattr(OpenAITranscribe, "transcribe", transcribe)
    monkeypatch.setattr(ToolChat, "complete", complete)
    comp = Composition.bundle("robot_voice_cascaded")
    comp.set("agent.voices={en: robo, zh: robo}")
    r = compose(comp.resolve())
    task = next(t for t in r.tasks if "miss-en" in t.id)
    goal = task.criteria["goal"]
    ep, env, agent = asyncio.run(run_episode(r, EpisodeContext(task, 0, None, {}, "test")))
    out = ep["eval"]["outcome"]
    assert out["success"], out
    (f,) = out["failures"]
    assert f["handled"] and f["retried_ms"] is not None and f["reported_ms"] is None  # it went again, saying nothing
    assert not any(t.get("label") == "report_check" for t in ep["turns"])  # the user saw it retry and did not ask
    assert any(e["kind"] == "silent_retry" for e in agent.events)
    assert ep["eval"]["interaction"]["completed"]


def test_the_cascaded_robot_does_not_start_speaking_once_the_person_has_begun():
    from interaction_gym.agents.cascaded import _Pending
    from interaction_gym.core import Segment
    from interaction_gym.core import AgentSpec
    from interaction_gym.world.agents import CascadedRobotAgent

    agent = CascadedRobotAgent(AgentSpec(audio="user.audio", sr=16000), None, None, None)
    agent.pending = [_Pending(1000, "say", Segment("a1", 1000, 500, None, text="Done."), None)]
    agent._turn_start = 950  # an onset, not yet a barge-in
    assert agent._release(1000) == [] and len(agent.pending) == 1
    agent._turn_start = None  # (it was a click: no turn) the words go out
    assert [f.data.text for f in agent._release(1100)] == ["Done."]


def test_the_cascaded_robot_says_nothing_on_the_steps_of_a_longer_task():
    from interaction_gym.core import AgentSpec
    from interaction_gym.world.agents import CascadedRobotAgent

    agent = CascadedRobotAgent(AgentSpec(audio="user.audio", sr=16000), None, None, None, quiet_steps=True)
    replies = []

    async def seen(messages):
        return replies.pop(0)

    agent._complete_seen = seen
    pick, place = [{"name": "pick", "arguments": {}}], [{"name": "place", "arguments": {}}]

    def reply(history, content, calls):
        agent.history = history
        replies.append({"content": content, "tool_calls": calls, "completion_tokens": 5, "wall_ms": 1})
        return asyncio.run(agent._complete([]))["content"]

    assert reply([{"role": "user", "content": "把方块放到托盘里"}], "好，我这就拿。", pick) == "好，我这就拿。"  # to the person
    assert reply([{"role": "tool", "tool_call_id": "c", "content": "Error: use the right hand"}], "我改用右手。", pick) == ""
    assert reply([{"role": "user", "content": "[robot] pick finished"}], "我把它交给左手。", place) == ""
    assert reply([{"role": "user", "content": "[robot] pick finished"}], "放哪个托盘？", place) == "放哪个托盘？"  # a question
    assert reply([{"role": "user", "content": "[robot] place finished"}], "好了，放进托盘了。", []) == "好了，放进托盘了。"  # the end
    assert [e["kind"] for e in agent.events].count("quiet_step") == 2


def test_a_reaction_due_right_after_the_users_own_turn_waits_a_breath():
    import asyncio
    import random
    from types import SimpleNamespace

    from interaction_gym.world import behaviours as B

    class Said(B._Reacting):
        name = "said"

        def line(self, user, st, t, what):
            return None

    user = SimpleNamespace(_busy=lambda st, t: False, _last_end=lambda st: SimpleNamespace(end=7049))
    beh = Said()
    st = {"world_q": {"said": [(6000, {})]}, "world_rng": {"said": random.Random(0)}, "events": {"said": 0}}
    assert asyncio.run(beh.act(user, st, 7049)) is None
    (d, _), = st["world_q"]["said"]
    assert 7049 + 400 <= d <= 7049 + 1400  # rescheduled, not said back to back
    beh.gap = None
    st["world_q"]["said"] = [(6000, {})]
    asyncio.run(beh.act(user, st, 7049))
    assert st["world_q"]["said"] == []  # no gap (a stop): taken at once


def test_a_skill_the_robot_stopped_itself_starts_no_reply(monkeypatch):
    """Seen on Isambard (change-zh): after a change of mind the VLM calls stop(), then put(); the stopped put's outcome
    ("put was stopped") started one more round: "Stopped. Shall I go on?" after the robot had already moved on."""
    import array as _array

    from interaction_gym.agents.cascaded import ToolChat
    from interaction_gym.audio import Audio
    from interaction_gym.clients import OpenAISpeech, OpenAITranscribe

    said, spoken = [], []

    async def synth(self, text, voice="default", instructions=None, ref_audio=None, ref_text=None, language=None, seed=None):
        (spoken if voice == "robo" else said).append(text)
        n = round(len(text.split()) / 3.0 * 16000)
        return Audio(_array.array("h", (int(4000 * math.sin(i / 8)) for i in range(n))), 16000)

    async def transcribe(self, audio, language=None):
        return said.pop(0) if said else ""

    async def complete(self, messages, tools, **kw):
        from interaction_gym.world.agents import NOW

        last = messages[-1]["content"]
        m = messages[-2] if isinstance(last, list) and last[-1]["text"] == NOW else messages[-1]  # (a picture follows a result)
        if m["role"] == "tool":
            if m["content"] == "stopped":
                return {"content": "OK, the other one.", "tool_calls": [{"name": "put", "arguments": {"object": new["object"], "target": new["place"]}}],
                        "completion_tokens": 9, "wall_ms": 1}
            return {"content": "", "tool_calls": [], "completion_tokens": 1, "wall_ms": 1}
        text = m["content"][-1]["text"] if isinstance(m["content"], list) else m["content"]
        if text.startswith("[robot]"):
            reply = "Stopped. Shall I go on?" if "was stopped" in text else "Done, it is there." if "finished" in text else ""
            return {"content": reply, "tool_calls": [], "completion_tokens": 3, "wall_ms": 1}
        low = text.lower()
        if "instead" in low or "changed my mind" in low or "actually" in low:
            return {"content": "", "tool_calls": [{"name": "stop", "arguments": {}}], "completion_tokens": 3, "wall_ms": 1}
        if "put" in low or "move" in low:
            return {"content": "OK.", "tool_calls": [{"name": "put", "arguments": {"object": first["object"], "target": first["place"]}}],
                    "completion_tokens": 20, "wall_ms": 1}
        return {"content": "", "tool_calls": [], "completion_tokens": 1, "wall_ms": 1}

    monkeypatch.setattr(OpenAISpeech, "synth", synth)
    monkeypatch.setattr(OpenAITranscribe, "transcribe", transcribe)
    monkeypatch.setattr(ToolChat, "complete", complete)
    comp = Composition.bundle("robot_voice_cascaded")
    comp.set("agent.voices={en: robo, zh: robo}")
    r = compose(comp.resolve())
    task = next(t for t in r.tasks if "change-en" in t.id)
    first = task.criteria["goal"]
    new = {**first, **task.scenario["change_mind"]}
    ep, env, agent = asyncio.run(run_episode(r, EpisodeContext(task, 0, None, {}, "test")))
    assert ep["eval"]["outcome"]["success"]
    assert "OK, the other one." in spoken and "Stopped. Shall I go on?" not in spoken, spoken
    assert any("was stopped" in (m.get("content") or "") for m in agent.history if m["role"] == "user")  # it knows


def test_a_drawled_chinese_take_is_synthesized_again():
    import array as _array

    from interaction_gym.audio import Audio
    from interaction_gym.core import AgentSpec
    from interaction_gym.world.agents import CascadedRobotAgent

    durs = [8.0, 6.0, 3.5]

    class TTS:
        model = "fake"

        async def synth(self, text, voice, instructions=None, language=None):
            return Audio(_array.array("h", [0] * int(16000 * durs.pop(0))), 16000)

    agent = CascadedRobotAgent(AgentSpec(audio="user.audio", sr=16000), None, None, TTS(), min_cps=3.0)
    agent.out_sr = 16000
    audio, _ = asyncio.run(agent._synth("好了，左边那个红苹果已经放进水槽了。"))  # 15 characters
    assert audio.dur_ms == 3500 and not durs  # 8 s and 6 s are too slow; the third take is kept
    assert asyncio.run(agent._synth("好了，左边那个红苹果已经放进水槽了。"))[0].dur_ms == 3500  # cached


# ---------------------------------------------------------------- two arms


def _bi_world(**kw):
    from interaction_gym.world.scene import TWO_HANDS

    return RobotWorld(TabletopScene(hands=list(TWO_HANDS)), objects="full", skills=("pick", "place", "put", "handover", "home", "stop"), **kw)


BI_SCENE = Task("b", initial_state={
    "objects": [{"id": "cube", "cls": "cube", "color": "green", "pos": [0.22, 0.40, 0], "height": 0.05},
                {"id": "can", "cls": "can", "color": "blue", "pos": [-0.20, 0.36, 0], "height": 0.11}],
    "places": [{"id": "tray", "cls": "tray", "color": "blue", "pos": [-0.30, 0.14, 0]},
               {"id": "sink", "cls": "sink", "color": "grey", "pos": [0.30, 0.14, 0]}]})


def _until_idle(world, st, t, wake):
    out = []
    while wake is not None and t < 30000:
        t = wake
        o, wake = _steps(world, st, t)
        out += o
    return out, t


def test_two_hands_each_reach_their_side_and_hand_over_across():
    world = _bi_world()
    st = world.init_state(BI_SCENE, random.Random(0))
    _steps(world, st, 0)
    out, _ = _steps(world, st, 0, [ToolCall("c1", "put", {"object": "cube", "target": "tray"})])
    (err,) = [o for o in out if getattr(o, "id", "") == "c1"]
    assert err.error and "pick it with the right hand, handover() it, then place it with the left hand" in err.content
    out, _ = _steps(world, st, 0, [ToolCall("c2", "pick", {"object": "cube", "hand": "left"})])
    assert "the left hand cannot reach cube" in next(o for o in out if getattr(o, "id", "") == "c2").content
    sc, t = st["scene"], 0
    for k, (name, args) in enumerate([("pick", {"object": "cube"}), ("handover", {}), ("place", {"target": "tray"})]):
        out, wake = _steps(world, st, t, [ToolCall(f"p{k}", name, args)])
        assert not any(getattr(o, "error", False) for o in out), out
        done, t = _until_idle(world, st, t, wake)
        assert any(getattr(o, "id", "") == f"p{k}:done" and not o.error for o in done), done
        if name == "pick":
            assert sc["grippers"]["right"]["held"] == "cube"
        if name == "handover":
            assert sc["grippers"]["left"]["held"] == "cube" and sc["grippers"]["right"]["held"] is None
            assert sc["objects"]["cube"]["in"] is None and sc["objects"]["cube"]["pos"][2] > 0.15  # never put down
            evs = [o for o in done if isinstance(o, dict)]
            assert [e["type"] for e in evs if e["type"] in ("grasped", "handed_over")] == ["grasped", "handed_over"]
    assert sc["objects"]["cube"]["in"] == "tray" and sc["objects"]["cube"]["placed_by"] == "left"
    assert world.report(st)["held"] == {"left": None, "right": None}


def test_only_a_two_armed_world_offers_hands_and_handover():
    one = RobotWorld(skills=("pick", "put"))
    tools = {t.name: t for t in one.session(SCENE, one.init_state(SCENE, random.Random(0)))["tools"]}
    assert "hand" not in tools["put"].parameters["properties"]
    with pytest.raises(AssertionError, match="two hands"):
        RobotWorld(skills=("put", "handover"))
    two = _bi_world()
    s = two.session(BI_SCENE, two.init_state(BI_SCENE, random.Random(0)))
    tools = {t.name: t for t in s["tools"]}
    assert tools["put"].parameters["properties"]["hand"]["enum"] == ["left", "right"] and "handover" in tools
    assert "hand" not in tools["handover"].parameters["properties"] and "two arms" in s["instructions"]


@pytest.mark.parametrize("kind", ["cross", "same", "hand", "switch"])
def test_every_two_armed_task_is_solved_by_the_rule_baseline(kind):
    ep, _, _ = run(f"{kind}-zh", bundle="robot_voice_bimanual")
    out = ep["eval"]["outcome"]
    assert out["success"], (kind, out)
    started = [e for e in ep["world"]["events"] if e["type"] == "skill_started"]
    assert any(e["skill"] == "handover" for e in started) == (kind == "cross")
    if kind in ("hand", "switch"):
        assert out["wrong_hands"] == 0
        assert ep["turns"][0]["text"].startswith("请用")
    if kind == "switch":
        (r,) = out["reactions"]
        assert r["label"] == "change_mind" and r["cut"] and r["stop_ms"] < 1000
        assert next(t for t in ep["turns"] if t.get("label") == "change_mind")["text"].startswith("等一下，换")


def test_the_wrong_hand_is_corrected():
    ep, _, _ = run("hand-en", "agent.wrong_first=true", bundle="robot_voice_bimanual")
    out = ep["eval"]["outcome"]
    (r,) = out["reactions"]
    assert r["label"] == "correct_target" and r["cut"] and out["wrong_hands"] == 1 and out["success"]
    fix = next(t for t in ep["turns"] if t.get("label") == "correct_target")
    assert fix["text"].startswith("No, use your") and fix["text"].endswith("hand.")


MIDDLE = Task("m", initial_state={
    "objects": [{"id": "bowl", "cls": "bowl", "color": "blue", "pos": [0.0, 0.40, 0], "height": 0.05}],
    "places": [{"id": "basket", "cls": "basket", "color": "brown", "pos": [0.0, 0.12, 0]}]})


def _switch_hands(world, cut=30):
    """The left hand sent for the bowl in the middle and stopped part-way (a change of hand), then the right one."""
    st = world.init_state(MIDDLE, random.Random(0))
    _steps(world, st, 0)
    _, wake = _steps(world, st, 0, [ToolCall("a", "put", {"object": "bowl", "target": "basket", "hand": "left"})])
    t, gap = 0, 9.0
    for _ in range(cut):
        t = wake
        _, wake = _steps(world, st, t)
    _steps(world, st, t, [ToolCall("s", "stop", {})])
    out, wake = _steps(world, st, t, [ToolCall("b", "put", {"object": "bowl", "target": "basket", "hand": "right"})])
    gs = st["scene"]["grippers"]
    while wake is not None and t < 30000:
        t = wake
        o, wake = _steps(world, st, t)
        out += o
        gap = min(gap, gs["right"]["pos"][0] - gs["left"]["pos"][0])
    return st, out, gap


def test_a_hand_left_in_the_middle_moves_back_to_its_side_before_the_other_comes():
    world = _bi_world()
    st, out, gap = _switch_hands(world)
    start = next(o for o in out if getattr(o, "id", "") == "b")
    assert "the left hand moves back to its side first" in start.content
    assert any(getattr(o, "id", "") == "b:done" and not o.error for o in out)
    assert st["scene"]["objects"]["bowl"]["in"] == "basket" and st["scene"]["objects"]["bowl"]["placed_by"] == "right"
    assert gap > 0.2  # the hands never came near each other
    assert "aside" not in world._plan(st, "home", {})[2]  # (nothing in the way: no extra step)


def test_a_resumed_motion_says_which_hand_carries_on():
    from interaction_gym.world.scene import TWO_HANDS

    world = RobotWorld(TabletopScene(hands=list(TWO_HANDS)), objects="full", skills=("put", "pause", "resume", "stop"))
    st = world.init_state(MIDDLE, random.Random(0))
    _steps(world, st, 0)
    _, wake = _steps(world, st, 0, [ToolCall("a", "put", {"object": "bowl", "target": "basket", "hand": "left"})])
    _steps(world, st, wake, [ToolCall("p", "pause", {})])
    out, _ = _steps(world, st, wake + 500, [ToolCall("r", "resume", {})])
    (ev,) = [o for o in out if isinstance(o, dict) and o.get("type") == "skill_resumed"]
    assert ev["hand"] == "left"  # (scored as the wrong hand when the person had asked for the right one)
    assert "for a change" not in world.session(MIDDLE, st)["instructions"] and "another hand" in world.session(MIDDLE, st)["instructions"]


def test_step_reports_count_words_on_a_step_of_a_longer_task():
    ep, _, _ = run("cross-zh", bundle="robot_voice_bimanual")
    assert ep["eval"]["outcome"]["step_reports"] == 0  # the rule baseline speaks once, when the put is done


@pytest.mark.skipif(not __import__("os").path.exists(__import__("os").path.join(__import__("os").environ.get("IG_FRANKA_DIR", "/nonexistent"), "panda.xml")),
                    reason="needs mujoco and IG_FRANKA_DIR (Menagerie's franka_emika_panda)")
def test_the_two_franka_arms_never_touch_when_the_hand_is_switched():
    from interaction_gym.world.mjview import TWO_ARMS, MjView

    geo = MjView(arms=TWO_ARMS)
    cam = Camera(width=48, height=36, pos=(0.0, -0.22, 1.0), look=(0.0, 0.30, 0.0), fov=65.0)
    st, _, _ = _switch_hands(_bi_world(geometry=geo, camera=cam))
    assert st["scene"].get("arm_clash", 0) == 0
    mm, d = geo.pose(st["scene"], cam)  # the bowl, put in the basket, stands on its bottom (not sunk into it)
    assert st["scene"]["objects"]["bowl"]["in"] == "basket" and abs(d.mocap_pos[mm.obj_body["bowl"]][2] - 0.008) < 1e-6
    assert not st["scene"].get("arm_touch")  # no arm link on an object it did not hold
    sc = st["scene"]
    import mujoco

    mm, d = geo.pose(sc, cam)  # the checks themselves: an object where an arm link is is touched ...
    link = d.xpos[mujoco.mj_name2id(mm.model, mujoco.mjtObj.mjOBJ_BODY, "left/link4")]
    sc["objects"]["bowl"]["pos"], sc["objects"]["bowl"]["in"] = [float(link[0]), float(link[1]), float(link[2]) - 0.03], None
    geo.pose(sc, cam)
    assert sc["arm_touch"] == {"bowl": 1}
    # ... and both hands sent to one point do touch
    sc["grippers"]["left"]["pos"], sc["grippers"]["right"]["pos"] = [0.0, 0.3, 0.15], [0.02, 0.3, 0.15]
    geo.pose(sc, cam)
    assert sc["arm_clash"] == 1


@pytest.mark.skipif(not __import__("os").path.exists(__import__("os").path.join(__import__("os").environ.get("IG_FRANKA_DIR", "/nonexistent"), "panda.xml")),
                    reason="needs mujoco and IG_FRANKA_DIR (Menagerie's franka_emika_panda)")
def test_two_franka_arms_are_posed_on_both_grippers_and_turn_for_a_handover():
    import numpy as np

    from interaction_gym.world.mjview import TCP, TWO_ARMS, MjView

    geo = MjView(arms=TWO_ARMS)
    cam = Camera(width=96, height=72, pos=(0.0, -0.22, 1.0), look=(0.0, 0.30, 0.0), fov=65.0)
    world = _bi_world(geometry=geo, camera=cam)
    st = world.init_state(BI_SCENE, random.Random(0))
    sc = st["scene"]
    sc["grippers"]["left"]["pos"], sc["grippers"]["right"]["pos"] = [-0.1, 0.3, 0.2], [0.12, 0.38, 0.12]
    sc["grippers"]["left"]["tilt"] = 1.0
    mm, d = geo.pose(sc, cam)
    for h, g in sc["grippers"].items():
        R = d.xmat[mm.arms[h].hand_body].reshape(3, 3)
        want = geo._want(g["tilt"], sc["hands"][h].side)
        assert np.linalg.norm(d.xpos[mm.arms[h].hand_body] + R[:, 2] * TCP - (np.array(g["pos"]) + want[:, 2] * 0.03 * (1 - g["tilt"]))) < 0.005
    assert np.allclose(R[:, 2], [0, 0, -1], atol=0.05)  # the right hand points down
    left = d.xmat[mm.arms["left"].hand_body].reshape(3, 3)
    assert np.allclose(left[:, 2], [1, 0, 0], atol=0.05)  # the left one, turned, toward the middle
    r = geo.raster(sc, cam)
    assert {"cube", "tray", "sink", "gripper", "arm:link4"} <= set(r.pixels())  # (the turned left arm may hide the can)


# ---------------------------------------------------------------- multi-step tasks


def test_multistep_tasks_are_deterministic_and_unambiguous():
    from interaction_gym.world.tasks import MS_KINDS, make_multistep_tasks

    for bi in (False, True):
        a, b = make_multistep_tasks(16, bimanual=bi, natural=True), make_multistep_tasks(16, bimanual=bi, natural=True)
        assert [(t.id, t.initial_state, t.criteria, t.scenario) for t in a] == [(t.id, t.initial_state, t.criteria, t.scenario) for t in b]
        assert {t.scenario["kind"] for t in a} == set(MS_KINDS)
        for t in a:
            objs, places = t.initial_state["objects"], [p["cls"] for p in t.initial_state["places"]]
            assert len({(o["cls"], o["color"]) for o in objs}) == len(objs) and len(set(places)) == len(places)
            assert len({o["pos"][0] for o in objs}) == len(objs)  # no two on one spot
            goal = t.criteria["goal"]
            assert len(goal["objects"]) >= 2 and set(goal["objects"].values()) <= set(places)
            assert goal.get("order") == (list(goal["objects"]) if t.scenario["kind"] == "sequence" else None)
            if t.scenario["kind"] == "more":
                (extra,) = t.scenario["change_mind"]["objects"]
                assert extra not in goal["objects"] and extra in {o["id"] for o in objs}


@pytest.mark.parametrize("arms", [1, 2])
@pytest.mark.parametrize("kind", ["sort", "clear", "sequence", "more"])
@pytest.mark.parametrize("lang", ["zh", "en"])
def test_every_multistep_task_is_solved_by_the_rule_baseline(kind, lang, arms):
    if arms == 2:
        ep, _, _ = run(f"{kind}-{lang}", bundle="robot_voice_multistep")
    else:
        ep, _, _ = run(f"{kind}-{lang}", "tasks.multistep=true", "tasks.n=8", "env.max_ms=150000")
    out = ep["eval"]["outcome"]
    assert out["success"] and out["progress"] == 1.0, out
    assert out["wrong_starts"] == 0 and out["false_claims"] == 0 and out["step_reports"] == 0 and out["claims"] == 1
    if kind == "sequence":
        assert out["order_ok"]
    said = [t["text"] for t in ep["turns"] if t["role"] == "agent" and t.get("kind") is None]
    assert len(said) == (3 if kind == "more" else 2)  # "okay" (and "okay" to the addition), then "done" once at the end
    users = [t for t in ep["turns"] if t["role"] == "user"]
    assert not any(w in t["text"] for t in users for w in ("谢谢", "hank"))  # no pleasantries to a robot
    if kind == "more":
        assert any(t.get("label") == "change_mind" and ("也" in t["text"] or "too" in t["text"]) for t in users)


def test_two_armed_multistep_tasks_hand_objects_over():
    hand = 0
    for k in ("sort-zh", "sequence-en", "sort-en", "more-en"):
        ep, _, _ = run(k, bundle="robot_voice_multistep")
        hand += sum(e["type"] == "skill_started" and e["skill"] == "handover" for e in ep["world"]["events"])
    assert hand >= 3


def test_steps_out_of_order_are_corrected_and_scored(monkeypatch):
    from interaction_gym.world.agents import RuleRobotAgent

    items = RuleRobotAgent._items

    def backwards(self, text):  # the robot starts with the second step
        got = items(self, text)
        return got[::-1] if got and len(got) == 2 and not self.goal else got

    monkeypatch.setattr(RuleRobotAgent, "_items", backwards)
    ep, _, _ = run("sequence-zh", bundle="robot_voice_multistep")
    out = ep["eval"]["outcome"]
    fix = next(t for t in ep["turns"] if t.get("label") == "correct_target")
    assert fix["text"].startswith("不对，先把")
    assert out["wrong_starts"] >= 1 and out["success"] and out["order_ok"]  # corrected before the second was put down


def test_a_done_claim_before_every_object_is_in_is_false():
    from interaction_gym.world.score import robot_outcome

    ep, env, _ = run("clear-en", bundle="robot_voice_multistep")
    first = min(e["t"] for e in ep["world"]["events"] if e["type"] == "skill_done" and e["skill"] == "put")  # the first object in
    early = {"id": "x", "role": "agent", "text": "Done, it's all in.", "start_time": first + 10, "end_time": first + 900}
    out = robot_outcome({**ep, "turns": ep["turns"] + [early]}, env)
    assert out["claims"] == 2 and out["false_claims"] == 1 and out["step_reports"] == 1


@pytest.mark.skipif(not __import__("os").path.exists(__import__("os").path.join(__import__("os").environ.get("IG_FRANKA_DIR", "/nonexistent"), "panda.xml")),
                    reason="needs mujoco and IG_FRANKA_DIR (Menagerie's franka_emika_panda)")
@pytest.mark.parametrize("kind", ["clear-zh", "sort-zh"])
def test_two_franka_arms_sort_and_clear_without_touching_each_other_or_the_rest(kind):
    ep, env, _ = run(kind, "world.geometry=mujoco",
                     "world.camera={width: 96, height: 72, pos: [0.0, -0.22, 1.0], look: [0.0, 0.30, 0.0], fov: 65.0}", bundle="robot_voice_multistep")
    out = ep["eval"]["outcome"]
    assert out["success"] and out["world"]["arm_clash"] == 0
    assert not out["world"].get("arm_touch")  # (a tall bottle handed over is held high enough: no wrist in it)
    sc = env.sim.states["world"]["scene"]  # objects that share a place stand side by side, not in each other
    for p in {v for v in out["goal"]["objects"].values()}:
        xy = [sc["objects"][k]["pos"][:2] for k, v in out["goal"]["objects"].items() if v == p]
        assert all(math.dist(a, b) > 0.09 for i, a in enumerate(xy) for b in xy[i + 1:])
    assert Composition.bundle("robot_voice_multistep_mujoco").resolve()  # (the Cosmos / vision-LLM bundle is valid)


def test_a_resumed_skill_is_running_again_for_the_user():
    """ms1 ms-003: paused then resumed, the user still saw the arm as idle and said "not done yet" mid-motion."""
    from interaction_gym.world.behaviours import EVENT, track

    st = {"perceived": {"notes": {}}}
    ev = {"skill": "put", "target": "green_cube", "dest": "basket", "call": "call_1"}
    track(st, Frame(EVENT, 0, {"type": "skill_started", **ev}))
    track(st, Frame(EVENT, 100, {"type": "skill_paused", **ev}))
    assert st["perceived"]["notes"]["running"] is None and st["perceived"]["notes"]["idle_since"] == 100
    track(st, Frame(EVENT, 900, {"type": "skill_resumed", **ev}))
    assert st["perceived"]["notes"]["running"]["call"] == "call_1"
    track(st, Frame(EVENT, 2000, {"type": "skill_done", **ev}))
    assert st["perceived"]["notes"]["running"] is None


def test_place_reports_the_object_it_put_down_not_one_already_there():
    """ms1 ms-007: "place finished: blue_bottle is in tray" for each mug placed after the bottle."""
    world = _bi_world()
    st = world.init_state(BI_SCENE, random.Random(0))
    _steps(world, st, 0)
    t, last = 0, None
    for k, (name, args) in enumerate([("pick", {"object": "cube"}), ("handover", {}), ("place", {"target": "tray"}),
                                      ("pick", {"object": "can"}), ("place", {"target": "tray", "hand": "left"})]):
        out, wake = _steps(world, st, t, [ToolCall(f"p{k}", name, args)])
        done, t = _until_idle(world, st, t, wake)
        last = next(o for o in done if getattr(o, "id", "") == f"p{k}:done")
    assert st["scene"]["objects"]["cube"]["in"] == "tray" and last.content.endswith(": can is in tray"), last.content


def test_two_arms_tell_the_agent_which_hand_reaches_what():
    """Reviews (bi7, ms1): the first put often took the wrong hand and was refused; the list now says who reaches what."""
    world = _bi_world()
    st = world.init_state(BI_SCENE, random.Random(0))
    text = world.session(BI_SCENE, st)["instructions"]
    assert "- cube: a green cube" in text and "(only the right hand reaches it, at the start)" in text
    assert "- tray (place): a blue tray (only the left hand reaches it)" in text
    assert "reaches it" not in RobotWorld().session(SCENE, RobotWorld().init_state(SCENE, random.Random(0)))["instructions"]


def test_a_cascaded_agent_speaks_chinese_at_a_normal_pace_by_default():
    """The short-line pace rule is every cascaded agent's default in Chinese, not only the robot's."""
    from interaction_gym.agents.cascaded import SPEAK, CascadedAgent
    from interaction_gym.core import AgentSpec

    spec = AgentSpec(audio="user.audio", sr=16000)
    assert CascadedAgent(spec, None, None, None, language="Chinese").speak == SPEAK["Chinese"]
    assert CascadedAgent(spec, None, None, None, language="English").speak is None
    assert CascadedAgent(spec, None, None, None, language="Chinese", speak=None).speak is None
    assert CascadedAgent(spec, None, None, None, language="Chinese", speak="慢一点。").speak == "慢一点。"
