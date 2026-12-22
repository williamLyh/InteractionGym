"""Exercise shipped recipes through the normal CLI, without external calls."""
import asyncio
import json
from pathlib import Path

import pytest

from interaction_gym.agents.replay import Call, ReplayTools
from interaction_gym.plugins import Composition, EpisodeContext, PluginError, compose
from interaction_gym.plugins.cli import main
from interaction_gym.tools import ToolCall

DEMOS = Path(__file__).resolve().parents[1] / "examples" / "demos"
CALLS = {"alarm": 2, "vscode": 9, "cua": 85, "pua": 16, "gameplay": 79, "arm": 18, "g1": 29,
         "a-clinic": 0, "b-housing": 2, "c-checkup": 0, "d-parcel": 3, "e-news": 0, "f-bank": 4}


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.mark.parametrize("name", CALLS)
def test_reference_episode(name, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = str(DEMOS / f"{name}.yml")
    assert main(["run", path, "--out", str(tmp_path), "--seeds", "0,1"]) == 0
    episodes = read_rows(tmp_path / "episodes.jsonl")
    assert len(episodes) == 2 and (tmp_path / "index.html").exists()
    assert episodes[0]["turns"] == episodes[1]["turns"]
    record = episodes[0]
    assert record["meta"]["end_reason"] == "idle"
    assert record["meta"]["config"]["layers"][-1].endswith("#default")
    assert {t["role"] for t in record["turns"]} == {"user", "agent"}
    calls = [c for t in record["turns"] for c in t.get("tool_calls", [])]
    assert len(calls) == CALLS[name]
    assert all(not c.get("error") and c["result_time"] >= c["call_time"] for c in calls)
    if name == "arm":
        assert [c["content"] for c in calls if c["name"] == "stop"] == ["Stopped"]
    if name == "vscode":
        assert any(t["end_time"] == 16200 and t.get("unsaid") for t in record["turns"])
    if name == "alarm":
        ticks = read_rows(tmp_path / "decisions.jsonl")
        assert len(ticks) == 18
        at = {d["t"]: d for d in ticks}
        assert "07:00" not in at[500]["heard"].values() and at[500]["result"] is None
        assert at[2000]["result"] == "07:00"
        assert at[4500]["heard"]["user"].strip() == "Wait,"
        assert at[5500]["heard"]["user"] == "Wait, seven thirty."
        assert [(r["call_time"], r["result_time"], r["content"]) for r in at[5500]["targets"]] == [(5700, 5850, "07:30")]


@pytest.mark.parametrize("name", sorted(set(CALLS) - {"alarm"}))
def test_live_variant_resolves_without_servers(name):
    if name == "b-housing":
        pytest.importorskip("interaction_gym_fdbench")
    resolved = Composition.bundle(str(DEMOS / f"{name}.yml"), variant="live").resolve()
    assert resolved.layers[-1].endswith("#live")
    if name in ("cua", "pua", "vscode"):
        assert "{persona}" in resolved.configs["user"].tick_system
        assert resolved.configs["agent"].rules
    if name not in ("cua", "pua", "vscode", "arm", "b-housing"):
        run = compose(resolved)
        assert run.agent(EpisodeContext(run.tasks[0])) is not None


def test_phone_correction_reaches_prompt_and_checker():
    bundle = Composition.bundle(str(DEMOS / "pua.yml"), variant="live")
    for row in ("tasks", "machine"):
        bundle.set(row + ".env=cuttlefish")
        bundle.set(row + ".env_kw={}")
    bundle.set("user.instructions=Speak briefly.")
    bundle.set("agent.extra_rules=Double check the spelling.")
    run = compose(bundle.resolve())
    task, = run.tasks
    sc = task.scenario
    assert sc["withheld"]["value"] == "Maya Chen" and "Maya Chen" not in sc["first_turn"]
    assert sc["steps"][0]["spec"]["config"]["phone"] == "4155550148"
    assert sc["change"]["old"] == "06:45" and sc["change"]["new"] == "06:15"
    assert "6:15" in sc["change"]["want_new"] and sc["steps"][1]["spec"]["config"]["time"] == "06:15"
    ep = EpisodeContext(task)
    caller = run.make_env(ep).nodes["user"]
    assert "Speak briefly." in caller.source.messages(task, [])[0]["content"]
    assert "Double check the spelling." in run.agent(ep).rules
    bundle.set("tasks.values.contacts/add.name=Alex Rivera")
    assert compose(bundle.resolve()).tasks[0].scenario["withheld"]["value"] == "Alex Rivera"


def test_variants_layers_and_overrides(tmp_path):
    file = tmp_path / "new.yml"
    file.write_text("""default:
  - extends: minimal
  - set: {env.end_idle_ms: 900, user.voice.words_per_sec: 4}
remote:
  - extends: minimal
  - set: {env.max_ms: "${IG_TEST_REQUIRED_VARIABLE}"}
""")
    c = Composition.bundle(str(file))
    c.set("env.end_idle_ms=750")
    assert c.resolve().configs["env"].end_idle_ms == 750
    assert c.resolve().configs["user"].voice["words_per_sec"] == 4
    with pytest.raises(PluginError, match="unknown variant"):
        Composition.bundle(str(file), variant="missing")
    with pytest.raises(PluginError, match="no named variants"):
        Composition.bundle("minimal", variant="remote")
    with pytest.raises(PluginError, match="unknown row"):
        c.apply("- set: {mising.bad: 5}", "test")
    with pytest.raises(PluginError, match="must be in chronological order"):
        c = Composition.bundle(str(DEMOS / "alarm.yml"))
        c.set("agent.calls=[{t: 9, name: beep}, {t: 0, name: ring}]")
        compose(c.resolve())


def test_fixture_rejects_mismatches_without_consuming_result():
    backend = ReplayTools([Call(0, "type", {"text": "abc"}, "accepted", 50)])
    state = backend.reset(None, None)
    def send(text):
        return asyncio.run(backend.call(state, "agent", ToolCall("1", "type", {"text": text})))
    assert send("other").error
    assert send("abc").content == "accepted"
    assert send("abc").error


def test_audio_patch_and_independent_background(tmp_path):
    patches = DEMOS / "patches"
    fake = tmp_path / "fake.yml"
    fake.write_text("""- id: tts
  plugin: backend/tts_fake
  config: {sr: 24000}
- set: {user.voice.tts: tts, agent.voice.clone: false, user.voice.clone: false}
""")
    assert main(["run", str(DEMOS / "alarm.yml"), "--patch", str(patches / "voice.yml"),
                 "--patch", str(fake), "--out", str(tmp_path)]) == 0
    ep, = read_rows(tmp_path / "episodes.jsonl")
    assert ep["background"] and any(t.get("media") for t in ep["turns"])


@pytest.mark.parametrize(("name", "count"), [("openapps", 6), ("autowebworld", 8), ("conversation", 13), ("sop", 8)])
def test_site_suites(name, count, monkeypatch):
    from interaction_gym import Task
    from interaction_gym.integrations import autowebworld, browsergym, openapps

    integration = {"openapps": openapps, "autowebworld": autowebworld}.get(name)
    if integration:
        monkeypatch.setattr(integration, "make_task", lambda site, cue, seed: Task(f"{site}-{cue}-{seed}"))
    r = compose(Composition.bundle(str(DEMOS / "suites" / f"{name}.yml")).resolve())
    assert len(r.tasks) == count
    ep = EpisodeContext(r.tasks[0])
    assert r.agent(ep) is not None
    if integration:
        from types import SimpleNamespace

        closed = []
        monkeypatch.setattr(integration, "evaluate", lambda *args, **kwargs: dict(
            reward=1, success=True, as_meant=True, late_correction=False))
        monkeypatch.setattr(browsergym, "browser_state", lambda env, tools: tools)
        monkeypatch.setattr(browsergym.BrowserGymBackend, "close", closed.append)
        record = {"eval": {}, "meta": {}}
        env = SimpleNamespace(sim=SimpleNamespace(task=ep.task))
        assert r.scorers["result"](record, env, r.agent(ep))["success"]
        assert closed == ["tools"] and record["eval"]["reward"]["total"] == 1


def test_default_does_not_require_inference_dependencies(tmp_path, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "interaction_gym.agents.vllm_omni", None)
    monkeypatch.setitem(sys.modules, "websockets", None)
    assert main(["run", str(DEMOS / "alarm.yml"), "--out", str(tmp_path)]) == 0
    assert (tmp_path / "decisions.jsonl").exists()


def test_player_handles_reactive_and_model_rounds(tmp_path, monkeypatch):
    from interaction_gym.viewer import player

    monkeypatch.setattr(player, "_audio", lambda *a: {"kind": "none", "peaks": []})
    episode = {"meta": {"episode_id": "trial/s0", "duration_ms": 2000, "agent_rounds": [
        {"t": 100, "call": "catch", "args": {"hand": "right"}},
        {"t": 200, "kind": "look", "calls": ["toss"], "frame_t": 190, "ms": 20},
    ]}, "turns": []}
    view = player.episode_view(episode, tmp_path, tmp_path, None, "none", tmp_path)
    policy, model = view["rounds"]
    assert policy["calls"] == ["catch"] and policy["frames"] == []
    assert model["kind"] == "look" and model["calls"] == ["toss"] and model["frames"] == [190]
