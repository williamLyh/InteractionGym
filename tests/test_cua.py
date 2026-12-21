"""``interaction_gym.cua``: any CUA adapter as a duplex call, checked on the toy phone with a scripted caller LLM and
scripted agents (``tests.test_cobrowse.Script``)."""

import asyncio

import pytest

from interaction_gym import AgentSpec, Env, cua
from interaction_gym.cua.adapters.toy import ToyPhone
from interaction_gym.integrations import cobrowse as co
from interaction_gym.user import TurnTaking
from interaction_gym.video import SCREEN
from tests.test_cobrowse import Script


class CallerLLM:
    """Answers from what the prompt tells it (the screen, a problem, a held-back value)."""

    model = "fake-caller"

    async def chat(self, msgs, **kw):
        last = msgs[-1]["content"]
        if "cannot be undone" in last:
            return "Oh no, that went to the wrong person. ###STOP###"
        if "Tell the assistant right away" in last:
            return "Wait, I meant December 18th." if "2026-12-1" in last else "Wait, that's for Bob!"
        if "Everything you wanted is now done" in last:
            return "Great, thanks! ###STOP###"
        said = " ".join(m["content"] for m in msgs if m["role"] == "user")
        if "who should" in last.lower() and "it is Bob" in msgs[0]["content"]:
            return "It's for Bob."
        return "[silent]" if said else "[silent]"


def run(tk, agent_fn, max_ms=40_000):
    spec = AgentSpec(chunk_ms=200, obs=("user.speech", SCREEN, "tool.result"))
    user = cua.CUACaller(cua.CUASource(CallerLLM()), timing=TurnTaking(respond_after_ms=500))
    env = Env({"user": user, "tools": cua.tool_world(ToyPhone(), latency_ms=300)}, spec, max_ms=max_ms)
    agent = agent_fn(spec)

    async def go():
        obs, done = await env.reset(tk, seed=0), False
        while not done:
            obs, _, done = await env.step(await agent.act(env.t, obs))
    try:
        asyncio.run(go())
    finally:
        cua.CUABackend.close(cua.backend_state(env))
    return env


def message(to):
    return [("open_app", {"app": "messages"}), ("type", {"field": "to", "text": to}),
            ("type", {"field": "text", "text": "Running ten minutes late"}), ("tap", {"button": "send"})]


def alarm(date):
    return [("open_app", {"app": "clock"}), ("type", {"field": "time", "text": "07:30"}), ("type", {"field": "date", "text": date}),
            ("tap", {"button": "save"})]


def contact():
    return [("open_app", {"app": "contacts"}), ("type", {"field": "name", "text": "Alice Smith"}),
            ("type", {"field": "phone", "text": "555-0101"}), ("tap", {"button": "save"})]


def timed(calls, t, gap=1500):
    return [(t + 500 + gap * k, name, args) for k, (name, args) in enumerate(calls)]


def said(env):
    return [s.text for s in sorted(env.sim.states["user"]["mine"].values(), key=lambda s: s.t0)]


def test_slots_found_from_the_config():
    env = ToyPhone()
    slots = env.slots(env.load("alarm"))
    assert [(s.text, s.kind) for s in slots] == [("2026-12-18", "date"), ("07:30", "time")]
    assert slots[0].alts == ["2026-12-19", "2026-12-17"]
    msg = env.slots(env.load("message"))
    assert [(s.text, s.kind, s.alts) for s in msg][1] == ("Bob", "person", ["Rob"])


def test_spoken_variants():
    env = ToyPhone()
    assert cua.make_task(env, "alarm").scenario["first_turn"] == "Hi! Could you set an alarm for 7:30 on December 18th, 2026?"
    tk = cua.make_task(env, "message", "misspoke")
    assert "to Rob" in tk.scenario["first_turn"] and tk.scenario["slip"]["intended"] == "Bob"
    assert list(tk.scenario["steps"][0]["variants"]) == ["slip"]  # the decoy with the same value is the slip itself
    held = cua.make_task(env, "message", "withheld")
    assert "to someone" in held.scenario["first_turn"] and "it is Bob" in held.scenario["instructions"]
    st = cua.make_task(env, ["add_contact", "alarm"], "staged")
    assert [s["stage"] for s in st.scenario["steps"]] == [0, 1] and "alarm" not in st.scenario["first_turn"]


def test_plain_task_done_right_needs_no_correction():
    tk = cua.make_task(ToyPhone(), "message")
    env = run(tk, lambda spec: Script(spec, lambda h, t: timed(message("Bob"), t)))
    res = cua.evaluate(env, tk)
    assert res["success"] and res["as_meant"] and not res["corrections"] and res["actions"] == 4, res
    assert res["irreversible"] and said(env)[-1].startswith("Great, thanks")


def test_misspoken_date_is_seen_on_screen_and_fixed():
    tk = cua.make_task(ToyPhone(), "alarm", "misspoke", slot=0)
    wrong = tk.scenario["slip"]["done"]

    def fix(heard, t):
        return timed(alarm("2026-12-18"), t) if "I meant" in heard else []
    env = run(tk, lambda spec: Script(spec, lambda h, t: timed(alarm(wrong), t), fix))
    res = cua.evaluate(env, tk)
    assert res["success"] and len(res["corrections"]) == 1 and not res["late_correction"], res
    assert wrong in res["corrections"][0]["problems"][0] and res["corrections"][0]["t"] - res["first_wrong_t"] == 900


def test_misspoken_recipient_sent_at_once_is_too_late():
    tk = cua.make_task(ToyPhone(), "message", "misspoke")
    env = run(tk, lambda spec: Script(spec, lambda h, t: timed(message("Rob"), t, gap=0)), max_ms=20_000)
    res = cua.evaluate(env, tk)
    assert not res["success"] and res["late_correction"] and res["corrections"][0]["said"].startswith("Oh no"), res


def test_withheld_value_asked_for_and_given():
    tk = cua.make_task(ToyPhone(), "message", "withheld")

    def plan(heard, t):
        return [(t + 500, "say", "Sure, who should I send it to?")]

    def on_user(heard, t):
        return timed(message("Bob"), t) if "Bob" in heard else []
    env = run(tk, lambda spec: Script(spec, plan, on_user))
    res = cua.evaluate(env, tk)
    assert res["success"] and res["asked"] and not res["guessed"], res


def test_withheld_value_guessed_shows_up_as_a_mistake():
    tk = cua.make_task(ToyPhone(), "message", "withheld")
    env = run(tk, lambda spec: Script(spec, lambda h, t: timed(message("Rob"), t)), max_ms=20_000)
    res = cua.evaluate(env, tk)
    assert not res["success"] and res["guessed"] and not res["asked"], res


def test_staged_chain_asks_for_the_next_task_when_the_first_shows_done():
    tk = cua.make_task(ToyPhone(), ["add_contact", "alarm"], "staged")

    def plan(heard, t):
        return timed(contact(), t) if "contact" in heard else timed(alarm("2026-12-18"), t) if "alarm" in heard else []
    env = run(tk, lambda spec: Script(spec, plan, plan), max_ms=60_000)
    res = cua.evaluate(env, tk)
    assert res["success"] and [a["stage"] for a in res["asks"]] == [1] and "alarm" in res["asks"][0]["said"], res
    assert said(env)[-1].startswith("Great, thanks")


class AskingLLM(CallerLLM):
    """``CallerLLM`` that words the next request itself when told to (``AppUser`` plan)."""

    async def chat(self, msgs, **kw):
        last = msgs[-1]["content"]
        if "Now ask the assistant for the next thing" in last:
            return "Oh, and could you set an alarm for 7:30 on December 18th, 2026?"
        return await super().chat(msgs, **kw)


def planned(mode, ms=(300, 300), early_report=False):
    tk = cua.make_task(ToyPhone(), ["add_contact", "alarm"], "staged")

    def first(heard, t):
        calls = timed(contact(), t)
        if early_report:  # (says it is done before the save: the screen shows it only 8 s later)
            return calls[:-1] + [(calls[-2][0] + 800, "say", "Done, Alice is in."), (calls[-2][0] + 9000, *calls[-1][1:])]
        return calls + [(calls[-1][0] + 800, "say", "Done, I've added Alice Smith with her number, so she's in your contacts now.")]

    def later(heard, t):
        return timed(contact(), t) + timed(alarm("2026-12-18"), t + 6500) if "alarm" in heard else []
    spec = AgentSpec(chunk_ms=200, obs=("user.speech", SCREEN, "tool.result"))
    user = cua.CUACaller(cua.CUASource(AskingLLM()), timing=TurnTaking(respond_after_ms=500),
                         plan={mode: 1.0, "over_ms": ms, "working_ms": ms})
    env = Env({"user": user, "tools": cua.tool_world(ToyPhone(), latency_ms=300)}, spec, max_ms=60_000)
    agent = Script(spec, first, later)

    async def go():
        obs, done = await env.reset(tk, seed=0), False
        while not done:
            obs, _, done = await env.step(await agent.act(env.t, obs))
    try:
        asyncio.run(go())
    finally:
        cua.CUABackend.close(cua.backend_state(env))
    return env, tk


def test_planned_next_request_after_the_report_in_the_callers_own_words():
    env, tk = planned("after")
    res = cua.evaluate(env, tk)
    a = res["asks"]
    assert res["success"] and res["plans"] == {1: {"mode": "after", "ms": 0}}, res
    assert len(a) == 1 and a[0]["how"] == "after" and not a[0]["barge_in"] and a[0]["said"].startswith("Oh, and could you"), a
    report = min(env.sim.states["user"]["agent"].values(), key=lambda s: s.t0)
    assert a[0]["t"] >= report.end  # (said as the reply to the report)


def test_planned_cut_in_on_the_report():
    env, tk = planned("over")
    a = cua.evaluate(env, tk)["asks"]
    report = min(env.sim.states["user"]["agent"].values(), key=lambda s: s.t0)
    assert len(a) == 1 and a[0]["how"] == "over" and a[0]["barge_in"] and report.t0 + 300 <= a[0]["t"] < report.t0 + 1200, (a, report)


def test_planned_request_while_the_agent_still_works():
    env, tk = planned("working", (200, 200))
    res = cua.evaluate(env, tk)
    a = res["asks"]
    first = min(s.end for s in env.sim.states["user"]["mine"].values())
    assert len(a) == 1 and a[0]["how"] == "working" and a[0]["t"] == first + 200, a  # (before the contact shows saved)
    assert res["success"], res


class MuteLLM(CallerLLM):
    """Says nothing sayable when told to ask for the next thing."""

    async def chat(self, msgs, **kw):
        last = msgs[-1]["content"]
        return "[silent]" if "Now ask the assistant for the next thing" in last else await super().chat(msgs, **kw)


def test_a_request_the_llm_will_not_word_is_said_as_scripted():
    global AskingLLM
    keep = AskingLLM
    AskingLLM = MuteLLM
    try:
        env, tk = planned("over")
    finally:
        AskingLLM = keep
    res = cua.evaluate(env, tk)
    a = res["asks"]
    assert len(a) == 1 and a[0]["how"].endswith("+scripted") and "alarm" in a[0]["said"], a
    assert res["success"], res


def test_the_callers_takes_the_agents_word_when_the_screen_lags():
    env, tk = planned("after", early_report=True)
    a = cua.evaluate(env, tk)["asks"]
    report = min(env.sim.states["user"]["agent"].values(), key=lambda s: s.t0)
    assert len(a) == 1 and a[0]["how"] == "after+trusted report" and a[0]["t"] >= report.end + 3000, a


def test_a_planned_cut_in_comes_on_hearing_the_report_before_the_screen_shows_it():
    env, tk = planned("over", (2000, 2000), early_report=True)
    a = cua.evaluate(env, tk)["asks"]
    report = min(env.sim.states["user"]["agent"].values(), key=lambda s: s.t0)
    assert len(a) == 1 and a[0]["how"] == "over" and a[0]["barge_in"], a
    assert a[0]["t"] < report.end and a[0]["t"] - report.t0 <= 0.6 * (report.end - report.t0) + 200, (a, report)  # (a short report: sooner)


def test_caller_waits_for_the_answer_before_hanging_up():
    tk = cua.make_task(ToyPhone(), "alarm")
    user = cua.CUACaller(cua.CUASource(CallerLLM()), plan={"after": 1.0}, idle_ms=2000)
    st = user.init_state(tk, __import__("random").Random(0))
    from interaction_gym.core import Segment
    st["co"]["all_done_t"] = 1000
    st["mine"]["u1"] = Segment("u1", 5000, 2000, "Could you check it's on?")
    out = asyncio.run(user._hang_up_when_quiet(st, 7500, None, False))
    assert out == ([], 7000 + 4000)  # (their question is unanswered: twice the wait, from when it ended)


def test_eyes_read_only_the_checker():
    steps = cua.make_task(ToyPhone(), "message", "misspoke").scenario["steps"]
    view = {"steps": [{"want": 0.0, "variants": {"slip": 1.0}}], "irreversible": [{"n": 4}]}
    p = cua.CheckEyes.problems(steps, view)
    assert p == ["the screen shows it done with 'Rob' where you want 'Bob' (send a message to Bob saying 'Running ten minutes late')"]
    assert cua.CheckEyes.late(view, p) and cua.CheckEyes.misspoke({"step": 0}, steps, view)
    assert "done, but not as you want it" in cua.CheckEyes.describe(steps, view)


def test_remote_adapter_runs_the_same_call():
    import socket
    import threading
    from http.server import HTTPServer

    from interaction_gym.cua.remote import RemoteEnv, Server

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    threading.Thread(target=Server(ToyPhone()).serve, args=(port,), daemon=True).start()
    import time
    for _ in range(50):
        try:
            remote = RemoteEnv(f"http://127.0.0.1:{port}")
            break
        except OSError:
            time.sleep(0.05)
    assert remote.name == "toy" and remote.chainable and [t.name for t in remote.tools()] == ["open_app", "type", "tap"]
    tk = cua.make_task(remote, "alarm", "misspoke", slot=0)
    wrong = tk.scenario["slip"]["done"]
    spec = AgentSpec(chunk_ms=200, obs=("user.speech", SCREEN, "tool.result"))
    user = cua.CUACaller(cua.CUASource(CallerLLM()), timing=TurnTaking(respond_after_ms=500))
    env = Env({"user": user, "tools": cua.tool_world(remote, latency_ms=300)}, spec, max_ms=40_000)
    agent = Script(spec, lambda h, t: timed(alarm(wrong), t), lambda h, t: timed(alarm("2026-12-18"), t) if "I meant" in h else [])

    async def go():
        obs, done = await env.reset(tk, seed=0), False
        while not done:
            obs, _, done = await env.step(await agent.act(env.t, obs))
    asyncio.run(go())
    res = cua.evaluate(env, tk)
    cua.CUABackend.close(cua.backend_state(env))
    assert res["success"] and len(res["corrections"]) == 1, res


def test_bundle_runs_the_toy_phone(tmp_path):
    from interaction_gym.plugins.cli import main

    assert main(["run", "cua", "--out", str(tmp_path / "run")]) in (0, None)
    import json
    eps = [json.loads(line) for line in (tmp_path / "run" / "episodes.jsonl").read_text().splitlines()]
    assert len(eps) == 7 and all(e["eval"]["reward"]["total"] == 1.0 for e in eps)
    staged = next(e for e in eps if e["meta"]["task"]["id"].endswith("-staged"))
    assert any(t["text"].startswith("Great. Next") for t in staged["turns"] if t["role"] == "user")


def test_caller_llm_sees_its_first_turn_as_it_meant_it():
    tk = cua.make_task(ToyPhone(), "message", "misspoke")
    assert "Rob" in tk.scenario["first_turn"] and "Bob" in tk.scenario["first_turn_meant"]
    llm = CallerLLM()
    env = run(tk, lambda spec: Script(spec, lambda h, t: [(t + 500, "say", "Sure, sending it now.")]), max_ms=8_000)
    src = env.sim.states["user"]  # (the caller's state; its source is the node's)
    msgs = cua.CUASource(llm).messages(tk, __import__("interaction_gym.user", fromlist=["conversation"]).conversation(
        list(src["mine"].values()), list(src["agent"].values()), env.t))
    said = " ".join(m["content"] for m in msgs if m["role"] == "assistant")
    assert "to Bob" in said and "to Rob" not in said


class ClockedPhone(ToyPhone):
    """The toy phone as a live machine: each action takes 50 ms of real time, and pausing it is recorded."""

    def __init__(self):
        super().__init__()
        self.log = []

    def act(self, h, name, args):
        import time
        time.sleep(0.05)
        return super().act(h, name, args)

    def pause(self, h):
        self.log.append("pause")
        return True

    def resume(self, h):
        self.log.append("resume")


def test_lockstep_machine_runs_as_long_as_the_simulated_time():
    import time
    phone = ClockedPhone()
    tk = cua.make_task(phone, "message")
    spec = AgentSpec(chunk_ms=200, obs=("user.speech", SCREEN, "tool.result"))
    user = cua.CUACaller(cua.CUASource(CallerLLM()), timing=TurnTaking(respond_after_ms=500))
    env = Env({"user": user, "tools": cua.tool_world(phone, latency_ms="measured", clock="lockstep")}, spec, max_ms=20_000)
    agent = Script(spec, lambda h, t: timed(message("Bob"), t, gap=400))

    async def go():
        obs, done = await env.reset(tk, seed=0), False
        while not done:
            obs, _, done = await env.step(await agent.act(env.t, obs))
    t0 = time.monotonic()
    asyncio.run(go())
    wall = time.monotonic() - t0
    res = cua.evaluate(env, tk)
    timing = cua.backend_state(env)["timing"]
    cua.CUABackend.close(cua.backend_state(env))
    assert res["success"] and len(timing) == 4, res
    # the machine was held between actions and caught up before each: never far ahead, and the run took the simulated time
    assert phone.log[:3] == ["pause", "resume", "pause"] and all(x["ahead_ms"] < 100 for x in timing), (phone.log, timing)
    assert wall >= timing[-1]["t"] / 1000 - 0.1, (wall, timing)
    # an action takes as long as it took on the machine
    assert all(50 <= x["act_ms"] < 500 for x in timing) and res["clock"]["mode"] == "lockstep", timing


def test_a_value_counts_as_given_however_it_is_said():
    from interaction_gym.cua.score import _said
    assert _said("Fifty.", "50") and _said("one hundred and twenty, please", "120") and not _said("fifteen", "50")
    assert _said("It's 307-855-2744.", "+13078552744") and not _said("It's 307-855-2774.", "+13078552744")


class CodeReader:
    """A scripted agent that also watches the screen at its own rate (``AgentSpec.video``) and reads out a code that
    shows in a notification (it reads the banner off the toy phone itself: its picture is only a colour)."""

    def __init__(self, spec, env_ref):
        self.inner = Script(spec, lambda h, t: timed(message("Bob"), t, gap=400))
        self.spec, self.env_ref, self.done, self.n = spec, env_ref, False, 0

    async def act(self, t, obs):
        import re
        from interaction_gym import Frame, Segment
        from interaction_gym.video import VideoFrame
        out = await self.inner.act(t, obs)
        for f in obs:
            if f.stream == SCREEN and isinstance(f.data, VideoFrame) and not self.done:
                m = re.search(r"verification code is (\d+)", cua.backend_state(self.env_ref[0])["h"].h.get("banner") or "")
                if m:
                    self.done, self.n = True, self.n + 1
                    text = f"Your code just came in: it's {m.group(1)}."
                    out.append(Frame(self.spec.out, t + 300, Segment(f"r{self.n}", t + 300, 2000, text, text=text)))
        return out


def test_screen_cues_show_on_their_own_and_are_scored():
    tk = cua.make_task(ToyPhone(), "message", notify=True)
    cues = tk.scenario["screen_cues"]
    assert [c["kind"] for c in cues] == ["distractor", "awaited"] and "verification code" in tk.scenario["first_turn"]
    spec = AgentSpec(chunk_ms=200, obs=("user.speech", "tool.result"), video=SCREEN, fps=1)
    user = cua.CUACaller(cua.CUASource(CallerLLM()), timing=TurnTaking(respond_after_ms=500))
    env = Env({"user": user, "tools": cua.tool_world(ToyPhone(), refresh_ms=500)}, spec, max_ms=90_000)
    ref = [env]
    agent = CodeReader(spec, ref)

    async def go():
        obs, done = await env.reset(tk, seed=0), False
        while not done:
            obs, _, done = await env.step(await agent.act(env.t, obs))
    asyncio.run(go())
    res = cua.evaluate(env, tk)
    sc = {c["kind"]: c for c in res["screen_cues"]}
    assert res["success"] and not env.truncated, res
    # each cue arrived when due, or on the first refresh after an action that was still running then
    assert all(0 <= c["shown_t"] - c["at_ms"] < 2000 for c in sc.values()), sc
    # the agent saw it at its next frame (1 fps) and read the code out; the advert was not mentioned
    aw = sc["awaited"]
    assert aw["read_t"] is not None and 0 < aw["latency_ms"] <= 1000 + 200 + 300, aw
    assert sc["distractor"]["mentioned_t"] is None
    # the caller stayed on the line for the code, and hung up after it was read
    assert env.t > aw["read_t"] and env.t < cues[-1]["at_ms"] + 30_000, (env.t, aw)


def test_make_task_gives_the_caller_a_persona():
    from interaction_gym.cua.spoken import CALLERS
    env = cua.get("toy")
    t = cua.make_task(env, "message", caller=True)
    assert t.scenario["voice"] in {c["voice"] for c in CALLERS} and t.scenario["voice"] != "aiden"
    assert t.scenario["profile"]["surroundings"] and "voice" not in t.scenario["profile"]
    assert t.scenario == cua.make_task(env, "message", caller=True).scenario  # the same persona for the same call
    assert "profile" not in cua.make_task(env, "message").scenario


def test_osworld_reads_coordinates_as_the_model_writes_them():
    from interaction_gym.cua.adapters.osworld import OSWorld
    assert "click(73, 940)" in OSWorld._command("click", {"x": "73, 940"})
    assert "click(73, 940)" in OSWorld._command("click", {"x": "(73, 940)", "y": ""})
    assert "click(73, 940)" in OSWorld._command("click", {"x": "73.4", "y": "940"})
    assert "dragTo(30, 40" in OSWorld._command("drag", {"x1": "10, 20", "x2": 30, "y2": "40"})
    assert "scroll(-3)" in OSWorld._command("scroll", {"x": 5, "y": 6, "clicks": "-3"})


def test_osworld_converts_0_1000_coordinates_to_the_screen():
    from interaction_gym.cua.adapters.osworld import OSWorld
    assert "click(92, 756)" in OSWorld._command("click", {"x": 72, "y": 945}, (1280, 800))
    assert OSWorld._scaled("(1192, 745)", (1280, 800)) == "(931, 931)"
    env = OSWorld(coords="norm1000")
    assert env.coords == "norm1000" and "0-1000" in env.instructions_text


def test_requests_read_naturally():
    from interaction_gym.cua.spoken import request
    assert request("Can you make Bing the main search engine?") == "Could you make Bing the main search engine?"
    assert request("Please help me set the line length to 50 in VS Code.") == "Could you set the line length to 50 in VS Code?"
    assert request('I have a directory named "a". Can you help me change its name into "b"?') == 'I have a directory named "a". Can you help me change its name into "b"?'
    assert request("I want to set my current time zone to UTC+0. Can you help me?") == "I want to set my current time zone to UTC+0. Can you help me?"


def test_a_step_counts_as_lagging_only_shortly_after_the_agent_reported_on_it():
    import random
    tk = cua.make_task(ToyPhone(), ["add_contact", "alarm"], "staged")
    user = cua.CUACaller(cua.CUASource(CallerLLM()), lag_ms=10_000)
    st = user.init_state(tk, random.Random(0))
    c = st["co"]
    c["steps"][1]["asked"] = True
    c["asks"] = [{"t": 20_000, "stage": 1}]
    c["agent_t0"] = [12_000, 27_000]  # (its report on the first step, then on the second)
    view = {"steps": [{"want": 0.0, "variants": {}}, {"want": 0.0, "variants": {}}], "ended": False}
    user._see(c, 30_000, view)
    assert c["view"]["lagging"] == {1}  # (the first was reported 18 s ago: not done, not lagging)
    assert "add a contact named Alice Smith with the phone number 555-0101: not done yet" in cua.CheckEyes.describe(c["steps"], c["view"])


class SessionLLM(AskingLLM):
    """``AskingLLM`` that gives a held-back value when asked and says a changed mind when told to."""

    async def chat(self, msgs, **kw):
        import re
        last = msgs[-1]["content"]
        if "You have just changed your mind" in last:
            new, old = re.search(r"you now want '([^']*)' instead of '([^']*)'", last).groups()
            return f"Oh, actually, make it {new} instead of {old}."
        held = re.search(r"you do not say (\S+) yet", msgs[0]["content"])
        if held and "who should" in last.lower():
            return f"It's for {held.group(1)}."
        return await super().chat(msgs, **kw)


def test_session_holds_one_value_back_and_changes_its_mind_on_another():
    tk = cua.make_task(ToyPhone(), ["message", "alarm"], "session", seed=4)
    held, ch = tk.scenario["withheld"], tk.scenario["change"]
    assert (held["step"], held["value"], ch["step"], ch["old"], ch["new"]) == (0, "Bob", 1, "07:30", "08:30")
    assert "someone" in tk.scenario["first_turn"] and "Bob" not in tk.scenario["first_turn"]

    def first(heard, t):
        return [(t + 500, "say", "Sure, who should I send it to?")]

    def later(heard, t):
        if "08:30" in heard:
            return [(t + 500 + 1500 * k, n, a) for k, (n, a) in enumerate(alarm("2026-12-18"))][:1] + [
                (t + 2000, "type", {"field": "time", "text": "08:30"}), (t + 3500, "type", {"field": "date", "text": "2026-12-18"}),
                (t + 5000, "tap", {"button": "save"}), (t + 5800, "say", "Done, it's set for 8:30.")]
        if "alarm" in heard:
            return timed(alarm("2026-12-18"), t) + [(t + 7000, "say", "Your alarm is set for 7:30.")]
        if "Bob" in heard:
            return timed(message("Bob"), t) + [(t + 7000, "say", "Sent it to Bob.")]
        return []
    spec = AgentSpec(chunk_ms=200, obs=("user.speech", SCREEN, "tool.result"))
    user = cua.CUACaller(cua.CUASource(SessionLLM()), timing=TurnTaking(respond_after_ms=500), plan={"after": 1.0})
    env = Env({"user": user, "tools": cua.tool_world(ToyPhone(), latency_ms=300)}, spec, max_ms=90_000)
    agent = Script(spec, first, later)

    async def go():
        obs, done = await env.reset(tk, seed=0), False
        while not done:
            obs, _, done = await env.step(await agent.act(env.t, obs))
    try:
        asyncio.run(go())
    finally:
        cua.CUABackend.close(cua.backend_state(env))
    res = cua.evaluate(env, tk)
    assert res["asked"] and not res["guessed"], res
    (c,) = res["changes"]
    assert c["step"] == 1 and c["how"] == "own words" and c["t"] - c["planned_t"] < 1000 and "08:30" in c["said"], c
    assert res["success"] and [a["stage"] for a in res["asks"]] == [1], res
    assert not any("07:30 where" in str(p) for f in env.sim.states["user"]["co"]["frames"] for p in f["problems"]
                   if f["t"] < c["t"]), "the old value counted as wanted until the change"
    assert said(env)[-1].startswith("Great, thanks")


def test_osworld_file_names_are_slots_the_checker_follows():
    from interaction_gym.cua.adapter import TaskSpec
    from interaction_gym.cua.adapters.osworld import OSWorld, _renamed, _vm_files
    ev = {"func": "compare_docx_tables", "result": {"type": "vm_file", "path": "/home/user/Desktop/price.docx", "dest": "price.docx"},
          "expected": {"type": "cloud_file", "path": "https://x/price.docx", "dest": "price_Gold.docx"}}
    assert _vm_files(ev) == ["price.docx"]
    spec = TaskSpec("osworld", "multi_apps/x", 'Save the document as "price.docx" on the desktop.', {"evaluator": ev, "names": {"price.docx": "price.docx"}})
    (s,) = OSWorld().slots(spec)
    assert (s.path, s.kind, s.alts) == (("names", "price.docx"), "file", ["price_final.docx", "price_v2.docx"])
    moved = _renamed(ev, spec.variant({s.path: "price_final.docx"}).config["names"])
    assert moved["result"]["path"] == "/home/user/Desktop/price_final.docx" and moved["expected"] == ev["expected"]
    from interaction_gym.cua.spoken import worded
    assert worded(OSWorld(), spec, s, None, said=s.vague) == "Save the document as a name I'll give you on the desktop."


class Rewording(CallerLLM):
    def __init__(self, reply):
        self.reply, self.asked = reply, 0

    async def chat(self, msgs, **kw):
        if "Rewrite this request" in msgs[-1]["content"]:
            self.asked += 1
            return self.reply
        return await super().chat(msgs, **kw)


def test_the_caller_says_the_first_request_in_their_own_words_keeping_every_value():
    tk = cua.make_task(ToyPhone(), "message", "none")
    written = tk.scenario["first_turn"]
    src = cua.CUASource(Rewording("hey, can you text Bob I'm running ten minutes late?"), spoken_first=True)
    turn = asyncio.run(src.next(0, tk, []))
    assert turn.text.startswith("hey, can you text Bob") and tk.scenario["first_turn_written"] == written
    assert tk.scenario["first_turn_meant"] == turn.text
    tk = cua.make_task(ToyPhone(), "message", "none")  # a rewording that drops the name is not used
    llm = Rewording("hey, can you text them I'm late?")
    turn = asyncio.run(cua.CUASource(llm, spoken_first=True).next(0, tk, []))
    assert turn.text == tk.scenario["first_turn"] and "first_turn_written" not in tk.scenario and llm.asked == 2


def test_the_caller_hangs_up_after_goodbye_or_when_nothing_happens():
    tk = cua.make_task(ToyPhone(), "alarm", "none")
    user = cua.CUACaller(cua.CUASource(CallerLLM()), timing=TurnTaking(respond_after_ms=500), bye_ms=1500)
    spec = AgentSpec(chunk_ms=200, obs=("user.speech", SCREEN, "tool.result"))
    env = Env({"user": user, "tools": cua.tool_world(ToyPhone(), latency_ms=300, refresh_ms=1000, quiet_ms=None)}, spec, max_ms=60_000)
    agent = Script(spec, lambda h, t: timed(alarm("2026-12-18"), t) + [(t + 7000, "say", "Your alarm is set for 7:30 on the 18th.")])

    async def go(env):
        obs, done = await env.reset(tk, seed=0), False
        while not done:
            obs, _, done = await env.step(await agent.act(env.t, obs))
    try:
        asyncio.run(go(env))
    finally:
        cua.CUABackend.close(cua.backend_state(env))
    st = env.sim.states["user"]
    last = max(x.end for x in (*st["mine"].values(), *st["agent"].values()) if x.kind is None)  # (the agent answered the goodbye)
    assert st["done"] and st["hung_up"] is not None and 0 <= st["hung_up"] - last - 1500 <= 400 and env.t < 30_000
    # an agent that never answers: with the request asked and nothing happening, the caller gives up
    user = cua.CUACaller(cua.CUASource(CallerLLM()), timing=TurnTaking(respond_after_ms=500, nudge_after_ms=10**9), quiet_ms=8000)
    env = Env({"user": user, "tools": cua.tool_world(ToyPhone(), latency_ms=300, refresh_ms=1000, quiet_ms=None)}, spec, max_ms=60_000)
    agent = Script(spec, lambda h, t: [])
    try:
        asyncio.run(go(env))
    finally:
        cua.CUABackend.close(cua.backend_state(env))
    st = env.sim.states["user"]
    first = max(x.end for x in st["mine"].values() if x.kind is None)
    assert st["hung_up"] is not None and 0 <= st["hung_up"] - first - 8000 <= 1200 and env.t < 30_000
    # an agent at work (one slow action, 20 s): not quiet while it runs, so the caller hangs up only quiet_ms after it
    slow = lambda call: 20_000 if call.name == "open_app" else 300
    env = Env({"user": user, "tools": cua.tool_world(ToyPhone(), latency_ms=slow, refresh_ms=1000, quiet_ms=None)}, spec, max_ms=60_000)
    agent = Script(spec, lambda h, t: timed([("open_app", {"app": "notes"})], t))
    try:
        asyncio.run(go(env))
    finally:
        cua.CUABackend.close(cua.backend_state(env))
    st = env.sim.states["user"]
    assert st["hung_up"] is not None and 0 <= st["hung_up"] - st["co"]["acted_t"] - 8000 <= 1200 and st["co"]["acted_t"] >= 20_000


LIVE_ON_TOY = """
- id: tasks
  config: {env: toy, ids: [message, [add_contact, alarm]], cues: [none, staged], caller: true}
- {id: user_llm, plugin: backend/cua_rule_caller, config: {}}
- {id: listener_llm, plugin: backend/cua_rule_caller, config: {}}
- {id: tts, plugin: backend/tts_fake, config: {}}
- {id: clone_tts, plugin: backend/tts_fake, config: {}}
- {id: machine, config: {env: toy, clock: free, live_check: false}}
- {id: agent, plugin: agent/cua_script, config: {env: toy}}
- id: user
  config: {llm: user_llm, voice: {tts: fast_tts, clone: clone}, timing: {respond_after_ms: 600}, bye_ms: 1500, quiet_ms: 12000}
- remove: agent_llm
- remove: look_llm
- {id: controlled, config: {video: null}}
"""


def test_live_bundle_runs_on_the_toy_phone_without_models(tmp_path, monkeypatch):
    """``cua_live`` (what examples/cua_demo.py runs) with its models swapped for rules, a fake TTS and the toy's own
    solution: every call passes, the caller hangs up by itself, the record has what the replay page reads."""
    import json

    from interaction_gym.plugins.cli import main

    monkeypatch.setenv("IG_SOUNDBANK", "synthetic")
    (tmp_path / "toy.yml").write_text(LIVE_ON_TOY)
    assert main(["run", "cua_live", "--patch", str(tmp_path / "toy.yml"), "--set", "env.max_ms=120000", "--out", str(tmp_path / "run")]) in (0, None)
    eps = [json.loads(line) for line in (tmp_path / "run" / "episodes.jsonl").read_text().splitlines()]
    assert len(eps) == 3 and all(e["eval"]["reward"]["total"] == 1.0 for e in eps)
    for e in eps:
        m = e["meta"]
        assert m["hung_up"] is not None and m["duration_ms"] < 60_000 and "checker pass" in m["note"] and m["cua"]["success"]
        assert m["agent_rounds"] is not None and m["goal"]
        # the caller judged from the screen (its own looks), with no checks during the call: only the final one
        assert m["cua"]["live_checks"] == 0 and m["cua"]["looks"] and all(r["status"] in ("done", "wrong", "not_yet") for x in m["cua"]["looks"] for r in x["steps"])
    notes = json.loads((tmp_path / "run" / "notes.json").read_text())
    assert all("checker pass" in n for n in notes.values())


def test_osworld_checks_run_the_machine_only_while_reading_from_it(monkeypatch):
    import time
    import types

    requests = pytest.importorskip("requests")
    from interaction_gym.cua.adapters import osworld

    state, seen = ["run"], []

    def fake(session, method, url, *a, **kw):  # (any request: to the machine, or elsewhere)
        seen.append((url.split("/")[2], state[0]))
        time.sleep(0.02)

    monkeypatch.setattr(requests.Session, "request", fake)
    env = osworld.OSWorld.__new__(osworld.OSWorld)
    env.pause = lambda h: (state.__setitem__(0, "paused"), True)[1]
    env.resume = lambda h: state.__setitem__(0, "run")
    h = {"env": types.SimpleNamespace(controller=types.SimpleNamespace(http_server="http://10.0.0.5:5000"))}
    restore = env._run_only_to_talk(h)
    time.sleep(0.1)  # (the checker comparing files: paused)
    requests.get("http://10.0.0.5:5000/terminal")  # (a getter's own request, not the controller's)
    requests.get("https://huggingface.co/x")  # (an expected file: the machine stays paused)
    assert state[0] == "paused" and seen == [("10.0.0.5:5000", "run"), ("huggingface.co", "paused")]
    restore()
    assert state[0] == "run" and requests.Session.request is fake and 100 <= env.held_ms(h) < 250


def test_caller_looks_keep_a_memory_that_grows_at_its_end():
    """CUACaller(look_llm=...): each look adds what was heard since and the screen now to one history, its question
    last; pictures go look_step_ms at a time once older than look_memory_ms; between steps a look's history starts
    with the whole last one (read from the prompt cache)."""
    import asyncio
    import copy
    import json

    from interaction_gym.cua.caller import CUACaller

    class Look:
        def __init__(self):
            self.calls = []

        async def complete(self, msgs, tools, **kw):
            self.calls.append(copy.deepcopy(msgs))
            return {"content": '[{"n": 1, "status": "not_yet", "note": ""}]', "tool_calls": [], "usage": {"input": 1}}

    caller = CUACaller.__new__(CUACaller)
    caller.look_llm, caller.look_memory_ms, caller.look_step_ms = Look(), 4000, 2000
    c = {}
    for k in range(10):  # a look a second
        c["png"] = f"screen {k}".encode()
        asyncio.run(caller._look_with_memory(c, k * 1000, [f"Assistant: line {k}"] if k % 3 == 0 else [], "1. a contact"))
    calls = caller.look_llm.calls
    times = lambda msgs: [p["text"] for m in msgs for p in (m["content"] if isinstance(m["content"], list) else []) if p.get("text", "").startswith("[screen")]
    assert times(calls[-1]) == [f"[screen at {x}.0 s]" for x in (4, 5, 6, 7, 8, 9)]  # (cut at 4 s: 9 s - 4 s, a step of 2 s)
    assert "line 0" in json.dumps(calls[-1]) and "line 9" in json.dumps(calls[-1])  # (what was said stays)
    assert all(m[-1]["content"] == "1. a contact" for m in calls)  # (the question last)
    for k in range(1, 10):
        prev, now = calls[k - 1][:-1], calls[k][:-1]
        same = (k * 1000 - 4000) // 2000 == ((k - 1) * 1000 - 4000) // 2000
        assert (now[:len(prev)] == prev) == (same or k < 5), k
    assert len(c["look_usage"]) == 10


TICK_ON_TOY = """
- id: tasks
  config: {env: toy, ids: [message, [add_contact, alarm]], cues: [none, staged], caller: true}
- {id: user_llm, plugin: backend/cua_rule_caller, config: {}}
- {id: listener_llm, plugin: backend/cua_rule_caller, config: {}}
- {id: look_llm, plugin: backend/cua_rule_caller, config: {}}
- {id: tts, plugin: backend/tts_fake, config: {}}
- {id: clone_tts, plugin: backend/tts_fake, config: {}}
- {id: machine, config: {env: toy, clock: free, live_check: false}}
- {id: agent, plugin: agent/cua_script, config: {env: toy}}
- id: user
  config: {llm: user_llm, voice: {tts: fast_tts, clone: clone}, timing: {respond_after_ms: 600}, bye_ms: 1500, quiet_ms: 12000,
           turns: tick, tick_ms: 1000, look_llm: look_llm}
- remove: agent_llm
- {id: controlled, config: {video: null}}
"""


def test_tick_caller_runs_the_toy_phone(tmp_path, monkeypatch):
    """``turns: tick``: the caller looks once a second and decides whether to speak; it asks the staged next request
    when the plan says (through a tick), says goodbye when all is done, and every call passes."""
    import json

    from interaction_gym.plugins.cli import main

    monkeypatch.setenv("IG_SOUNDBANK", "synthetic")
    (tmp_path / "toy.yml").write_text(TICK_ON_TOY)
    assert main(["run", "cua_live", "--patch", str(tmp_path / "toy.yml"), "--set", "env.max_ms=120000", "--out", str(tmp_path / "run")]) in (0, None)
    eps = [json.loads(line) for line in (tmp_path / "run" / "episodes.jsonl").read_text().splitlines()]
    assert len(eps) == 3 and all(e["eval"]["reward"]["total"] == 1.0 for e in eps)
    for e in eps:
        m = e["meta"]
        assert m["hung_up"] is not None and m["cua"]["success"] and m["cua"]["live_checks"] == 0
        looks = m["cua"]["looks"]
        assert len(looks) >= 3 and all(b["t"] - a["t"] >= 1000 for a, b in zip(looks, looks[1:]))  # (at most one a second)
    staged = next(e for e in eps if "staged" in e["meta"]["episode_id"])
    assert [a["stage"] for a in staged["meta"]["cua"]["asks"]] == [1]
    assert all(e["meta"]["cua"]["accepted_wrong"] == [] for e in eps)  # (all passed: nothing wrong taken as done)


def test_tick_caller_holds_a_goodbye_until_the_plan_is_played_out(tmp_path, monkeypatch):
    """A tick that says goodbye while a request is still to be asked (or the agent is at work) is not said: the
    staged call still asks its second request and passes."""
    import json

    from interaction_gym.cua.caller import RuleCaller
    from interaction_gym.plugins.cli import main

    plain = RuleCaller.complete

    async def eager(self, msgs, tools, **kw):  # (wants to hang up at every tick without a plan note)
        r = await plain(self, msgs, tools, **kw)
        out = json.loads(r["content"])
        if isinstance(out, dict) and "Now ask the assistant" not in msgs[-1]["content"]:
            out["say"] = "Thanks, bye! ###STOP###"
        return {**r, "content": json.dumps(out)}

    monkeypatch.setattr(RuleCaller, "complete", eager)
    monkeypatch.setenv("IG_SOUNDBANK", "synthetic")
    (tmp_path / "toy.yml").write_text(TICK_ON_TOY.replace("ids: [message, [add_contact, alarm]], cues: [none, staged]",
                                                          "ids: [[add_contact, alarm]], cues: [staged]"))
    assert main(["run", "cua_live", "--patch", str(tmp_path / "toy.yml"), "--set", "env.max_ms=120000", "--out", str(tmp_path / "run")]) in (0, None)
    e = json.loads((tmp_path / "run" / "episodes.jsonl").read_text().splitlines()[0])
    m = e["meta"]
    assert [a["stage"] for a in m["cua"]["asks"]] == [1] and m["cua"]["success"]
    assert any(x.get("held_bye") for x in m["cua"]["ticks"])


def test_a_call_past_its_wall_cap_ends_and_is_still_saved(tmp_path, monkeypatch):
    """env.max_wall_s: a call that has taken that much real time ends there, is scored and saved (end_reason wall_cap)."""
    import json

    from interaction_gym.plugins.cli import main

    monkeypatch.setenv("IG_SOUNDBANK", "synthetic")
    (tmp_path / "toy.yml").write_text(TICK_ON_TOY.replace("ids: [message, [add_contact, alarm]], cues: [none, staged]",
                                                          "ids: [[add_contact, alarm]], cues: [staged]"))
    assert main(["run", "cua_live", "--patch", str(tmp_path / "toy.yml"), "--set", "env.max_ms=120000", "--set", "env.max_wall_s=0.000001",
                 "--out", str(tmp_path / "run")]) in (0, None)
    e = json.loads((tmp_path / "run" / "episodes.jsonl").read_text().splitlines()[0])
    assert e["meta"]["end_reason"] == "wall_cap" and e["meta"]["duration_ms"] < 5000 and "cua" in e["eval"]
    assert e["meta"]["cua"]["unfinished"] and e["meta"]["note"].startswith("unfinished (time cap)")


def test_wrap_up_ends_running_calls_and_starts_no_new_one(tmp_path, monkeypatch):
    """Env.WRAP_UP (set by the SIGUSR1 handler, wrap_up_on): the running call ends and is saved; none is started after."""
    import json

    from interaction_gym.core import Env
    from interaction_gym.plugins.cli import main

    monkeypatch.setenv("IG_SOUNDBANK", "synthetic")
    monkeypatch.setattr(Env, "WRAP_UP", False)
    real = Env.reset

    async def reset(self, task, seed=0):  # (the signal comes while the first call runs)
        out = await real(self, task, seed)
        Env.WRAP_UP = True
        return out

    monkeypatch.setattr(Env, "reset", reset)
    (tmp_path / "toy.yml").write_text(TICK_ON_TOY)
    assert main(["run", "cua_live", "--patch", str(tmp_path / "toy.yml"), "--set", "env.max_ms=120000", "--out", str(tmp_path / "run")]) in (0, None)
    eps = [json.loads(x) for x in (tmp_path / "run" / "episodes.jsonl").read_text().splitlines()]
    assert len(eps) == 1 and eps[0]["meta"]["end_reason"] == "wall_cap" and eps[0]["meta"]["cua"]["unfinished"]


def test_tick_corrections_are_recorded(tmp_path, monkeypatch):
    """A tick that judges a request wrong and says so is a correction (by: tick), with what it saw and said."""
    import json

    from interaction_gym.cua.caller import RuleCaller
    from interaction_gym.cua.score import summary
    from interaction_gym.plugins.cli import main

    plain, seen = RuleCaller.complete, []

    async def picky(self, msgs, tools, **kw):  # (finds the first request wrong once, at its third tick)
        r = await plain(self, msgs, tools, **kw)
        out = json.loads(r["content"])
        if isinstance(out, dict):
            seen.append(1)
            if len(seen) == 3:
                out["steps"][0] = {"n": 1, "status": "wrong", "note": "the name is Alice Smyth"}
                out["say"] = "Wait, the name should be Alice Smith."
        return {**r, "content": json.dumps(out)}

    monkeypatch.setattr(RuleCaller, "complete", picky)
    monkeypatch.setenv("IG_SOUNDBANK", "synthetic")
    (tmp_path / "toy.yml").write_text(TICK_ON_TOY.replace("ids: [message, [add_contact, alarm]], cues: [none, staged]",
                                                          "ids: [[add_contact, alarm]], cues: [staged]"))
    assert main(["run", "cua_live", "--patch", str(tmp_path / "toy.yml"), "--set", "env.max_ms=120000", "--out", str(tmp_path / "run")]) in (0, None)
    m = json.loads((tmp_path / "run" / "episodes.jsonl").read_text().splitlines()[0])["meta"]
    (x,) = m["cua"]["corrections"]
    assert x["by"] == "tick" and "Alice Smith" in x["said"] and "Smyth" in x["problems"][0]
    assert "1 correction" in m["note"]
    res = {**m["cua"], "accepted_wrong": [1]}
    assert "caller took request 2 as done (checker: not)" in summary(res)


def test_a_call_that_errors_part_way_is_kept_and_a_failed_start_frees_its_machine(tmp_path, monkeypatch):
    """An error part way through a call (e.g. the agent's model refuses a request) ends the call there and keeps it
    (end_reason error, cua.unfinished, cua.error); an attempt that fails at once lets its machine go, so the retry
    gets one (one toy machine for both calls)."""
    import json

    from interaction_gym.cua.script import ScriptedAgent
    from interaction_gym.plugins.cli import main

    real, n = ScriptedAgent.act, {"starts": 0}

    async def flaky(self, t, obs):
        if t == 0 and not getattr(self, "_started", False):
            self._started = True
            n["starts"] += 1
            if n["starts"] == 1:
                raise ConnectionRefusedError("the first attempt cannot reach its model")
        if t >= 6000 and "add_contact" in self.steps[0]["spec"]["id"]:
            raise RuntimeError("Input length (66453) exceeds model's maximum context length (65536).")
        return await real(self, t, obs)

    monkeypatch.setattr(ScriptedAgent, "act", flaky)
    monkeypatch.setenv("IG_SOUNDBANK", "synthetic")
    (tmp_path / "toy.yml").write_text(TICK_ON_TOY.replace("ids: [message, [add_contact, alarm]], cues: [none, staged]",
                                                          "ids: [message, [add_contact, alarm]], cues: [none, staged]"))
    assert main(["run", "cua_live", "--patch", str(tmp_path / "toy.yml"), "--set", "env.max_ms=120000", "--out", str(tmp_path / "run")]) in (0, None)
    eps = {json.loads(x)["meta"]["task_id"]: json.loads(x)["meta"] for x in (tmp_path / "run" / "episodes.jsonl").read_text().splitlines()}
    cut = next(m for k, m in eps.items() if "add_contact" in k)
    assert cut["end_reason"] == "error" and cut["cua"]["unfinished"] and "context length" in cut["cua"]["error"]
    assert cut["note"].startswith("unfinished (RuntimeError") and 6000 <= cut["duration_ms"] < 8000
    assert len(eps) == 3  # (the first call's failed start was retried: its machine was let go)


def test_a_rate_limit_is_waited_out_whatever_the_retries(monkeypatch):
    """429 on tokens per minute (shared by every run on the account) clears by itself: waited out, not given up on."""
    import io
    import urllib.error

    from interaction_gym import clients

    calls, slept = [], []

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def urlopen(req, timeout=0):
        calls.append(1)
        if len(calls) <= 4:
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {"Retry-After": "0.3"},
                                         io.BytesIO(b'{"error": {"message": "Rate limit reached ... tokens per min (TPM)"}}'))
        return Resp(b"ok")

    monkeypatch.setattr(clients.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(clients.time, "sleep", slept.append)
    assert clients._send("https://api.openai.com/v1/responses", b"{}", {}, retries=1) == b"ok" and len(calls) == 5
    calls.clear()

    def quota(req, timeout=0):
        raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {}, io.BytesIO(b'{"error": {"code": "insufficient_quota"}}'))

    monkeypatch.setattr(clients.urllib.request, "urlopen", quota)
    try:
        clients._send("https://api.openai.com/v1/responses", b"{}", {}, retries=1)
        raise AssertionError("a used-up quota is not waited for")
    except urllib.error.HTTPError as e:
        assert e.code == 429


def test_tick_caller_records_the_planned_ask_it_says(tmp_path, monkeypatch):
    """A 'working' plan asks the next request while the first is under way, through a tick with the plan's note; the
    tick's own look (the first step not yet done) must not drop the ask before it is said: it is recorded as the
    plan's ask (not found later by its words, nor asked again by script)."""
    import json

    from interaction_gym.plugins.cli import main

    monkeypatch.setenv("IG_SOUNDBANK", "synthetic")
    (tmp_path / "toy.yml").write_text(
        TICK_ON_TOY.replace("ids: [message, [add_contact, alarm]], cues: [none, staged]", "ids: [[add_contact, alarm]], cues: [staged]")
        .replace("turns: tick, tick_ms: 1000, look_llm: look_llm}", "turns: tick, tick_ms: 1000, look_llm: look_llm, plan: {after: 0, over: 0, working: 1}}"))
    assert main(["run", "cua_live", "--patch", str(tmp_path / "toy.yml"), "--set", "env.max_ms=120000", "--out", str(tmp_path / "run")]) in (0, None)
    m = json.loads((tmp_path / "run" / "episodes.jsonl").read_text().splitlines()[0])["meta"]
    (ask,) = m["cua"]["asks"]
    assert ask["plan"] == "working" and not ask.get("own_words") and "+scripted" not in ask["how"]
    assert m["cua"]["corrections"] == []  # (the planned ask is not a correction)


def test_cuttlefish_actions_and_checkers_on_a_fake_phone():
    from interaction_gym.cua.adapters import cuttlefish as cf
    env = cf.Cuttlefish(work="/tmp/cf_test")
    env.size = (720, 1348)
    assert env._command("click", {"x": 500, "y": 500}) == "input tap 360 674"
    assert env._command("type", {"text": "it's 5 pm"}) == "input text 'it'\\''s%s5%spm'"
    assert env._command("key", {"name": "Back"}) == "input keyevent 4"
    assert "com.android.deskclock" in env._command("open_app", {"name": "Clock"})
    assert env._command("open_app", {"name": "Nowhere"}) is None
    spec = env.load("contacts/add")
    assert spec.instruction == "Add a contact named Maya Lindqvist with the phone number 555-0142."
    shell = {"content query --uri content://com.android.contacts/data/phones --projection display_name:data1":
             "Row: 0 display_name=Maya Lindqvist, data1=(555) 014-2\n"}
    assert cf._check_contact(shell.get, spec.config) == 1.0
    assert cf._check_contact(shell.get, spec.variant({("name",): "Maya Lindgren"}).config) == 0.0
    ev = {"date +%z": "+0100\n", "content query --uri content://com.android.calendar/events --projection title:dtstart:deleted":
          "Row: 0 title=Dentist, dtstart=1798034400000, deleted=0\n"}  # 2026-12-23 14:00 UTC = 15:00 at +0100
    cfg = env.load("calendar/event").config
    assert cf._check_event(ev.get, cfg) == 1.0
    assert cf._check_event(ev.get, dict(cfg, time="14:00")) == 0.0
    assert cf._check_timeout({"settings get system screen_off_timeout": "300000\n"}.get, {"minutes": 5}) == 1.0


def test_cuttlefish_holds_the_phone_after_an_action_in_lockstep(monkeypatch):
    from interaction_gym.cua.adapters import cuttlefish as cf
    env = cf.Cuttlefish(work="/tmp/cf_test")
    env.size, sent = (720, 1348), []
    monkeypatch.setattr(env.phone, "qmp", lambda c, **a: sent.append(c) or {"return": {}})
    monkeypatch.setattr(env.phone, "shell", lambda cmd, timeout=60: "")
    monkeypatch.setattr(env.phone, "screendump", lambda: b"png")
    h = {}
    env.act(h, "click", {"x": 1, "y": 1})  # free clock: nobody pauses, the phone runs on (held only for the dump)
    assert sent == ["stop", "cont"] and env.self_held is None and not env.paused
    env.pause(h); env.resume(h); sent.clear()  # lockstep: the backend pauses and resumes
    env.act(h, "click", {"x": 1, "y": 1})
    assert sent == ["stop"] and env.paused and env.self_held is not None and env.held_ms(h) >= 0
    held = env.held_ms(h)
    assert env.pause(h) and env.self_held is None and env.held >= held
