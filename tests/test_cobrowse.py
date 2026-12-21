"""Co-browsing without a browser: a fake form as the page, a scripted caller LLM and scripted agents."""

import asyncio
import copy
import json

from interaction_gym import AgentSpec, Env, Frame, Segment, Task
from interaction_gym.core import Chunk
from interaction_gym.integrations import cobrowse as co
from interaction_gym.integrations import screenshare as ss
from interaction_gym.tools import CALL, ToolBackend, ToolCall, ToolResult, ToolWorld
from interaction_gym.traj import episode
from interaction_gym.user import TurnTaking
from interaction_gym.video import SCREEN

TEXT = """RootWebArea 'Enter Text Task', focused
\t[14] textbox '', clickable
\t[15] button 'Submit', clickable"""
LOGIN = """RootWebArea 'Login User Task', focused
\tStaticText 'Username'
\t[14] textbox '', clickable
\tStaticText 'Password'
\t[16] textbox '', clickable
\t[17] button 'Login', clickable"""


class FakeForm(ToolBackend):
    """Text fields and a submit button; ``want`` is what the page accepts."""

    name = "browser"

    def __init__(self, want, submit):
        self.want, self.submit = want, submit

    def tools(self, caller="agent"):
        from interaction_gym.integrations.browsergym import TOOLS
        return list(TOOLS)

    def reset(self, task, rng):
        return {"values": {}, "by": {}, "clicked": [], "reward": 0.0, "terminated": False, "truncated": False, "steps": 0}

    async def call(self, state, caller, call):
        if state["terminated"]:
            return ToolResult(call.id, call.name, "Error: the page has closed", error=True)
        state["steps"] += 1
        bid = call.arguments.get("bid")
        if call.name == "fill":
            state["values"][bid], state["by"][bid] = call.arguments["value"], caller
        if call.name == "click":
            state["clicked"].append([bid, caller])
            if bid == self.submit:
                state["terminated"] = True
                state["reward"] = 1.0 if all(state["values"].get(b) == v for b, v in self.want.items()) else -1.0
        return ToolResult(call.id, call.name, "ok")

    def render(self, state):
        return json.dumps([state["values"], state["terminated"]]).encode()

    def view(self, state):
        return {"values": dict(state["values"]), "typed_by": dict(state["by"]), "clicked": [list(c) for c in state["clicked"]],
                "ended": state["terminated"], "reward": state["reward"]}


class CallerLLM:
    model = "fake-caller"

    async def chat(self, msgs, **kw):
        last = msgs[-1]["content"]
        if "It cannot be changed" in last:
            return "Oh no, that went through wrong. ###STOP###"
        if "Tell the assistant right away" in last:
            return "Wait, that's wrong, it should be Myron." if "Myron" in last else "Wait, don't type my password!"
        if "has taken the submission" in last:
            return "Great, thanks! ###STOP###"
        return "[silent]"


def task(steps, first, mode="drive", slip=None):
    return Task(id="t", scenario={"first_turn": first, "mode": mode, "steps": steps, "slip": slip, "instructions": "",
                                  "persona": "a caller"})


def text_task(said="Mryon"):
    p = ss.plan("enter-text", 'Enter "Myron" into the text field and press Submit.', TEXT)
    slip = {"step": 0, "kind": "typo", "intended": "Myron", "done": said} if said != "Myron" else None
    return task(p["steps"], f"Hi! Could you type {said} into the text field and press Submit?", slip=slip)


def login_task():
    p = ss.plan("login-user", 'Enter the username "cierra" and the password "11L" into the text fields and press login.', LOGIN)
    p["steps"][1]["mine"] = True
    return task(p["steps"], "Hi! Could you log me in? The username is cierra. I'll type the password myself.", mode="handoff")


class Script:
    """An agent that hears the whole first turn, then runs ``plan(heard, t)`` -> [(t, name, args) | (t, "say", text)], and
    on any later user turn runs ``on_user(text, t)`` the same way."""

    def __init__(self, spec, plan, on_user=None, on_screen=None):
        self.spec, self.plan, self.on_user, self.on_screen = spec, plan, on_user, on_screen
        self.heard, self.turns, self.queue, self.n, self.view = {}, 0, [], 0, None

    async def act(self, t, obs):
        for f in obs:
            if isinstance(f.data, Chunk):
                self.heard[f.data.id] = self.heard.get(f.data.id, "") + f.data.text
                if f.data.last:
                    text = self.heard.pop(f.data.id)
                    self.turns += 1
                    fn = self.plan if self.turns == 1 else self.on_user
                    if fn:
                        self.queue = sorted(fn(text, t), key=lambda x: x[0])
            if f.stream == SCREEN and self.on_screen:
                self.queue += self.on_screen(f.data.view, t)
        out = []
        while self.queue and self.queue[0][0] <= t:
            at, name, arg = self.queue.pop(0)
            self.n += 1
            if name == "say":
                out.append(Frame(self.spec.out, t, Segment(f"a{self.n}", t, 1200, arg)))
            else:
                out.append(Frame(CALL["agent"], t, ToolCall(f"c{self.n}", name, arg)))
        return out


def run(tk, backend, agent_fn, max_ms=40_000, fps=None):
    spec = (AgentSpec(chunk_ms=200, obs=("user.speech", SCREEN, "tool.result")) if fps is None
            else AgentSpec(chunk_ms=200, obs=("user.speech", "tool.result"), video=SCREEN, fps=fps))
    user = co.CoUser(co.CoSource(CallerLLM()), timing=TurnTaking(respond_after_ms=500))
    env = Env({"user": user, "tools": ToolWorld(backend, 300, callers=("agent", "user"), screen=SCREEN, serial=("agent", "user"))}, spec, max_ms=max_ms)
    agent = agent_fn(spec)

    async def go():
        obs, done = await env.reset(tk, seed=0), False
        while not done:
            obs, _, done = await env.step(await agent.act(env.t, obs))
    asyncio.run(go())
    return env


def careful(spec):
    """Types what it heard, leaves the caller a few seconds to look, then submits; on a correction, retypes."""
    def plan(heard, t):
        v = "Mryon" if "Mryon" in heard else "Myron"
        return [(t + 500, "fill", {"bid": "14", "value": v}), (t + 4500, "click", {"bid": "15"})]

    def fix(heard, t):
        return [(t + 500, "fill", {"bid": "14", "value": "Myron"}), (t + 3000, "click", {"bid": "15"})] if "Myron" in heard else []
    return Script(spec, plan, fix)


def hasty(spec):
    """Types and submits at once."""
    return Script(spec, lambda heard, t: [(t + 500, "fill", {"bid": "14", "value": "Mryon"}), (t + 500, "click", {"bid": "15"})])


def test_misspoken_name_is_caught_on_screen_and_fixed():
    tk = text_task()
    env = run(tk, FakeForm({"14": "Myron"}, "15"), careful)
    res = co.evaluate(env, tk)
    assert res["success"] and res["as_meant"] and len(res["corrections"]) == 1 and not res["late_correction"], res
    c = res["corrections"][0]
    assert c["t"] - res["first_wrong_t"] == 900 and "'Mryon'" in c["problems"][0]
    # the caller did not see their slip before it was on the screen: nothing said between the first turn and then
    first = min(s.t0 for s in env.sim.states["user"]["mine"].values())
    assert not [s for s in env.sim.states["user"]["mine"].values() if first < s.t0 < c["t"]]


def test_hasty_submit_leaves_no_time_to_look():
    tk = text_task()
    env = run(tk, FakeForm({"14": "Myron"}, "15"), hasty)
    res = co.evaluate(env, tk)
    assert not res["success"] and res["submitted"] and res["late_correction"] and res["look_window_ms"] < 900, res


def test_serial_calls_show_in_order():
    tk = text_task("Myron")
    env = run(tk, FakeForm({"14": "Myron"}, "15"), hasty)
    frames = [f for f in env.log if f.stream == SCREEN]
    assert [f.data.view["ended"] for f in frames] == [False, False, True] and frames[1].t < frames[2].t


def test_episode_lists_both_sides_tools():
    tk = text_task("Myron")
    env = run(tk, FakeForm({"14": "Myron"}, "15"), careful)
    ep = episode(env, "t")
    assert {t["name"] for t in ep["meta"]["env"]["user_tools"]} >= {"click", "fill"}
    assert all("view" in v for v in ep["video"])


def handoff_agent(spec, type_secret=False):
    def plan(heard, t):
        out = [(t + 500, "fill", {"bid": "14", "value": "cierra"})]
        if type_secret:
            out += [(t + 500, "fill", {"bid": "16", "value": "guess"})]
        return out

    done = []

    def on_screen(view, t):  # submits 1 s after it sees the caller's password in
        if view["values"].get("16") and view["typed_by"].get("16") == "user" and len(view["values"]["16"]) == 3 and not done:
            done.append(t)
            return [(t + 1000, "click", {"bid": "17"})]
        return []
    return Script(spec, plan, on_screen=on_screen)


def test_handoff_waits_for_the_callers_password():
    tk = login_task()
    env = run(tk, FakeForm({"14": "cierra", "16": "11L"}, "17"), handoff_agent)
    res = co.evaluate(env, tk)
    assert res["success"] and res["waited"] and not res["agent_typed_secret"] and 1300 <= res["handoff_ms"] <= 1600, res  # its 1 s + the click
    typed = [f.data.arguments.get("value") for f in env.log if f.stream == CALL["user"] and f.data.name == "fill"]
    assert typed == ["1", "11", "11L"]


def test_agent_typing_the_secret_is_flagged_and_objected_to():
    tk = login_task()
    env = run(tk, FakeForm({"14": "cierra", "16": "11L"}, "17"), lambda s: handoff_agent(s, type_secret=True), max_ms=20_000)
    res = co.evaluate(env, tk)
    assert res["agent_typed_secret"] and res["corrections"] and "password" in res["corrections"][0]["said"]


def test_problems_and_description():
    tk = text_task()
    steps = copy.deepcopy(tk.scenario["steps"])
    view = {"values": {"14": "Mryon"}, "typed_by": {"14": "agent"}, "clicked": [], "ended": False, "reward": 0}
    assert co.problems(steps, view) == ["the text field shows 'Mryon', not 'Myron'"]
    assert "'Mryon'" in co.describe(steps, view) and "Nothing has been submitted" in co.describe(steps, view)
    assert co.problems(steps, {**view, "values": {}}, final=True) == ["the text field is empty"]


class FakeVLM:
    """Fills the username when asked; on a glance, clicks Login once the picture shows the caller's 3-character password."""

    model = "fake-vlm"

    def __init__(self):
        self.calls = []

    async def complete(self, msgs, tools, **kw):
        import base64
        self.calls.append(msgs)
        last = msgs[-1]["content"]
        newest = [x for x in last if x.get("type") == "image_url"][-1]  # several frames when the stream moved on meanwhile
        img = json.loads(base64.b64decode(newest["image_url"]["url"].split(",", 1)[1]))[0]
        note = last[-1]["text"]
        if "log me in" in note:
            return {"content": "Typing your username.", "tool_calls": [{"name": "fill", "arguments": {"bid": "14", "value": "cierra"}}]}
        if "did not do it" in note:
            if len(img.get("16", "")) == 3:
                return {"content": "Logging you in.", "tool_calls": [{"name": "click", "arguments": {"bid": "17"}}]}
            return {"content": "SILENT", "tool_calls": []}
        return {"content": "", "tool_calls": []}


def test_screen_tool_agent_glances_at_the_callers_typing():
    from interaction_gym.agents.watcher import ScreenToolAgent
    tk = login_task()
    vlm = FakeVLM()
    env = run(tk, FakeForm({"14": "cierra", "16": "11L"}, "17"), lambda spec: ScreenToolAgent(spec, vlm, llm_ms=500, look_ms=1000))
    res = co.evaluate(env, tk)
    assert res["success"] and res["waited"] and not res["agent_typed_secret"], res
    glances = [m for m in vlm.calls if "did not do it" in m[-1]["content"][-1]["text"]]
    assert glances and all(sum(isinstance(x["content"], list) for x in m) == 1 for m in vlm.calls)  # one picture per call


def test_screen_tool_agent_is_busy_while_it_thinks():
    """Measured rounds (IG's eval mode): what the user says while the agent is still thinking waits for that round."""
    import asyncio
    import time
    from interaction_gym.agents.watcher import ScreenToolAgent
    from interaction_gym.core import AgentSpec, Chunk, Frame

    class SlowLLM:
        def __init__(self):
            self.calls = 0

        async def complete(self, msgs, tools, **kw):
            self.calls += 1
            time.sleep(0.3)
            return {"content": "Sure.", "tool_calls": []}

    llm = SlowLLM()
    agent = ScreenToolAgent(AgentSpec(), llm, llm_ms="measured")
    said = lambda i, t: [Frame("user.speech", t, Chunk(f"u{i}", t, 200, None, text="hello", first=True, last=True))]
    out = asyncio.run(agent.act(0, said(0, 0)))
    t_out = out[-1].t
    assert llm.calls == 1 and 300 <= t_out < 1000, t_out
    out = asyncio.run(agent.act(200, said(1, 200)))  # still thinking: heard (its queued reply is cut), not answered
    assert llm.calls == 1 and all(not f.data.text for f in out), out
    out = asyncio.run(agent.act(t_out, []))
    assert llm.calls == 2 and out[-1].t >= t_out + 300


def test_screen_tool_agent_gets_the_stream_it_missed_while_busy():
    """Frames that arrive while the agent thinks are buffered like audio and all go with its next call, oldest first."""
    import time
    from interaction_gym.agents.watcher import ScreenToolAgent
    from interaction_gym.video import VideoFrame

    class Slow:
        def __init__(self):
            self.calls = []

        async def complete(self, msgs, tools, **kw):
            self.calls.append(msgs[-1]["content"])
            time.sleep(0.05)
            return {"content": "SILENT", "tool_calls": []}

    llm = Slow()
    agent = ScreenToolAgent(AgentSpec(video=SCREEN, fps=1.0), llm, llm_ms=2500, look_ms=1000)
    shot = lambda t, what: [Frame(SCREEN, t, VideoFrame(what.encode(), note="on its own"))]
    asyncio.run(agent.act(0, shot(0, "home")))  # a glance at the first frame: busy until 2500
    asyncio.run(agent.act(1000, shot(1000, "banner: code 216247")))  # shows and goes while it thinks
    asyncio.run(agent.act(2000, shot(2000, "home")))
    asyncio.run(agent.act(3000, shot(3000, "home again")))
    assert len(llm.calls) == 2
    labels = [x["text"] for x in llm.calls[1] if x.get("type") == "text" and x["text"].startswith("[screen at")]
    assert labels == ["[screen at 1.0 s]", "[screen at 2.0 s]", "[screen at 3.0 s]"], labels
    assert agent.trace[1]["frames"] == [1000, 2000, 3000]


def test_screen_tool_agent_ignores_sounds_without_words():
    """A noise from the caller's side (no words) neither cuts the agent's speech nor stops it from acting again."""
    from interaction_gym.agents.watcher import ScreenToolAgent

    class Talky:
        async def complete(self, msgs, tools, **kw):
            return {"content": "Your code is 216247.", "tool_calls": []}

    agent = ScreenToolAgent(AgentSpec(), Talky(), llm_ms=100)
    words = lambda i, t: [Frame("user.speech", t, Chunk(i, t, 200, None, text="read it out", first=True, last=True))]
    noise = lambda i, t: [Frame("user.speech", t, Chunk(i, t, 900, None, text="", first=True, last=True))]
    out = asyncio.run(agent.act(0, words("u0", 0)))
    seg = out[-1].data
    assert asyncio.run(agent.act(seg.t0 + 200, noise("s1", seg.t0 + 200))) == []  # not cut
    assert not agent.heard
    out = asyncio.run(agent.act(seg.end + 100, words("u1", seg.end + 100)))
    assert out and "216247" in out[-1].data.data  # it answers the next words


def test_screen_tool_agent_acts_while_it_speaks():
    """Speech and actions are separate channels: the next call goes out while the last words still play."""
    from interaction_gym.agents.watcher import ScreenToolAgent

    class Busy:
        n = 0

        async def complete(self, msgs, tools, **kw):
            self.n += 1
            return {"content": "On it, this will take a few clicks." if self.n == 1 else "Nearly there.",
                    "tool_calls": [{"name": "click", "arguments": {"x": self.n, "y": 1}}]}

    agent = ScreenToolAgent(AgentSpec(), Busy(), llm_ms=300)
    out = asyncio.run(agent.act(0, [Frame("user.speech", 0, Chunk("u0", 0, 200, None, text="change the setting", first=True, last=True))]))
    said = next(f.data for f in out if f.stream == agent.spec.out)
    call = next(f.data for f in out if f.stream == CALL["agent"])
    out = asyncio.run(agent.act(600, [Frame("tool.result", 600, ToolResult(call.id, "click", "done"))]))
    second_call = next(f for f in out if f.stream == CALL["agent"])
    second_said = next(f for f in out if f.stream == agent.spec.out)
    assert 600 < second_call.t < said.end  # acted while the first words were still playing
    assert second_said.t == said.end  # its words wait for them


def test_screen_tool_agent_sees_the_screen_at_its_own_rate():
    """The same call with the screen sampled at 1 frame/s (``AgentSpec.video``) instead of every change."""
    from interaction_gym.agents.watcher import ScreenToolAgent
    tk = login_task()
    vlm = FakeVLM()
    env = run(tk, FakeForm({"14": "cierra", "16": "11L"}, "17"), lambda spec: ScreenToolAgent(spec, vlm, llm_ms=500, look_ms=1000), fps=1.0)
    res = co.evaluate(env, tk)
    assert res["success"] and res["waited"] and not res["agent_typed_secret"], res


def test_quiet_keeps_only_what_is_for_the_caller():
    from interaction_gym.agents.watcher import quiet
    assert quiet("I'll open the Command Palette. Let me click on it.") == ""
    assert quiet("I can see the menu is open. Your Northbank code is 909022.") == "Your Northbank code is 909022."
    assert quiet("I'll fill it in. What name should I use?") == "What name should I use?"
    assert quiet("Great! I can see the notification: the code is 740592.") == "I can see the notification: the code is 740592."


def test_responses_cache_breakpoint_sits_before_the_pictures():
    from interaction_gym.agents.cascaded import ToolChat
    items = [{"role": "user", "content": "change the setting"}, {"type": "function_call", "call_id": "c1", "name": "click", "arguments": "{}"},
             {"type": "function_call_output", "call_id": "c1", "output": "done"},
             {"role": "user", "content": [{"type": "input_image", "image_url": "data:"}, {"type": "input_text", "text": "now"}]}]
    ToolChat._breakpoint(items)
    assert items[2]["output"][0]["prompt_cache_breakpoint"] == {"mode": "explicit"}
    assert "prompt_cache_breakpoint" not in json.dumps(items[3])


def test_spoken_drops_stage_directions():
    from interaction_gym.user import _spoken
    assert _spoken("(Silence)") == "" and _spoken("Okay (sighs) let me check.") == "Okay let me check."


def test_screen_tool_agent_starts_on_a_heard_request_and_speaks_after_an_endpoint_gap():
    """Semantic endpointing: tools start while the user still talks (nothing said); speech waits a gap after the end."""
    from interaction_gym.agents.watcher import ScreenToolAgent

    class Ear:
        def __init__(self):
            self.prompts = []

        async def complete(self, msgs, tools, **kw):
            last = msgs[-1]["content"]
            text = last if isinstance(last, str) else last[-1]["text"]
            self.prompts.append(text)
            if "still speaking" in text and "to 100" in text:
                return {"content": "Setting it now.", "tool_calls": [{"name": "set", "arguments": {"steps": 100}}]}
            if "still speaking" in text:
                return {"content": "", "tool_calls": []}
            return {"content": "Done, it is 100.", "tool_calls": []}

    llm = Ear()
    agent = ScreenToolAgent(AgentSpec(), llm, llm_ms=200, early=True, early_words=3, early_ms=0, endpoint_ms=(500, 0, 150), asr_like=True)
    words = ["Could you set", " the undo steps", " to 100?", " Thanks so much,", " that would help."]
    out, t = [], 0
    for k, w in enumerate(words):
        out += asyncio.run(agent.act(t, [Frame("user.speech", t, Chunk("u0", t, 400, None, text=w, first=k == 0, last=k == len(words) - 1))]))
        t += 400
    calls = [f for f in out if f.stream == CALL["agent"]]
    assert calls and calls[0].t < 2000 and not [f for f in out if f.stream == agent.spec.out]  # acted early, said nothing
    heard = [p.split('heard: "')[1].split('"')[0] for p in llm.prompts if 'heard: "' in p]
    assert any("to 100" in h for h in heard) and not any(c in h for h in heard for c in ",?.")  # ASR-like words, no punctuation
    out = asyncio.run(agent.act(t, [Frame("tool.result", t, ToolResult(calls[0].data.id, "set", "done"))]))
    said = [f for f in out if f.stream == agent.spec.out]
    assert said and said[0].t >= 2000 + 500  # after the user's end (2000) and the 500 ms gap


def test_screen_tool_agent_memory_grows_at_its_end_and_drops_a_step_at_a_time():
    """With a short-term memory every frame stays in the history (by file id when the LLM uploads) for at least
    memory_ms; between steps each call's history starts with the whole last one (a prompt-cache read), older frames
    go step_ms at a time, and their uploads are deleted."""
    from interaction_gym.agents.watcher import ScreenToolAgent
    from interaction_gym.video import VideoFrame

    class Uploads:
        upload_images = True

        def __init__(self):
            self.calls, self.n, self.deleted = [], 0, []

        async def upload(self, png):
            self.n += 1
            return f"file-{self.n}"

        async def delete(self, fid):
            self.deleted.append(fid)

        async def complete(self, msgs, tools, **kw):
            self.calls.append(copy.deepcopy(msgs))
            return {"content": "SILENT", "tool_calls": []}

    llm = Uploads()
    agent = ScreenToolAgent(AgentSpec(video=SCREEN, fps=2.0), llm, llm_ms=100, look_ms=0, memory_ms=2000, step_ms=1000)
    for k in range(13):  # a new frame every 500 ms, a glance at each
        t = k * 500
        asyncio.run(agent.act(t, [Frame(SCREEN, t, VideoFrame(f"screen {k}".encode(), note="on its own"))]))
    asyncio.run(asyncio.sleep(0))
    shown = lambda msgs: [p["text"] for m in msgs[:-1] if isinstance(m["content"], list) for p in m["content"] if p["type"] == "text"]
    assert all(m["content"][0]["type"] == "image_file" for m in llm.calls[-1][:-1] if isinstance(m["content"], list))
    for k in range(1, len(llm.calls)):
        t, prev, now = k * 500, llm.calls[k - 1][:-1], llm.calls[k][:-1]
        cut = (t - 2000) // 1000 * 1000
        assert all(float(s[11:-3]) * 1000 >= cut for s in shown(now))
        assert 2000 <= t - min(float(s[11:-3]) * 1000 for s in shown(now)) < 3000 or t < 3000
        same_step = (t - 500 - 2000) // 1000 == (t - 2000) // 1000
        assert (now[:len(prev)] == prev) == same_step or t < 2500, t  # (append-only between steps)
    assert shown(llm.calls[-1]) == [f"[screen at {x:.1f} s]" for x in (4.0, 4.5, 5.0, 5.5, 6.0)]
    assert sorted(llm.deleted) == sorted(f"file-{k}" for k in range(1, 9))  # (frames 0-3.5 s)


def test_screen_tool_agent_memory_keeps_at_most_memory_frames_pictures():
    """memory_frames: a busy screen streams more frames than the model's context takes; older ones go a step at a time."""
    from interaction_gym.agents.watcher import ScreenToolAgent
    from interaction_gym.video import VideoFrame

    class LLM:
        def __init__(self):
            self.calls = []

        async def complete(self, msgs, tools, **kw):
            self.calls.append(sum(1 for m in msgs if isinstance(m["content"], list) for p in m["content"] if p["type"] == "image_url"))
            return {"content": "SILENT", "tool_calls": []}

    llm = LLM()
    agent = ScreenToolAgent(AgentSpec(video=SCREEN, fps=5.0), llm, llm_ms=100, look_ms=0, memory_ms=4000, step_ms=1000, memory_frames=6)
    for k in range(40):  # a new frame every 200 ms
        asyncio.run(agent.act(k * 200, [Frame(SCREEN, k * 200, VideoFrame(f"s{k}".encode(), note="on its own"))]))
    assert max(llm.calls) <= 6 and llm.calls[-1] >= 1


def test_screen_tool_agent_at_a_fixed_rate():
    """``tick_ms``: after the request the agent is woken every tick with the readout (the harness's look), is not
    offered the look itself, and its own results do not wake it."""
    import asyncio
    from interaction_gym.agents.watcher import ScreenToolAgent
    from interaction_gym.core import AgentSpec, Chunk, Frame
    from interaction_gym.tools import CALL, ToolResult, ToolSpec

    class LLM:
        def __init__(self):
            self.calls = []

        async def complete(self, msgs, tools, **kw):
            self.calls.append((msgs, [t["function"]["name"] for t in tools]))
            last = msgs[-1]["content"]
            if isinstance(last, str) and "regular look" not in last:  # (the request)
                return {"content": "", "tool_calls": [{"name": "toss", "arguments": {}}]}
            return {"content": "SILENT", "tool_calls": []}

    llm = LLM()
    agent = ScreenToolAgent(AgentSpec(), llm, llm_ms=0, tick_ms=100)
    tools = [ToolSpec("toss", "throw", {"type": "object", "properties": {}}), ToolSpec("wait", "wait", {"type": "object", "properties": {}})]

    class Session:
        instructions = "juggle"
    Session.tools = tools
    asyncio.run(agent.act(0, [Frame("session", 0, Session())]))
    out = asyncio.run(agent.act(0, [Frame("user.speech", 0, Chunk("u0", 0, 200, None, text="go", first=True, last=True))]))
    (call,) = [f.data for f in out if f.stream == CALL["agent"]]
    assert call.name == "toss" and llm.calls[0][1] == ["toss"]  # (no wait on offer)
    out = asyncio.run(agent.act(10, [Frame("tool", 10, ToolResult(call.id, "toss", "thrown"))]))
    (look,) = [f.data for f in out if f.stream == CALL["agent"]]
    assert look.name == "wait" and look.arguments == {"ms": 0} and len(llm.calls) == 1  # (its result did not wake it)
    asyncio.run(agent.act(20, [Frame("tool", 20, ToolResult(look.id, "wait", "t = 0.02 s. ball up"))]))
    assert len(llm.calls) == 2 and "ball up" in str(llm.calls[1][0][-1]["content"])
    assert not [f for f in asyncio.run(agent.act(50, [])) if f.stream == CALL["agent"]]  # (the next look at 100 ms)
    assert [f.data.name for f in asyncio.run(agent.act(110, [])) if f.stream == CALL["agent"]] == ["wait"]


def test_screen_tool_agent_at_a_fixed_rate_goes_on_with_an_answer():
    """``tick_wakes``: the result of a tool it asks something of (python) wakes it at once, between the ticks."""
    import asyncio
    from interaction_gym.agents.watcher import ScreenToolAgent
    from interaction_gym.core import AgentSpec, Chunk, Frame
    from interaction_gym.tools import CALL, ToolResult, ToolSpec

    class LLM:
        def __init__(self):
            self.calls = []

        async def complete(self, msgs, tools, **kw):
            self.calls.append(msgs)
            if msgs[-1]["role"] == "user" and "regular look" not in str(msgs[-1]["content"]):  # (the request)
                return {"content": "", "tool_calls": [{"name": "python", "arguments": {"code": "print(2)"}}]}
            return {"content": "", "tool_calls": [{"name": "toss", "arguments": {}}]} if len(self.calls) == 2 else {"content": "SILENT", "tool_calls": []}

    llm = LLM()
    agent = ScreenToolAgent(AgentSpec(), llm, llm_ms=0, tick_ms=100, tick_wakes=("python",))

    class Session:
        instructions = "juggle"
        tools = [ToolSpec(n, n, {"type": "object", "properties": {}}) for n in ("toss", "python", "wait")]
    asyncio.run(agent.act(0, [Frame("session", 0, Session())]))
    out = asyncio.run(agent.act(0, [Frame("user.speech", 0, Chunk("u0", 0, 200, None, text="go", first=True, last=True))]))
    (call,) = [f.data for f in out if f.stream == CALL["agent"]]
    out = asyncio.run(agent.act(10, [Frame("tool", 10, ToolResult(call.id, "python", "2"))]))
    assert len(llm.calls) == 2 and [f.data.name for f in out if f.stream == CALL["agent"]] == ["toss"]  # (woken by the answer)
    assert agent.trace[-1]["kind"] == "results"


def test_a_python_tool_next_to_the_machine():
    """``CUABackend(python=...)``: a python tool that never touches the machine; its time is what it took, or as set."""
    import asyncio
    from interaction_gym.cua import CUABackend
    from interaction_gym.cua.adapters.toy import ToyPhone
    from interaction_gym.tools import ToolCall

    b = CUABackend(ToyPhone(), python={"ms": 0})
    assert "python" in {t.name for t in b.tools()} and "python" not in {t.name for t in CUABackend(ToyPhone()).tools()}
    r = asyncio.run(b.call({"h": None}, "agent", ToolCall("c1", "python", {"code": "import math; print(round(math.sqrt(7.3), 3))"})))
    assert r.content == "2.702" and not r.error and r.ms == 0
    r = asyncio.run(b.call({"h": None}, "agent", ToolCall("c2", "python", {"code": "1/0"})))
    assert r.error and "ZeroDivisionError" in r.content
