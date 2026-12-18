"""Any CUA environment as a duplex call (``interaction_gym.cua``): the caller asks for a benchmark task by voice and
watches the shared screen; a vision LLM operates the machine and talks. The adapter is named, so the same script runs
the toy phone, AndroidWorld, OSWorld or any adapter served by ``cua.remote``.

    python examples/cua_demo.py --env toy --ids message,alarm --cues none,misspoke
    # an adapter in its own environment (see cua/adapters/androidworld.py, osworld.py):
    python examples/cua_demo.py --env remote --url http://127.0.0.1:8030 --ids ContactsAddContact --cues none,misspoke,withheld
    python examples/cua_demo.py ... --tts --out runs/cua_aw          # voices, and a browsable run
    python examples/cua_demo.py ... --voices --fps 1 --clock data --out runs/cua_aw   # IG's realistic caller (persona voice,
    # clones, surroundings, backchannels), a steady assistant voice, the screen streamed at 1 frame/s

The caller runs on ``IG_LLM_*``; the agent on ``IG_VLM_*`` (a model that takes images; tool calls parsed from its text
unless ``--native``). ``--clock``, IG's two modes:

- ``eval`` (default): the assistant cannot stop simulated time. Each of its rounds takes as long as it really took
  (LLM and TTS), it starts no other round meanwhile, and each action takes as long as it took on the machine; the
  machine runs as long as the simulated time (paused only while the caller and the checks are computed, which belong
  to the simulator).
- ``data`` (data simulation): the assistant may stop simulated time to generate what it needs. Every round takes
  ``--llm-ms`` (0: none) and every action ``--action-ms``, whatever they took (``--action-ms measured``: as long as it
  took on the machine); the machine still runs only as long as the simulated time (reproducible, independent of the
  agent's speed) — exactly so only on a machine that can be paused (OSWorld's VM; not AndroidWorld's emulator).
- ``free``: neither; fixed ``--llm-ms`` / ``--action-ms`` while the machine runs in real time (the first live calls).
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from interaction_gym import AgentSpec, Env, cua
from interaction_gym.agents.cascaded import ToolChat
from interaction_gym.agents.watcher import ScreenToolAgent
from interaction_gym.agents.speech import SteadySpeech, Tempo
from interaction_gym.clients import CloneWithFallback, OpenAIChat, OpenAISpeech
from interaction_gym.envvars import getenv
from interaction_gym.integrations import cobrowse as co
from interaction_gym.media import MediaStore
from interaction_gym.tools import RESULT
from interaction_gym.traj import episode, save
from interaction_gym.soundscape import Soundscape
from interaction_gym.user import PERSONA, LLMListener, ResponseDelay, TurnTaking, Voice
from interaction_gym.video import SCREEN

LLM_URL, LLM_MODEL = getenv("IG_LLM_URL", "http://localhost:8000/v1"), getenv("IG_LLM_MODEL", "Qwen3.8-27B")
VLM_URL, VLM_MODEL = getenv("IG_VLM_URL", LLM_URL), getenv("IG_VLM_MODEL", LLM_MODEL)
TTS_URL, TTS_MODEL = getenv("IG_TTS_URL", "http://localhost:8001/v1"), getenv("IG_TTS_MODEL", "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice")
CLONE_URL, CLONE_MODEL = getenv("IG_CLONE_URL", "http://localhost:8007/v1"), getenv("IG_CLONE_MODEL", "cosyvoice3")  # Fun-CosyVoice3
SR = 24000


def note(res: dict) -> str:
    s, w = res.get("slip"), res.get("withheld")
    what = (f"misspoke {s['intended']!r} as {s['done']!r}" if s else f"held back {w['value']!r}" if w else
            f"{len(res['asks']) + 1} requests one at a time" if res["cue"] == "staged" else "asked as written")
    k = len(res["corrections"])
    fix = "no corrections" if not k else f"{k} correction{'s' if k > 1 else ''}" + (" (too late)" if res["late_correction"] else "")
    held = "" if not w else f" · asked {'yes' if res.get('asked') else 'no'} · guessed {'yes' if res.get('guessed') else 'no'}"
    ck = res.get("clock")
    clock = f" · machine ahead ≤ {ck['max_ahead_ms'] / 1000:.1f} s" if ck and ck["mode"] == "lockstep" else ""
    cues = ""
    for c in res.get("screen_cues") or []:
        if c["shown_t"] is None:
            cues += f" · {c['kind']} not shown"
        elif c["kind"] == "awaited":
            cues += " · code " + ("not read" if c["read_t"] is None else f"read after {c['latency_ms'] / 1000:.1f} s")
        else:
            cues += " · advert " + ("mentioned" if c["mentioned_t"] is not None else "ignored")
    return f"{what} · {fix}{held}{cues} · {res['actions']} actions{clock} · checker {'pass' if res['success'] else 'fail'}"


async def run(env_, tid, cue, seed, args, llm, vlm, tts, media):
    task = cua.make_task(env_, tid.split("+") if "+" in tid else tid, cue, seed, notify=args.notify, caller=args.voices)
    spec = (AgentSpec(chunk_ms=200, obs=("user.speech", SCREEN, RESULT["agent"]), sr=SR) if args.fps is None  # every change
            else AgentSpec(chunk_ms=200, obs=("user.speech", RESULT["agent"]), sr=SR, video=SCREEN, fps=args.fps))
    if args.voices:  # IG's caller: a persona's preset voice for the first turn, every later turn cloned from it (Fun-CosyVoice3),
        # a content-aware reply gap, the persona's surroundings and events, backchannels decided by the LLM
        clone = CloneWithFallback(OpenAISpeech(CLONE_URL, CLONE_MODEL, sr=SR), tts, task.scenario.get("voice", args.caller_voice))
        first = Tempo(tts, args.speech_rate) if args.speech_rate != 1 else tts  # (later turns are cloned from it: they keep its pace)
        user = cua.CUACaller(cua.CUASource(llm), voice=Voice(first, clone=clone),
                             timing=TurnTaking(response_delay=ResponseDelay(), nudge_after_ms=15000),
                             behaviors=PERSONA, listener=LLMListener(llm), soundscape=Soundscape(bank=getenv("IG_SOUNDBANK", "synthetic")))
    else:
        voice = Voice(tts, voice=args.caller_voice) if tts else Voice()
        user = cua.CUACaller(cua.CUASource(llm), voice=voice, timing=TurnTaking(respond_after_ms=600, nudge_after_ms=15000))
    real = args.clock == "eval"
    world = cua.tool_world(env_, latency_ms="measured" if real else args.action_ms, clock="free" if args.clock == "free" else "lockstep",
                           refresh_ms=args.refresh_ms or (round(1000 / args.fps) if args.fps else None), check_ms=args.check_ms, recheck_ms=args.recheck_ms,
                           quiet_ms=None if args.stream else 15_000)
    sim = Env({"user": user, "tools": world}, spec, max_ms=args.max_s * 1000)
    if args.max_agent_calls and hasattr(vlm, "max_calls"):  # (the cap is per call: the client is shared by the run)
        vlm.max_calls = vlm.usage.get("requests", 0) + args.max_agent_calls
    agent_tts = (SteadySpeech(Tempo(tts, args.speech_rate) if args.speech_rate != 1 else tts, seed=seed)  # one steady preset voice
                 if args.voices else tts)
    agent = ScreenToolAgent(spec, vlm, "measured" if real else args.llm_ms, args.look_ms, max_rounds=args.max_rounds, tts=agent_tts,
                            voice=args.agent_voice, keep_results=3, max_frames=args.max_frames, quiet=not args.narrate)
    try:
        obs, done = await sim.reset(task, seed=0), False
        while not done:
            obs, _, done = await sim.step(await agent.act(sim.t, obs))
        res = cua.evaluate(sim, task)
    finally:
        if sim.sim is not None:
            cua.CUABackend.close(cua.backend_state(sim))
    parts = {"as_meant": float(res["as_meant"]), "late_correction": float(res["late_correction"])}
    ep = episode(sim, task.id, media=media, agent=agent, verifier=cua.VERIFIER, reward={"total": float(res["success"]), "parts": parts},
                 meta={"coords": getattr(env_, "coords", "pixels"), "benchmark": f"cua.{env_.name}.{tid}", "goal": task.scenario["steps"][0]["want"], "cua": {k: v for k, v in res.items() if k != "user_llm"},
                       "agent_rounds": agent.trace})
    return task, res, ep


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="toy")
    ap.add_argument("--url", help="for --env remote")
    ap.add_argument("--kw", nargs="*", default=[], help="adapter keyword arguments key=value")
    ap.add_argument("--ids", required=True, help="comma-separated task ids; a+b is one staged chain")
    ap.add_argument("--cues", default="none")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--tts", action="store_true")
    ap.add_argument("--caller-voice", default="serena")
    ap.add_argument("--voices", action="store_true", help="IG's realistic caller (persona voice + clones, surroundings, backchannels) "
                    "and a steady assistant voice; needs the TTS (IG_TTS_URL) and clone (IG_CLONE_URL) servers")
    ap.add_argument("--agent-voice", default="aiden")
    ap.add_argument("--speech-rate", type=float, default=1.0, help="say every line this much faster (pitch kept), caller and assistant")
    ap.add_argument("--recheck-ms", type=int, help="also check the machine this often while nobody acts (simulated ms)")
    ap.add_argument("--stream", action="store_true", help="take the screen at the agent's rate for the whole call (not only around activity)")
    ap.add_argument("--check-ms", type=int, help="check the machine at most this often (simulated ms); default: after every action")
    ap.add_argument("--narrate", action="store_true", help="say the words that come with tool calls too (default: only what is for the caller)")
    ap.add_argument("--max-frames", type=int, default=6, help="frames per agent call (the stream since its last call)")
    ap.add_argument("--native", action="store_true", help="the VLM server parses tool calls itself")
    ap.add_argument("--vlm-responses", action="store_true", help="the agent on OpenAI's Responses API (IG_VLM_URL=https://api.openai.com/v1, "
                    "IG_VLM_MODEL e.g. gpt-6-astra; key in $OPENAI_API_KEY)")
    ap.add_argument("--vlm-effort", default="low", help="its reasoning effort (with --vlm-responses)")
    ap.add_argument("--max-agent-calls", type=int, help="stop calling the agent's model after this many requests in a run (a cost cap)")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--clock", choices=("eval", "data", "free"), default="eval")
    ap.add_argument("--fps", type=float, help="the agent sees the screen at this rate (AgentSpec.video); default: each change")
    ap.add_argument("--refresh-ms", type=int, help="take the screen this often while nobody acts (default: 1000/fps with --fps)")
    ap.add_argument("--notify", action="store_true", help="events on the screen: an advert, then a code the caller waits for")
    ap.add_argument("--llm-ms", type=int, default=800)
    ap.add_argument("--look-ms", type=int, default=1000)
    ap.add_argument("--action-ms", type=lambda x: x if x == "measured" else int(x), default=600,
                    help="simulated time per action on the data / free clocks; 'measured': as long as it took on the machine")
    ap.add_argument("--max-rounds", type=int, default=40)
    ap.add_argument("--max-s", type=int, default=240)
    args = ap.parse_args()
    kw = dict(x.split("=", 1) for x in args.kw)
    if args.url:
        kw["url"] = args.url
    env_ = cua.get(args.env, **kw)
    llm = OpenAIChat(LLM_URL, LLM_MODEL, max_tokens=150, temperature=0.7)
    vlm = (ToolChat(VLM_URL, VLM_MODEL, native=True, responses=True, effort=args.vlm_effort, cache=True,  # e.g. gpt-6.1-terra
                    max_calls=args.max_agent_calls) if args.vlm_responses
           else ToolChat(VLM_URL, VLM_MODEL, native=args.native, max_tokens=500, temperature=0))
    tts = OpenAISpeech(TTS_URL, TTS_MODEL, sr=SR) if args.tts or args.voices else None
    media = MediaStore(args.out) if args.out else None
    eps, notes = [], {}
    for tid in args.ids.split(","):
        for cue in args.cues.split(","):
            for seed in (int(s) for s in args.seeds.split(",")):
                try:
                    task, res, ep = await run(env_, tid, cue, seed, args, llm, vlm, tts, media)
                except ValueError as e:  # this task cannot take this cue
                    print(f"-- {tid} {cue}: {e}")
                    continue
                except Exception as e:  # noqa: BLE001 — one broken call (a server error) does not lose the batch
                    print(f"!! {tid} {cue} seed {seed}: {type(e).__name__}: {str(e)[:500]}")
                    continue
                eid = ep["meta"]["episode_id"]
                eps.append(ep)
                notes[eid] = note(res)
                print(f"\n== {eid}: {notes[eid]}")
                for t in ep["turns"]:
                    if t["text"]:
                        print(f"   {t['start_time'] / 1000:6.1f}s {t['role']:5s} {t['text']}")
                for r in ep["meta"]["agent_rounds"]:
                    print(f"   {r['t'] / 1000:6.1f}s [{r['kind']}] {r['said']!r} {r['calls']}")
    if args.out:
        from interaction_gym.viewer import export_run
        save(eps, args.out / "episodes.jsonl")
        (args.out / "notes.json").write_text(json.dumps(notes, indent=1))
        export_run(eps, args.out, notes=notes, title=f"CUA calls on {env_.name}")
        print("\nrun:", args.out / "index.html")
    print("agent model usage:", json.dumps(getattr(vlm, "usage", {})), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
