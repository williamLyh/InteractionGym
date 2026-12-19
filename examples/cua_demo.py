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
from interaction_gym.tools import CALL, RESULT
from interaction_gym.traj import episode, save
from interaction_gym.soundscape import Soundscape
from interaction_gym.core import Chunk
from interaction_gym.user import PERSONA, Behaviors, LLMListener, ResponseDelay, TurnTaking, Voice
from interaction_gym.video import SCREEN

LLM_URL, LLM_MODEL = getenv("IG_LLM_URL", "http://localhost:8000/v1"), getenv("IG_LLM_MODEL", "Qwen3.8-27B")
VLM_URL, VLM_MODEL = getenv("IG_VLM_URL", LLM_URL), getenv("IG_VLM_MODEL", LLM_MODEL)
TTS_URL, TTS_MODEL = getenv("IG_TTS_URL", "http://localhost:8001/v1"), getenv("IG_TTS_MODEL", "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice")
CLONE_URL, CLONE_MODEL = getenv("IG_CLONE_URL", "http://localhost:8007/v1"), getenv("IG_CLONE_MODEL", "cosyvoice3")  # Fun-CosyVoice3
SR = 24000


def note(res: dict) -> str:
    s, w = res.get("slip"), res.get("withheld")
    what = (f"misspoke {s['intended']!r} as {s['done']!r}" if s else
            f"{len(res['asks']) + 1} requests · held back {w['value']!r} · changed {res['change']['old']!r} to {res['change']['new']!r} "
            + ("at " + ", ".join(f"{x['t'] / 1000:.1f} s (planned {x['planned_t'] / 1000:.1f} s{', cut in' if x['barge_in'] else ''})" for x in res["changes"])
               if res["changes"] else "never") if res["cue"] == "session" else
            f"held back {w['value']!r}" if w else
            f"{len(res['asks']) + 1} requests one at a time" if res["cue"] == "staged" else "asked as written")
    k = len(res["corrections"])
    if res.get("plans"):
        what += " (" + ", ".join(a.get("how", "own words") + (" · cut in" if a["barge_in"] else "") for a in res["asks"]) + ")"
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


SPOKEN_FIRST = ("Rewrite this request as the caller would actually say it at the start of a phone call to an assistant "
                "using their computer: casual and spoken, contractions, one or two short sentences, any natural opening "
                "(not always a greeting). Keep every name, number, file name, setting and value exactly as written; drop "
                "nothing the assistant needs. Reply with the words only.\n\nRequest: {text}")


def _keep(text: str) -> set[str]:
    """What a rewording must keep: numbers, quoted names, names in capitals or with _ . / %, mid-sentence."""
    import re
    quoted = {q.lower() for q in re.findall(r"[\"“'‘]([^\"”'’]{2,})[\"”'’]", text)}
    words = re.findall(r"[\w./%+:-]+", text)
    out = {w.lower() for k, w in enumerate(words) if re.search(r"\d|[_./%]", w) or (k and w[:1].isupper() and w.lower() not in ("i", "i'm"))}
    return {w.strip(".:") for w in out | quoted if w.strip(".:")}


async def spoken_first(task, llm) -> None:
    """The first request in the caller's own spoken words (LLM), when it keeps everything ``_keep`` finds (else as written)."""
    sc = task.scenario
    if sc.get("slip") or (sc.get("withheld") and sc.get("cue") != "session") or sc["first_turn"] != sc.get("first_turn_meant", sc["first_turn"]):
        return  # (a session's held-back value is in a later request's wording or a vague phrase the rewrite may say its own way)
    text = sc["first_turn"]
    want = _keep(text.removeprefix("Hi! "))
    for _ in range(2):
        try:
            new = (await llm.chat([{"role": "user", "content": SPOKEN_FIRST.format(text=text.removeprefix("Hi! "))}])).strip().strip('"')
        except Exception as e:  # (e.g. the reasoning used up max_tokens: the request is said as written)
            print(f"   spoken-first: {type(e).__name__}: {str(e)[:120]}")
            continue
        if new and all(w in new.lower() for w in want):
            sc["first_turn_written"], sc["first_turn"], sc["first_turn_meant"] = text, new, new
            return


async def run(env_, tid, cue, seed, args, llm, vlm, tts, media):
    task = cua.make_task(env_, tid.split("+") if "+" in tid else tid, cue, seed, notify=args.notify, caller=args.voices)
    if args.spoken_first:
        await spoken_first(task, llm)
    plan = None
    if args.ask_plan:  # when each next request comes, drawn per stage (AppUser plan)
        p = {k: float(v) for k, v in (x.split("=") for x in args.ask_plan.split(","))}
        plan = {**p, "over_ms": (400, 2500), "working_ms": (3000, 9000)}
    spec = (AgentSpec(chunk_ms=200, obs=("user.speech", SCREEN, RESULT["agent"]), sr=SR) if args.fps is None  # every change
            else AgentSpec(chunk_ms=200, obs=("user.speech", RESULT["agent"]), sr=SR, video=SCREEN, fps=args.fps))
    if args.voices:  # IG's caller: a persona's preset voice for the first turn, every later turn cloned from it (Fun-CosyVoice3),
        # a content-aware reply gap, the persona's surroundings and events, backchannels decided by the LLM
        clone = CloneWithFallback(OpenAISpeech(CLONE_URL, CLONE_MODEL, sr=SR), tts, task.scenario.get("voice", args.caller_voice))
        first = Tempo(tts, args.speech_rate) if args.speech_rate != 1 else tts  # (later turns are cloned from it: they keep its pace)
        if args.voice_packs:  # a real speaker's recording as the caller's voice (user.VoicePack): every turn cloned from it
            packs = json.loads(Path(args.voice_packs).read_text())
            gender = (task.scenario.get("profile") or {}).get("gender")
            fit = [p for p in packs if p.get("gender") == gender] or packs
            task.scenario["voice_pack"] = fit[sum(map(ord, task.id)) % len(fit)]
        behaviors = (PERSONA if args.noise_per_min is None and args.aside_per_min is None
                     else Behaviors(noise_per_min=args.noise_per_min or 0.0, aside_per_min=args.aside_per_min or 0.0))
        user = cua.CUACaller(cua.CUASource(llm, see=args.user_see), voice=Voice(first, clone=clone),
                             timing=TurnTaking(response_delay=ResponseDelay(), nudge_after_ms=15000),
                             behaviors=behaviors, listener=LLMListener(llm, params={"temperature": 0.0, "max_tokens": 1000} if args.user_effort else None), soundscape=Soundscape(bank=getenv("IG_SOUNDBANK", "synthetic")),
                             plan=plan)
    else:
        voice = Voice(tts, voice=args.caller_voice) if tts else Voice()
        user = cua.CUACaller(cua.CUASource(llm), voice=voice, timing=TurnTaking(respond_after_ms=600, nudge_after_ms=15000), plan=plan)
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
                            voice=args.agent_voice, keep_results=3, max_frames=args.max_frames, quiet=not args.narrate,
                            early=args.early, asr_like=args.asr_like, seed=seed, hold_unfinished=args.hold_unfinished,
                            endpoint_ms=tuple(float(x) for x in args.endpoint_ms.split(",")) if args.endpoint_ms else None)
    try:
        obs, done = await sim.reset(task, seed=0), False
        last, idle = 0, None  # the last time anyone spoke or the agent acted
        while not done:
            acts = await agent.act(sim.t, obs)
            if any(f.stream == CALL["agent"] or getattr(f.data, "text", None) or isinstance(getattr(f.data, "data", None), str) for f in acts):
                last = sim.t
            obs, _, done = await sim.step(acts)
            if any(isinstance(f.data, Chunk) and f.data.text.strip() for f in obs):
                last = sim.t
            co_ = sim.sim.states["user"].get("co") or {}
            waiting = any(not s.get("asked", True) for s in co_.get("steps", [])) and sim.t - last < 30_000  # (a request still to come)
            if args.idle_end_s and not done and not waiting and sim.t - last >= args.idle_end_s * 1000 and sim.t > args.idle_end_s * 1000:
                idle = sim.t  # both quiet this long: the call is over (done, or given up on)
                break
            if (args.bye_end_s is not None and not done and sim.sim.states["user"]["done"] and sim.t - last >= args.bye_end_s * 1000
                                               and (agent.speaking is None or sim.t >= agent.speaking.end)):
                idle = sim.t  # the caller has said goodbye and the agent has answered (or not): hung up
                break
        res = cua.evaluate(sim, task)
    finally:
        if sim.sim is not None:
            cua.CUABackend.close(cua.backend_state(sim))
    parts = {"as_meant": float(res["as_meant"]), "late_correction": float(res["late_correction"])}
    ep = episode(sim, task.id, media=media, agent=agent, verifier=cua.VERIFIER, reward={"total": float(res["success"]), "parts": parts},
                 meta={"coords": getattr(env_, "coords", "pixels"), "ended_idle_ms": idle, "benchmark": f"cua.{env_.name}.{tid}", "goal": task.scenario["steps"][0]["want"], "cua": res,
                       "agent_rounds": agent.trace})
    return task, res, ep


def _without(argv: list[str], names: tuple[str, ...]) -> list[str]:
    """``argv`` without these options and their values."""
    out, skip = [], False
    for x in argv:
        if skip:
            skip = False
        elif x in names:
            skip = True
        elif not x.startswith(tuple(f"{n}=" for n in names)):
            out.append(x)
    return out


async def fan_out(args, urls: list[str]) -> None:
    """The calls of ``--ids`` (each id with all its cues and seeds) in parallel, one per machine: each runs as this
    script in its own process on the next free URL, writing ``OUT/parts/NNN``; their output is printed whole as each
    ends, and the parts are merged into ``OUT`` (episodes, media, notes, the browsable run). A cap such as
    ``--max-agent-calls`` then holds per call."""
    import shutil
    import sys

    if not args.out:
        raise SystemExit("several --url need --out")
    base = _without(sys.argv[1:], ("--url", "--ids", "--out"))
    parts, free = args.out / "parts", asyncio.Queue()
    for u in urls:
        free.put_nowait(u)
    usage: dict[str, dict] = {"agent": {}, "caller": {}}

    async def one(n: int, tid: str) -> None:
        url = await free.get()
        try:
            print(f"-> [{n}] {tid} on {url}", flush=True)
            p = await asyncio.create_subprocess_exec(sys.executable, __file__, *base, "--url", url, "--ids", tid,
                                                     "--out", str(parts / f"{n:03d}"), stdout=asyncio.subprocess.PIPE,
                                                     stderr=asyncio.subprocess.STDOUT)
            text = (await p.communicate())[0].decode(errors="replace")
            for line in text.splitlines():
                for who in usage:
                    if line.startswith(f"{who} model usage: "):
                        for k, v in json.loads(line.split(": ", 1)[1]).items():
                            usage[who][k] = usage[who].get(k, 0) + v
            print(f"<- [{n}] {tid} (exit {p.returncode})\n{text}", flush=True)
        finally:
            free.put_nowait(url)

    await asyncio.gather(*(one(n, t) for n, t in enumerate(args.ids.split(","))))
    eps, notes = [], {}
    for part in sorted(parts.iterdir()):
        if (part / "episodes.jsonl").exists():
            eps += [json.loads(l) for l in (part / "episodes.jsonl").read_text().splitlines() if l.strip()]
            notes.update(json.loads((part / "notes.json").read_text()))
        if (part / "media").is_dir():
            shutil.copytree(part / "media", args.out / "media", dirs_exist_ok=True)
    from interaction_gym.viewer import export_run
    save(eps, args.out / "episodes.jsonl")
    (args.out / "notes.json").write_text(json.dumps(notes, indent=1))
    export_run(eps, args.out, notes=notes, title=f"CUA calls on {args.env} ({len(urls)} machines)")
    print(f"\nrun: {args.out / 'index.html'} ({len(eps)} calls)")
    print("agent model usage:", json.dumps(usage["agent"]), flush=True)
    print("caller model usage:", json.dumps(usage["caller"]), flush=True)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="toy")
    ap.add_argument("--url", help="for --env remote; several, comma-separated: one machine each, the calls run in parallel "
                    "(each in its own process on the next free machine; needs --out)")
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
    ap.add_argument("--early", action="store_true", help="semantic endpointing: act (tools only, silent) on a request while the user still talks")
    ap.add_argument("--endpoint-ms", help="the agent speaks only this long after the user stops: 'mean,sd[,min]' ms (normal), e.g. 500,150,150")
    ap.add_argument("--hold-unfinished", action="store_true", help="the assistant says nothing when the user paused mid-sentence")
    ap.add_argument("--asr-like", action="store_true", help="the agent hears the words as a streaming ASR gives them (lower case, no punctuation)")
    ap.add_argument("--bye-end-s", type=float, help="end the call this long after the last speech once the caller has said goodbye")
    ap.add_argument("--ask-plan", help="when each next staged request comes, e.g. after=0.5,over=0.25,working=0.25 (AppUser plan)")
    ap.add_argument("--spoken-first", action="store_true", help="the caller LLM rewords the first request in spoken style (keeps every detail)")
    ap.add_argument("--idle-end-s", type=float, help="end the call when neither side has spoken nor the agent acted for this long")
    ap.add_argument("--user-see", action="store_true", help="the caller's LLM gets the screen as an image each time it decides (a vision model)")
    ap.add_argument("--user-effort", help="the caller LLM's reasoning effort (an OpenAI reasoning model)")
    ap.add_argument("--voice-packs", help="JSON list of real-speaker voice packs ({id, gender, lang, ref: {audio, text}, license, source})")
    ap.add_argument("--noise-per-min", type=float, help="noise events per minute (default: the persona's surroundings)")
    ap.add_argument("--aside-per-min", type=float, help="times per minute someone nearby addresses the caller (default: the persona's)")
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
    if args.url and "," in args.url:
        return await fan_out(args, args.url.split(","))
    kw = dict(x.split("=", 1) for x in args.kw)
    if args.url:
        kw["url"] = args.url
    env_ = cua.get(args.env, **kw)
    llm = OpenAIChat(LLM_URL, LLM_MODEL, max_tokens=2000 if args.user_effort else 150, temperature=0.7, **({"reasoning_effort": args.user_effort} if args.user_effort else {}))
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
                    import traceback
                    print(f"!! {tid} {cue} seed {seed}: {type(e).__name__}: {str(e)[:500]}\n" + "".join(traceback.format_exc().splitlines(True)[-12:]))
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
    print("caller model usage:", json.dumps(getattr(llm, "usage", {})), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
