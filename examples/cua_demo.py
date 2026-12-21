"""Any CUA environment as a duplex call (``interaction_gym.cua``): the caller asks for a benchmark task by voice and
watches the shared screen; a vision LLM operates the machine and talks. The adapter is named, so the same script runs
the toy phone, AndroidWorld, OSWorld or any adapter served by ``cua.remote``.

This is the bundle ``cua_live`` (``ig run cua_live``) with its options as flags: every part is a plugin row — the
caller ``role/cua_caller``, the assistant ``agent/screen_tool``, the machine ``tool/cua`` in ``node/tool_world``,
the scoring ``scorer/cua`` — so a flag only sets a row's config (``--dump-config`` prints them).

    python examples/cua_demo.py --env toy --ids message,alarm --cues none,misspoke
    # an adapter in its own environment (see cua/adapters/androidworld.py, osworld.py):
    python examples/cua_demo.py --env remote --url http://127.0.0.1:8030 --ids ContactsAddContact --cues none,misspoke,withheld
    python examples/cua_demo.py ... --tts --out runs/cua_aw          # voices, and a browsable run
    python examples/cua_demo.py ... --voices --fps 1 --clock data --out runs/cua_aw   # IG's realistic caller (persona voice,
    # clones, surroundings, backchannels), a steady assistant voice, the screen streamed at 1 frame/s
    python examples/cua_demo.py ... --url http://127.0.0.1:8031,http://127.0.0.1:8032   # two machines: two calls at once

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
import json
import sys

from interaction_gym.envvars import getenv
from interaction_gym.plugins.cli import main as ig


def settings(a) -> list[str]:
    """The flags as ``--set row.key=value`` on bundle ``cua_live``."""
    s: dict[str, object] = {}
    urls = a.url.split(",") if a.url else []
    env_kw = {**dict(x.split("=", 1) for x in a.kw), **({"url": urls[0]} if urls else {})}
    ids = [i.split("+") if "+" in i else i for i in a.ids.split(",")]
    s.update({"tasks.env": a.env, "tasks.env_kw": env_kw, "tasks.ids": ids, "tasks.cues": a.cues.split(","), "tasks.notify": a.notify,
              "tasks.caller": a.voices,
              "machine.env": a.env, "machine.env_kw": env_kw, "machine.urls": urls if len(urls) > 1 else None,
              "machine.clock": "free" if a.clock == "free" else "lockstep", "machine.check_ms": a.check_ms, "machine.recheck_ms": a.recheck_ms,
              "driver.concurrency": max(1, len(urls))})
    real = a.clock == "eval"
    s.update({"tools.latency_ms": "measured" if real else a.action_ms, "tools.quiet_ms": None if a.stream else 15_000,
              "tools.refresh_ms": a.refresh_ms or (round(1000 / a.fps) if a.fps else None)})
    s.update({"controlled.video": "user.screen" if a.fps else None, "controlled.fps": a.fps,
              "controlled.obs": ["user.speech", "tool.result"] if a.fps else ["user.speech", "user.screen", "tool.result"]})
    s.update({"env.max_ms": a.max_s * 1000, "env.max_wall_s": a.max_wall_s, "driver.retries": a.retries})
    import signal

    from interaction_gym.core import wrap_up_on
    wrap_up_on(signal.SIGUSR1)  # (sbatch --signal=B:USR1@600, forwarded: the calls end and are saved before the limit)
    # the assistant
    s.update({"agent_llm.native": a.native or a.vlm_responses, "agent_llm.responses": a.vlm_responses,
              "agent_llm.effort": a.vlm_effort if a.vlm_responses else None, "agent_llm.cache": a.vlm_responses,
              "agent_llm.upload": a.vlm_responses and a.memory_s > 0, "agent_llm.max_calls": a.max_agent_calls, "agent_llm.model": getenv("IG_VLM_MODEL", getenv("IG_LLM_MODEL", "Qwen3.8-27B")),
              "agent_llm.base_url": getenv("IG_VLM_URL", getenv("IG_LLM_URL", "http://localhost:8000/v1"))})
    if not a.vlm_responses:  # (--vlm-params: a model's own recommended sampling, e.g. a thinking model's)
        s["agent_llm.defaults"] = json.loads(a.vlm_params) if a.vlm_params else {"max_tokens": 500, "temperature": 0}
    voiced = a.tts or a.voices
    s.update({"agent.llm_ms": "measured" if real else a.llm_ms, "agent.look_ms": a.look_ms, "agent.max_rounds": a.max_rounds,
              "agent.max_frames": a.max_frames, "agent.memory_ms": round(a.memory_s * 1000) if a.memory_s > 0 else None,
              "agent.step_ms": round(a.memory_step_s * 1000), "agent.memory_frames": a.memory_frames, "agent.narrate": a.narrate, "agent.early": a.early, "agent.asr_like": a.asr_like,
              "agent.hold_unfinished": a.hold_unfinished, "agent.voice": a.agent_voice, "agent.steady": a.voices,
              "agent.endpoint_ms": [float(x) for x in a.endpoint_ms.split(",")] if a.endpoint_ms else None,
              "agent.tts": "fast_tts" if voiced else None, "fast_tts.rate": a.speech_rate})
    # the caller
    s.update({"user_llm.defaults": {"temperature": 0.7, "max_tokens": 2000, **({"reasoning_effort": a.user_effort} if a.user_effort else {})}
              if a.user_effort else {"temperature": 0.7, "max_tokens": 150},
              "user.see": a.user_see, "user.spoken_first": a.spoken_first, "user.eyes": a.eyes, "user.look_ms": a.look_every_ms,
              "user.look_llm": "look_llm" if a.look_memory_s > 0 else None, "user.look_memory_ms": round(a.look_memory_s * 1000),
              "user.look_step_ms": round(a.look_step_s * 1000), "user.turns": a.caller_turns, "user.tick_ms": a.look_every_ms, "machine.live_check": a.eyes == "check", "user.voice_packs": a.voice_packs,
              "user.plan": {k: float(v) for k, v in (x.split("=") for x in a.ask_plan.split(","))} if a.ask_plan else None,
              "user.bye_ms": round(a.bye_end_s * 1000) if a.bye_end_s is not None else None,
              "user.quiet_ms": round(a.idle_end_s * 1000) if a.idle_end_s else None})
    if a.voices:  # IG's caller: a persona's preset voice for the first turn, every later turn cloned from it, a content-aware
        # reply gap, the persona's surroundings and events, backchannels decided by the LLM
        s.update({"user.voice": {"tts": "caller_tts", "clone": "caller_clone"}, "caller_tts.rate": a.caller_rate, "caller_clone.rate": a.caller_rate, "user.timing": {"response_delay": True, "nudge_after_ms": 15000},
                  "user.behaviors": "persona" if a.noise_per_min is None and a.aside_per_min is None
                  else {"noise_per_min": a.noise_per_min or 0.0, "aside_per_min": a.aside_per_min or 0.0},
                  "user.listener_params": {"temperature": 0.0, "max_tokens": 1000} if a.user_effort else None,
                  "listener_llm.defaults": {"reasoning_effort": a.user_effort} if a.user_effort else {}})
    else:
        s.update({"user.voice": {"tts": "tts", "voice": a.caller_voice} if a.tts else {}, "user.listener": None, "user.behaviors": None,
                  "user.soundscape": None, "user.timing": {"respond_after_ms": 600, "nudge_after_ms": 15000}})
    return [f"{k}={json.dumps(v)}" for k, v in s.items()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", default="toy")
    ap.add_argument("--url", help="for --env remote; several, comma-separated: one machine each, as many calls at once")
    ap.add_argument("--kw", nargs="*", default=[], help="adapter keyword arguments key=value")
    ap.add_argument("--ids", required=True, help="comma-separated task ids; a+b is one staged chain")
    ap.add_argument("--cues", default="none")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--tts", action="store_true")
    ap.add_argument("--caller-voice", default="serena")
    ap.add_argument("--voices", action="store_true", help="IG's realistic caller (persona voice + clones, surroundings, backchannels) "
                    "and a steady assistant voice (IG_TTS_*, IG_CLONE_*)")
    ap.add_argument("--agent-voice", default="aiden")
    ap.add_argument("--caller-rate", type=float, default=1.0, help="the caller alone this much faster again, its first turn and "
                    "every cloned turn (on top of --speech-rate for the first; clones are not touched by --speech-rate)")
    ap.add_argument("--speech-rate", type=float, default=1.0, help="say every line this much faster (pitch kept), caller and assistant")
    ap.add_argument("--early", action="store_true", help="semantic endpointing: act (tools only, silent) on a request while the user still talks")
    ap.add_argument("--endpoint-ms", help="the agent speaks only this long after the user stops: 'mean,sd[,min]' ms (normal), e.g. 500,150,150")
    ap.add_argument("--hold-unfinished", action="store_true", help="the assistant says nothing when the user paused mid-sentence")
    ap.add_argument("--asr-like", action="store_true", help="the agent hears the words as a streaming ASR gives them (lower case, no punctuation)")
    ap.add_argument("--bye-end-s", type=float, help="the caller hangs up this long after the last speech once they have said goodbye")
    ap.add_argument("--ask-plan", help="when each next staged request comes, e.g. after=0.5,over=0.25,working=0.25 (AppUser plan)")
    ap.add_argument("--spoken-first", action="store_true", help="the caller says the first request in their own spoken words (keeps every detail)")
    ap.add_argument("--idle-end-s", type=float, help="the caller hangs up when, every request asked, nobody has spoken or acted for this long")
    ap.add_argument("--eyes", choices=["screen", "check"], default="screen",
                    help="how the caller judges the work: from the screen and what it heard (screen; no checks during the call) or "
                         "from the checker's verdicts (check)")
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
    ap.add_argument("--memory-s", type=float, default=20, help="the agent's short-term memory: every frame kept this long, "
                    "then dropped --memory-step-s at a time (prompt caching); 0: only the frames since its last call (--max-frames)")
    ap.add_argument("--memory-step-s", type=float, default=10)
    ap.add_argument("--memory-frames", type=int, help="at most this many frames in the agent's memory (default: no cap; the window "
                    "holds at most fps x (memory + step) distinct frames, 150 at 5 fps, 20 s, 10 s; a smaller cap drops a whole "
                    "step when reached, so the agent forgets what it just did: 2026-12-20, Qwen4 3/4 at 20 vs 4/4 at 40)")
    ap.add_argument("--look-every-ms", type=int, default=1000, help="the caller's tick (or, with --caller-turns events, its looks at most this often)")
    ap.add_argument("--look-memory-s", type=float, default=10, help="the caller's looks remember this long (Responses API, cached); "
                    "0: each look alone on the caller's LLM")
    ap.add_argument("--look-step-s", type=float, default=5)
    ap.add_argument("--caller-turns", choices=("tick", "events"), default="tick", help="tick: the caller looks every "
                    "--look-every-ms and decides whether to speak (needs --look-memory-s > 0); events: it speaks when something happens")
    ap.add_argument("--native", action="store_true", help="the VLM server parses tool calls itself")
    ap.add_argument("--vlm-responses", action="store_true", help="the agent on OpenAI's Responses API (IG_VLM_URL=https://api.openai.com/v1, "
                    "a model that takes function tools only there)")
    ap.add_argument("--vlm-effort", default="low", help="its reasoning effort (with --vlm-responses)")
    ap.add_argument("--vlm-params", help='a local VLM\'s request fields as JSON (default {"max_tokens": 500, "temperature": 0}; '
                    'a thinking model wants room to think and its own sampling, e.g. {"max_tokens": 8000})')
    ap.add_argument("--max-agent-calls", type=int, help="stop calling the agent's model after this many requests in the run (a cost cap)")
    ap.add_argument("--max-wall-s", type=float, help="end a call after this much real time (scored and saved as it stands)")
    ap.add_argument("--retries", type=int, default=2, help="attempts per call (a server hiccup)")
    ap.add_argument("--out", default="runs/cua")
    ap.add_argument("--clock", choices=("eval", "data", "free"), default="eval")
    ap.add_argument("--fps", type=float, help="the agent sees the screen at this rate (AgentSpec.video); default: each change")
    ap.add_argument("--refresh-ms", type=int, help="take the screen this often while nobody acts (default: 1000/fps with --fps)")
    ap.add_argument("--notify", action="store_true", help="events on the screen: an advert, then a code the caller waits for")
    ap.add_argument("--llm-ms", type=int, default=800)
    ap.add_argument("--look-ms", type=int, default=1000)
    ap.add_argument("--action-ms", type=lambda x: x if x == "measured" else int(x), default=600,
                    help="simulated ms per action with --clock data/free ('measured': as long as it took on the machine)")
    ap.add_argument("--max-rounds", type=int, default=40)
    ap.add_argument("--max-s", type=int, default=240)
    ap.add_argument("--set", action="append", default=[], help="any other row.key=value of bundle cua_live")
    ap.add_argument("--dump-config", action="store_true")
    a = ap.parse_args(argv)
    sets = settings(a) + a.set
    cmd = ["run", "cua_live", "--out", a.out, "--seeds", a.seeds] + [x for v in sets for x in ("--set", v)]
    return ig(cmd + (["--dump-config"] if a.dump_config else []))


if __name__ == "__main__":
    sys.exit(main())
