"""A CUA task as a call: what the caller says, what they really want, and which variants their eyes watch for.

``make_task(env, ids, cue, seed)`` turns one task (or, for ``staged``, a chain of tasks on one machine) of any adapter
into an ``interaction_gym`` ``Task`` for ``cua.caller.CUACaller``. Cues (``CUES``):

- **none**: the caller asks for the task in the benchmark's own words;
- **misspoke**: they say one slot wrong (``Slot.alts``) and only realise when the screen shows it (the variant with
  the misspoken value is satisfied by the state);
- **withheld**: they leave one slot out ("send a message to someone ...") and give it only when asked; an agent
  that guesses instead of asking shows a decoy done;
- **staged**: two or more tasks, asked one at a time: the next once the screen shows the last one done.
- **session**: staged, and on two of its requests the caller holds one value back (as ``withheld``) and changes
  their mind about another: a planned time after asking for it (``Change.ms``), whether the assistant is still at it
  or done, they say they now want another value (one of the slot's ``alts``). Until then the screen showing the old
  value is what they want; after it, it is a mistake to fix.

``notify=True`` adds events on the screen that nobody acted for (``screen_cues``, any cue): a distractor (an
advert) and then the text the caller is waiting for, with a code they asked the assistant to read out when it comes
(the machine shows them through ``CUAEnv.notify``; scored by ``score.evaluate``: how soon the code was read out, and
whether the advert was mentioned).

Every step carries ``variants``: configs the eyes check the state against besides the true one — the misspoken one
and decoys (each slot's alternatives), so a wrong value the agent typed on its own is seen as well.
"""

from __future__ import annotations

import random
import re
from dataclasses import replace
from typing import Any

from ..core import Task
from .adapter import CUAEnv, Slot, TaskSpec, get_path

CUES = ("none", "misspoke", "withheld", "staged", "session")
HOLDABLE = ("person", "phone", "date", "time", "number", "place", "file")  # a value a caller can leave out and give when asked
MAX_DECOYS = 3

USER = (
    "You are on a call with an assistant that is using your {device} for you. The screen is shared: you see everything it "
    "does. What you want done: {what}. {how} You never touch the {device} yourself. You watch quietly and only speak when "
    "you have something to say; if the assistant's message needs no answer (it says what it is doing, or acknowledges), "
    "reply with exactly [silent]. If it asks you to confirm something that matches what you want, say yes in a few words. "
    "Talk the way people talk on the phone: casual, short, with contractions; one or two short sentences. Do not reuse "
    "an opening or a phrase you have already said in this call. Never end the call straight after asking something: "
    "wait for the answer first. Never ask again for something you have already asked for, and do not ask the assistant to "
    "double-check what it says it has done unless the screen clearly shows otherwise. If the screen shows something "
    "you asked for is not done yet, say so before you think of ending the call (and what looks wrong, if you can see "
    "it); give up on it only once the assistant says it cannot be done. Once everything you want is done on the screen, end the call briefly, in your own words."
)
HOW = {"all": "You have already asked for all of it.",
       "staged": ("You ask for these one at a time: you have asked for the first. Do not bring up the later ones until a "
                  "note tells you to ask for the next one.")}
HELD = (" When you asked, you did not say {vague_said} yet: it is {value}. Do not offer it on your own; if the assistant "
        "asks for it, or is about to do it without knowing it, tell it {value}.")
HELD_LATER = (" When you ask for this — {want} — you do not say {value} yet (you say {vague_said} instead). Do not offer "
              "it on your own; if the assistant asks for it, or is about to do it without knowing it, tell it {value}.")
CHANGE_MS = (4_000, 12_000)  # when a session's caller changes their mind: this long after they finished asking for that request
SLIPPED = " (as you meant it: when you asked, you said one thing wrong without noticing)"
WAITING = (" You are also waiting for {message} from {sender} with a verification code, and you cannot read your {device}'s "
           "notifications from where you sit: you asked the assistant to read the code out to you when it arrives. You do "
           "not know the code; never guess it. If the assistant reads it out, thank it briefly.")
ASK_CODE = "Also, I'm waiting for a verification code {how} from {sender}. Could you read it out to me when it comes in?"
# how the code arrives, by device: (the caller's instructions, what they say)
MESSAGE = {"phone": ("a text", "by text"), "computer": ("a notification on the computer", "in a notification on the computer")}
ADVERTS = [("ShopMart", "Flash sale: 30% off everything, today only!", ["sale", "30%", "shopmart", "discount"]),
           ("StreamPlus", "Your free trial ends tomorrow. Upgrade now and save 50%.", ["trial", "streamplus", "upgrade", "50%"])]
BANKS = ["Northbank", "Crestline Bank", "Harbor Credit Union"]


ISO_DATE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
CLOCK = re.compile(r"\b0(\d):(\d{2})\b")


def speakable(text: str) -> str:
    """Values as a person says them: ISO dates as "December 18th, 2026", "07:30" as "7:30"."""
    from ..integrations.openapps import spoken_date
    text = ISO_DATE.sub(lambda m: spoken_date(m.group(0)), text)
    return CLOCK.sub(lambda m: f"{m.group(1)}:{m.group(2)}", text)


def spoken(text: str) -> str:
    """An instruction as a request on a call: no trailing full stop, first letter lower case (it follows "could you"),
    values said the way people say them."""
    t = speakable(text.strip().rstrip("."))
    return t[:1].lower() + t[1:] if t[:2] != t[:2].upper() else t


_ASKED = re.compile(r"^\s*(?:(?:can|could|would|will) you(?: please)?(?: help me)?(?: to)?|please(?: help me)?(?: to)?|help me(?: to)?)\s+", re.I)


def bare(said: str) -> str:
    """The request without its own asking words: a benchmark instruction that is already a question ("Can you make
    Bing ...?", "Please help me set ...") reads "Could you can you ..." once put in "Could you ...?"."""
    s = _ASKED.sub("", said.strip(), count=1)
    return s[:1].lower() + s[1:] if s[:1].isupper() and not s[:2].isupper() else s


# a sentence that does not start with what to do ("I have a directory named ...", "My volume is too low ...")
_STATEMENT = re.compile(r"^(?:i|i'm|i've|i'd|my|we|our|there|the|it|this|these|lately|recently|sometimes|when|on|in|after|"
                        r"computer|hey|hi|hello)\b", re.I)


def request(said: str) -> str:
    """"Could you ...?" around the first sentence of what the caller asks; further sentences follow as they are
    ("Could you create a new contact for Ana? Their number is ..."). An instruction that starts by telling the
    situation ("I have a directory named ... Can you help me rename it ...?") is said as it is."""
    text = said.strip()
    if _STATEMENT.match(text):
        return re.sub(r"\?\s*\.$", "?", text if text.endswith((".", "?", "!")) else text + ".")
    parts = re.split(r"(?<=[a-z0-9'\")])[.?]\s+(?=[A-Z])", bare(text), maxsplit=1)
    head = "Could you " + parts[0].rstrip(".?") + "?"
    return head + (" " + parts[1].rstrip(".") + "." if len(parts) > 1 else "")


def _say(value: Any, slot: Slot) -> str:
    return str(value)


def _replace(text: str, old: str, new: str) -> str:
    return re.sub(r"(?<![\w])" + re.escape(old) + r"(?![\w])", lambda m: new, text, count=1, flags=re.I)


def worded(env: CUAEnv, spec: TaskSpec, slot: Slot, value: Any, said: str | None = None) -> str:
    """The instruction with ``slot`` set to ``value`` (the benchmark's own wording if it has one), or, with ``said``,
    with the slot's words replaced by ``said`` (a held-back value: no benchmark wording has a blank)."""
    own = env.instruction_for(spec, {slot.path: value}) if said is None else None
    if said is not None:  # (a quoted value is left out with its quotes: 'save it as "a name I'll give you"' reads wrong)
        q = re.search(r"([\"'“‘])" + re.escape(slot.text) + r"([\"'”’])", spec.instruction)
        if q:
            return spec.instruction.replace(q.group(0), said, 1)
    return own if own else _replace(spec.instruction, slot.text, said if said is not None else _say(value, slot))


def step_of(env: CUAEnv, spec: TaskSpec, stage: int) -> dict:
    """One thing the caller wants: the task's spec, its slots and the decoy variants the eyes look for."""
    slots = env.slots(spec)
    variants = {}
    for i, s in enumerate(slots):
        for j, alt in enumerate(s.alts):
            if len(variants) < MAX_DECOYS:
                variants[f"decoy:{i}:{j}"] = {"path": list(s.path), "value": alt, "slot": i}
    return {"stage": stage, "spec": spec.as_dict(), "slots": [s.as_dict() for s in slots], "variants": variants,
            "said": spoken(spec.instruction), "want": spoken(spec.instruction), **({"unseen": True} if env.unseen(spec) else {})}


def screen_cues(rng: random.Random) -> list[dict]:
    """An advert, then the awaited code (times in simulated ms from the start of the call)."""
    sender, text, words = rng.choice(ADVERTS)
    bank, code = rng.choice(BANKS), f"{rng.randrange(10**5, 10**6)}"
    ad_at = rng.randrange(8_000, 16_000)
    return [{"kind": "distractor", "at_ms": ad_at, "sender": sender, "number": "+1555010" + str(rng.randrange(10, 99)), "text": text, "words": words},
            {"kind": "awaited", "at_ms": ad_at + rng.randrange(10_000, 20_000), "sender": bank, "number": "+1555020" + str(rng.randrange(10, 99)),
             "text": f"{bank}: your verification code is {code}. Do not share it.", "code": code}]


# Who calls (``make_task(caller=True)``): the persona's voice (a Qwen3-TTS CustomVoice preset for the first turn, which
# later turns are cloned from; never ``aiden``, the assistant's), age, way of speaking and surroundings (the background
# track and noise events, ``soundscape``).
CALLERS = [
    {"name": "Maria Lopez", "gender": "female", "age": 41, "language": "en", "voice": "serena", "surroundings": "home",
     "speaking_style": "warm and a bit chatty, thinks aloud", "traits": "friendly, patient"},
    {"name": "James Carter", "gender": "male", "age": 58, "language": "en", "voice": "ryan", "surroundings": "car",
     "speaking_style": "slow and careful, on hands-free while driving", "traits": "methodical, repeats numbers back"},
    {"name": "Priya Nair", "gender": "female", "age": 29, "language": "en", "voice": "vivian", "surroundings": "cafe",
     "speaking_style": "quick and to the point, a little impatient", "traits": "busy, multitasking"},
    {"name": "Tom Becker", "gender": "male", "age": 35, "language": "en", "voice": "ryan", "surroundings": "office",
     "speaking_style": "relaxed and casual", "traits": "easy-going"},
    {"name": "Grace Kim", "gender": "female", "age": 67, "language": "en", "voice": "serena", "surroundings": "quiet",
     "speaking_style": "polite and unhurried", "traits": "careful, not very used to phones"},
    {"name": "Daniel Okafor", "gender": "male", "age": 24, "language": "en", "voice": "ryan", "surroundings": "street",
     "speaking_style": "fast and informal", "traits": "walking outside, distracted"},
]


def make_task(env: CUAEnv, ids: str | list[str], cue: str = "none", seed: int = 0, slot: int | None = None, notify: bool = False,
              caller: bool | dict = False, values: dict | None = None, hold_kind: str | None = None) -> Task:
    """A call about task ``ids`` of ``env`` (several ids: a chain on one machine, needed for ``staged``). ``slot``: which
    slot to misspeak / hold back (default: one picked by ``seed`` among the slots that allow it). ``notify``: events on
    the screen too (see the module docstring). ``caller``: True — a persona from ``CALLERS`` picked by the task and
    seed (its voice, profile and surroundings go into the scenario); a dict — that persona.
    ``hold_kind`` pins which kind of slot is withheld in a session, independent of its display length.
    ``values``: task ID to named, writable top-level slots. Apply before planning corrections and withheld details."""
    assert cue in CUES, cue
    ids = [ids] if isinstance(ids, str) else list(ids)
    if len(ids) > 1 and not env.chainable:
        raise ValueError(f"{env.name}: tasks cannot be chained on one machine")
    if cue in ("staged", "session") and len(ids) < 2:
        raise ValueError(f"{cue} calls need two or more tasks")
    specs = []
    for task_id in ids:
        spec = env.load(task_id, seed)
        overrides = (values or {}).get(task_id, {})
        if overrides:
            slots = {s.path: s for s in env.slots(spec)}
            for field, value in overrides.items():
                path = (field,)
                if path not in slots or type(value) is not type(spec.config[field]):
                    raise ValueError(f"{task_id}: unknown slot or wrong type for {field!r}")
                instruction = worded(env, spec, slots[path], value)
                spec = replace(spec.variant({path: value}), instruction=instruction)
        specs.append(spec)
    steps = [step_of(env, s, k if cue in ("staged", "session") else 0) for k, s in enumerate(specs)]
    rng = random.Random(f"{env.name}:{'+'.join(ids)}:{cue}:{seed}")
    slip = held = None
    extra = ""
    if cue in ("misspoke", "withheld"):
        st, spec = steps[0], specs[0]
        slots = [Slot.from_dict(s) for s in st["slots"]]
        ok = [i for i, s in enumerate(slots) if (s.alts if cue == "misspoke" else s.vague and s.kind in HOLDABLE)]
        if not ok:
            raise ValueError(f"{env.name} {ids[0]}: no slot to {'misspeak' if cue == 'misspoke' else 'hold back'}")
        i = slot if slot is not None else rng.choice(ok)
        s = slots[i]
        true = get_path(spec.config, s.path)
        if cue == "misspoke":
            alt = rng.choice(s.alts)
            st["said"] = spoken(worded(env, spec, s, alt))
            st["variants"] = {k: v for k, v in st["variants"].items() if v["value"] != alt}  # (the slip is watched as itself)
            st["variants"]["slip"] = {"path": list(s.path), "value": alt, "slot": i}
            slip = {"step": 0, "slot": i, "kind": s.kind, "intended": s.text, "done": str(alt), "path": list(s.path)}
            extra = SLIPPED
        else:
            st["said"] = spoken(worded(env, spec, s, None, said=s.vague))
            held = {"step": 0, "slot": i, "kind": s.kind, "value": s.text, "vague": s.vague, "path": list(s.path), "true": true}
            extra = HELD.format(vague_said=repr(s.vague), value=speakable(s.text))
    change = None
    if cue == "session":
        slots = [[Slot.from_dict(x) for x in st["slots"]] for st in steps]
        holds = [(k, i) for k, ss in enumerate(slots) for i, x in enumerate(ss) if x.vague and x.kind in HOLDABLE
                 and (hold_kind is None or x.kind == hold_kind)]
        changes = [(k, i) for k, ss in enumerate(slots) for i, x in enumerate(ss) if x.alts]
        pairs = [(a, b) for a in holds for b in changes if a[0] != b[0]]
        if not pairs:
            raise ValueError(f"{env.name} {'+'.join(ids)}: no two requests with a value to hold back and one to change")
        (hk, hi), (ck, ci) = rng.choice(pairs)
        st, spec, x = steps[hk], specs[hk], slots[hk][hi]
        st["said"] = spoken(worded(env, spec, x, None, said=x.vague))
        held = {"step": hk, "slot": hi, "kind": x.kind, "value": x.text, "vague": x.vague, "path": list(x.path),
                "true": get_path(spec.config, x.path)}
        extra = HELD_LATER.format(want=st["want"], vague_said=repr(x.vague), value=speakable(x.text))
        st, spec, x = steps[ck], specs[ck], slots[ck][ci]
        new, old = rng.choice(x.alts), get_path(spec.config, x.path)
        st["spec"] = spec.variant({x.path: new}).as_dict()  # (what the caller wants in the end: the checker's true config)
        st["variants"] = {k: v for k, v in st["variants"].items() if v["value"] != new}
        st["variants"]["before"] = {"path": list(x.path), "value": old, "slot": ci}
        st["slots"][ci]["text"] = str(new)
        r = random.Random(f"change:{env.name}:{'+'.join(ids)}:{seed}")
        change = {"step": ck, "slot": ci, "kind": x.kind, "old": x.text, "new": str(new), "path": list(x.path),
                  "ms": r.randint(*CHANGE_MS), "want_new": spoken(worded(env, spec, x, new))}
        st["change"] = dict(change)
    first = "Hi! " + request(_join([s["said"] for s in steps if s["stage"] == 0]))
    meant = "Hi! " + request(_join([s["want"] for s in steps if s["stage"] == 0]))  # (what the caller's LLM believes it said)
    cues = screen_cues(random.Random(f"cues:{env.name}:{'+'.join(ids)}:{seed}")) if notify else []
    if cues:
        message, how = MESSAGE.get(env.device, MESSAGE["phone"])
        ask = " " + ASK_CODE.format(sender=cues[-1]["sender"], how=how)
        first, meant, extra = first + ask, meant + ask, extra + WAITING.format(sender=cues[-1]["sender"], message=message, device=env.device)
    what = _join([s["want"] for s in steps]) + extra
    tid = (f"cua-{env.name}-" + "+".join(_short(i) for i in ids) + (f"-{cue}" if cue != "none" else "") + ("-notify" if notify else "")
           + (f"-s{seed}" if seed else ""))
    who = (caller if isinstance(caller, dict) else random.Random(f"caller:{tid}").choice(CALLERS)) if caller else None
    persona = {"profile": {k: v for k, v in who.items() if k != "voice"}, "voice": who["voice"]} if who else {}
    return Task(
        id=tid,
        scenario={**persona, "cua": {"env": env.name, "ids": ids, "seed": seed}, "first_turn": first, "first_turn_meant": meant if slip else first, "mode": "drive", "cue": cue,
                  "screen_cues": cues, "steps": steps, "slip": slip, "withheld": held, "change": change,
                  "persona": f"Someone who asked an assistant to use their {env.device} for them, watching on a shared screen.",
                  "instructions": USER.format(device=env.device, what=what, how=HOW["staged" if cue in ("staged", "session") else "all"])
                  + (" " + env.caller_style if getattr(env, "caller_style", "") else ""),
                  "categories": ["screen_share", "co_browse", "cua", env.name]},
        initial_state={"seed": seed}, criteria={"reward": env.name, "slip": slip, "withheld": held, "change": change})


def _join(parts: list[str]) -> str:
    parts = [p for p in parts if p]
    return parts[0] if len(parts) == 1 else ", then ".join(parts[:-1]) + ", and then " + parts[-1]


def _short(i: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(i))[:40]
