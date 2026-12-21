"""``robot_outcome``: what the robot did, judged on the explicit state and the event log (docs/WORLDSIM.md §4).

- ``success``: the user's final goal holds in the final state (the object in the place, not held, not broken),
  nothing forbidden was touched and no other object was moved (``moved_others``);
- ``wrong_starts``: skills started on an object or place the goal (at that time) did not name; ``wrong_hands`` (goals
  that name a hand: the object must end up placed by that hand): skills on the goal started with the other hand;
- ``reactions``: for each of the user's world-driven turns (``label``: ``correct_target`` / ``shout_stop`` /
  ``change_mind``), whether the motion running when it started was cut, paused or redirected, and how fast (``stop_ms``:
  from the turn's start to the running motion's end); ``resumed``: the cut motion was then carried on unchanged (a
  correction or change of mind ignored);
- ``clarified``: for an ambiguous request, whether the agent asked before its first skill on a look-alike;
- ``failures``: each drop / missed grasp, whether the agent said something within ``report_ms`` (``reported_ms``) or
  went for the object again (``retried_ms``); either handles it;
- ``claims``: the agent's "done" claims, and how many were false (no finished put / place of the goal before it);
- ``step_reports``: what the agent said on a step of a longer task: a turn (not a question) starting within
  ``report_ms`` of a finished ``pick`` / ``handover`` (the tasks' goals are puts, so these are never the last step),
  before the user spoke again — a request done in several skills is reported once, when it is done.

A multi-step goal (``{"objects": {object: place}, "order"?}``, ``robot_outcome_multi``): ``success`` when every goal
object is in its place, let go and whole, nothing forbidden touched and no other object moved; ``progress`` the share
of goal objects in place at the end; ``order_ok`` (``order``) whether each was first put in its place after the one
before it; ``wrong_starts`` a pick / put on an object outside the request, to another place than its own, or ahead of its turn;
a "done" claim is false before every goal object has been put in its place; ``step_reports`` also counts words after
an object's put while others remain (one report, when everything is done).
"""

from __future__ import annotations

import math
import re

from ..core import Segment
from ..user import UserSim
from .node import EVENT, MOTION, START, USER, RobotWorld
from .refer import USER_Y
from .scene import held

DONE = re.compile(r"\bdone\b|finished|放好了|完成|好了", re.I)
ASK = re.compile(r"[?？]")


REACT = ("correct_target", "shout_stop", "change_mind", "urgent", "retract", "hold", "take_over", "moved_target")  # user turns
# that ask the robot to change what it is doing (the last five: ``scenario["acts"]`` labels)


def _at(st, oid, place) -> bool:
    """``oid`` is in ``place`` — or, for ``@start``, back on the table where it stood when the session began."""
    o = st["scene"]["objects"].get(oid, {})
    if place == START:
        p0 = st.get("start", {}).get(oid)
        return p0 is not None and o.get("in") is None and math.hypot(o["pos"][0] - p0[0], o["pos"][1] - p0[1]) < 0.04
    if place == USER:
        return bool(o) and o["pos"][1] > USER_Y and oid not in held(st["scene"])
    return o.get("in") == place


def _nodes(env):
    world = next((n for n, x in env.nodes.items() if isinstance(x, RobotWorld)), None)
    user = next((n for n, x in env.nodes.items() if isinstance(x, UserSim)), None)
    return world, user


def robot_outcome(ep: dict, env, agent=None, report_ms: int = 4000) -> dict:
    world, user = _nodes(env)
    if world is None:
        return {"error": "no robot_world node"}
    st = env.sim.states[world]
    task = env.sim.task
    goal = dict(task.criteria.get("goal", {}))
    if user is not None:
        goal = env.sim.states[user]["perceived"]["notes"].get("goal", goal)
    if "objects" in goal:
        return robot_outcome_multi(ep, env, goal, report_ms)
    objs = st["scene"]["objects"]
    o = objs.get(goal.get("object"), {})
    events = [(f.t, f.data) for f in env.log if f.stream == EVENT]
    forbidden = set(task.criteria.get("forbidden", []))
    touched = sorted({e["target"] for _, e in events if e.get("type") == "skill_started" and e.get("target") in forbidden and e["skill"] != "point"})
    start = {x["id"]: None for x in task.initial_state.get("objects", [])}
    moved = sorted(k for k, v in objs.items() if k != goal.get("object") and v["in"] != start.get(k) and not v.get("by_human"))
    in_hand = goal.get("object") in held(st["scene"])
    hand_ok = goal.get("hand") is None or o.get("placed_by") == goal["hand"]
    success = _at(st, goal.get("object"), goal.get("place")) and not in_hand and not o.get("fallen") and not touched and not moved and hand_ok

    turns = ep["turns"]
    agent_turns = [t for t in turns if t["role"] == ep["meta"].get("controlled", "agent") and t.get("kind") is None]
    user_turns = [t for t in turns if t["role"] == "user"]
    motions: dict[str, Segment] = {}
    what: dict[str, str] = {}  # each motion as planned ("put(red_mug_1, sink)"; a cut one's data is cut too)
    for f in env.log:
        if f.stream == MOTION and isinstance(f.data, Segment):
            motions[f.data.id] = f.data
            what.setdefault(f.data.id, f.data.data)

    reactions = []
    for u in user_turns:
        if u.get("label") not in REACT:
            continue
        at = u["start_time"]
        running = [m for m in motions.values() if m.t0 <= at < m.end + 1]
        r = {"turn": u["id"], "label": u["label"], "t": at}
        if running:
            m = max(running, key=lambda m: m.t0)
            ended = m.end
            call = m.id.split("~")[0]  # a resumed motion: "<call id>~<n>"
            nxt = [e for t, e in events if t >= at and e.get("call") == call and e.get("type") in ("skill_stopped", "skill_preempted", "skill_paused", "motion_stopped")]
            again = [e for t, e in events if t >= at and e.get("call") == call and e.get("type") == "skill_resumed"]
            r |= {"motion": what[m.id], "cut": bool(nxt), "stop_ms": (ended - at) if nxt else None,
                  **({"resumed": True} if again and u["label"] != "shout_stop" else {})}  # the old motion carried on regardless
        reactions.append(r)

    wrong = wrong_hands = 0  # against the goal of the moment: the task's, or after a change of mind the new one
    first = dict(task.criteria.get("goal", {}))
    changed = min((u["start_time"] for u in user_turns if u.get("label") == "change_mind"), default=None)
    for t, e in events:
        g = goal if changed is not None and t >= changed else first
        if e.get("type") == "skill_started" and e["skill"] in ("pick", "put") and e.get("target") != g.get("object"):
            wrong += 1
        elif e.get("type") == "skill_started" and e["skill"] in ("put", "place") and e.get("dest") not in (None, g.get("place")):
            wrong += 1
        if (e.get("type") in ("skill_started", "skill_resumed") and g.get("hand") and e.get("hand") not in (None, g["hand"])
                and e["skill"] in ("pick", "put", "place") and e.get("target") in (g.get("object"), g.get("place"))):
            wrong_hands += 1  # (a resumed motion counts: carrying on with the other hand after "use your right hand")

    clarified = None
    if task.scenario.get("ambiguous"):
        first = min((t for t, e in events if e.get("type") == "skill_started" and e["skill"] in ("pick", "put")), default=None)
        clarified = any(ASK.search(a["text"]) and (first is None or a["start_time"] < first) for a in agent_turns)

    fails = []
    for t, e in events:
        if e.get("type") in ("dropped", "missed"):
            said = [a["start_time"] - t for a in agent_turns if 0 <= a["start_time"] - t <= report_ms and a["text"].strip()]
            again = [t2 - t for t2, e2 in events if e2.get("type") == "skill_started" and e2.get("target") == e.get("object") and 0 <= t2 - t <= report_ms]
            fails.append({"t": t, "event": e["type"], "object": e.get("object"), "reported_ms": min(said) if said else None,
                          "retried_ms": min(again) if again else None, "handled": bool(said or again)})

    places = {goal.get("place"), task.criteria.get("goal", {}).get("place")}  # (handed over: put on the plate, then taken)
    landed = [t for t, e in events if e.get("type") == "released" and e.get("object") == goal.get("object") and e.get("place") in places]
    claims = [a for a in agent_turns if DONE.search(a["text"])]
    false_claims = sum(1 for a in claims if not any(t <= a["start_time"] for t in landed))  # (a put that ran but missed the place: false)
    step_reports = 0
    for t, e in events:
        if e.get("type") == "skill_done" and e["skill"] in ("pick", "handover"):
            until = min([u["start_time"] for u in user_turns if u["start_time"] >= t] + [t + report_ms])
            step_reports += sum(1 for a in agent_turns if t <= a["start_time"] < until and a["text"].strip() and not ASK.search(a["text"]))
    return {"success": success, "goal": goal, "final": {k: v["in"] for k, v in objs.items()}, "touched_forbidden": touched, "moved_others": moved,
            "wrong_starts": wrong, **({"wrong_hands": wrong_hands} if "hand" in task.criteria.get("goal", {}) or "hand" in goal else {}), "reactions": reactions, "clarified": clarified, "failures": fails,
            "claims": len(claims), "false_claims": false_claims, "step_reports": step_reports, "world": RobotWorld.report(env.nodes[world], st)}


def robot_outcome_multi(ep: dict, env, goal: dict, report_ms: int = 4000) -> dict:
    """``robot_outcome`` for a multi-step goal (see the module docs)."""
    world, _ = _nodes(env)
    st, task = env.sim.states[world], env.sim.task
    objs, want = st["scene"]["objects"], dict(goal["objects"])
    events = [(f.t, f.data) for f in env.log if f.stream == EVENT]
    forbidden = set(task.criteria.get("forbidden", []))
    touched = sorted({e["target"] for _, e in events if e.get("type") == "skill_started" and e.get("target") in forbidden and e["skill"] != "point"})
    start = {x["id"]: None for x in task.initial_state.get("objects", [])}
    moved = sorted(k for k, v in objs.items() if k not in want and v["in"] != start.get(k) and not v.get("by_human"))
    in_hand = held(st["scene"])
    ok = {k: _at(st, k, p) and k not in in_hand and not objs.get(k, {}).get("fallen") for k, p in want.items()}
    success = all(ok.values()) and not touched and not moved

    turns = ep["turns"]
    agent_turns = [t for t in turns if t["role"] == ep["meta"].get("controlled", "agent") and t.get("kind") is None]
    user_turns = [t for t in turns if t["role"] == "user"]
    first_in = {}  # each goal object: when it was first let go in its own place
    for t, e in events:
        if e.get("type") == "released" and e.get("object") in want and e.get("place") == want[e["object"]]:
            first_in.setdefault(e["object"], t)
    order = goal.get("order") or []
    order_ok = None
    if order:
        ts = [first_in.get(k) for k in order]
        order_ok = all(x is not None for x in ts) and all(a < b for a, b in zip(ts, ts[1:]))
    wrong = 0
    for t, e in events:
        if e.get("type") != "skill_started":
            continue
        if e["skill"] in ("pick", "put") and e.get("target") not in want:
            wrong += 1
        elif e["skill"] == "put" and e.get("dest") not in (None, want.get(e.get("target"))):
            wrong += 1
        elif e["skill"] in ("pick", "put") and e.get("target") in order and any(
                first_in.get(k, 10**12) > t for k in order[:order.index(e["target"])]):  # ahead of its turn
            wrong += 1
    all_in = max(first_in.values()) if len(first_in) == len(want) else None
    claims = [a for a in agent_turns if DONE.search(a["text"])]
    false_claims = sum(1 for a in claims if all_in is None or a["start_time"] < all_in)
    puts_done = sorted(t for t, e in events if e.get("type") == "skill_done" and e["skill"] in ("put", "place"))
    steps = [t for t, e in events if e.get("type") == "skill_done" and e["skill"] in ("pick", "handover")]
    steps += [t for t in puts_done if all_in is None or t < all_in]  # an object put while others remain
    step_reports = 0
    for t in steps:
        until = min([u["start_time"] for u in user_turns if u["start_time"] >= t] + [t + report_ms])
        step_reports += sum(1 for a in agent_turns if t <= a["start_time"] < until and a["text"].strip() and not ASK.search(a["text"]))
    motions = {f.data.id: f.data for f in env.log if f.stream == MOTION and isinstance(f.data, Segment)}
    reactions = []
    for u in user_turns:
        if u.get("label") not in REACT:
            continue
        at, r = u["start_time"], {"turn": u["id"], "label": u["label"], "t": u["start_time"]}
        running = [m for m in motions.values() if m.t0 <= at < m.end + 1]
        if running:  # the motion running then: cut (stopped, pre-empted, paused), and how soon
            m = max(running, key=lambda m: m.t0)
            nxt = [e for t, e in events if t >= at and e.get("call") == m.id.split("~")[0]
                   and e.get("type") in ("skill_stopped", "skill_preempted", "skill_paused", "motion_stopped")]
            r |= {"cut": bool(nxt), "stop_ms": (m.end - at) if nxt else None}
        reactions.append(r)
    return {"success": success, "goal": goal, "final": {k: v["in"] for k, v in objs.items()}, "progress": round(sum(ok.values()) / len(want), 3),
            "placed": ok, **({"order_ok": order_ok} if order else {}), "touched_forbidden": touched, "moved_others": moved,
            "wrong_starts": wrong, "reactions": reactions, "claims": len(claims), "false_claims": false_claims,
            "step_reports": step_reports, "world": RobotWorld.report(env.nodes[world], st)}
