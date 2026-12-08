# Robotics benchmarks and simulators for the embodied stage (survey, 2026-10-09)

Question: which robotics benchmarks / simulators exist, are they closed-loop, and which could host the roadmap's v2 stage (`world/physics` + action Segments, "corrected mid-execution" tasks; DESIGN.md §5)? Written from memory in a conversation, **not yet checked against primary sources**; verify names, years and claims before citing. Coverage ends mid-2026.

## Mainstream benchmarks (almost all closed-loop: policy acts, physics updates, new observation)

| Area | Benchmarks | Notes |
|---|---|---|
| Manipulation | Meta-World (MuJoCo), RLBench (CoppeliaSim) + Colosseum (perturbations), CALVIN (PyBullet, 5-instruction chains), LIBERO (robosuite, reported by most VLA papers), ManiSkill 2/3 (SAPIEN, GPU-parallel), robomimic / RoboCasa (robosuite), RoboTwin (bimanual), VIMA-Bench | |
| Real-to-sim eval | SimplerEnv | evaluates real-robot policies (RT-1, Octo, OpenVLA) in sim; headline metric is sim–real ranking correlation |
| Navigation / household | Habitat (PointNav, ObjectNav, rearrangement; 3.0 adds humanoid avatars + human-in-the-loop), VLN-CE, ALFRED / AI2-THOR / ProcTHOR, BEHAVIOR-1K (OmniGibson) | |
| Locomotion | DeepMind Control Suite, Gym MuJoCo, Isaac Lab tasks | mostly training envs, not benchmarks |
| Driving (closest analogy) | open-loop nuScenes planning (L2) vs closed-loop CARLA / Bench2Drive / nuPlan; NAVSIM = pseudo closed-loop | "Is Ego Status All You Need for Open-Loop E2E Driving?" (2023): ego state alone scores well open-loop, so open-loop metrics mislead. nuPlan's **non-reactive vs reactive** agents = our replay (FD-Bench) vs online user sim |

Current problems in robotics evaluation are not "closed-loop or not" but: the sim–real gap (hence real-robot evals such as RoboArena, distributed pairwise real-world comparison), cheap open-loop action-MSE metrics that correlate poorly with closed-loop success, and learned video world models used as evaluators (2025–, hallucination risk).

### Lessons for InteractionGym

- The right analogy is driving, not manipulation: the environment is another reactive agent, not physics. Cite the open-loop → closed-loop driving story as motivation.
- Borrow SimplerEnv's validation: show the user simulator ranks models like human evaluation does (ranking correlation), rather than arguing realism.

## Candidates for combining duplex interaction with robot control

Gap: existing robot sims give one instruction then execute; nobody interrupts mid-execution. In the combination the agent must yield **physically** (stop or change the action), not only in speech, and the existing timing scores extend to actions.

| Environment | Effort | Why |
|---|---|---|
| AI2-THOR / ProcTHOR | low | high-level actions (navigate, pick, open) can be wrapped as a tool environment, same shape as the cascaded agent with tools; procedurally generated scenes |
| Language-Table | low | Google tabletop pushing sim built for real-time language feedback (Interactive Language, 2022, 5 Hz); smallest prototype |
| Habitat 3.0 | medium | humanoid avatars, social rearrangement, human-in-the-loop tool; closest to "human and robot in one home" |
| RoboCasa | medium | kitchens + mobile manipulator, continuous control, fits a VLA |
| ManiSkill3 | medium | fast GPU-parallel, home scenes (ReplicaCAD); already named in the roadmap for v2 |
| BEHAVIOR-1K (OmniGibson) | high | most realistic, but Isaac Sim is heavy |
| Dexterous hands: Isaac Lab (Shadow / Allegro), Bi-DexHands, MuJoCo Menagerie (LEAP / Shadow), DexArt | — | bottleneck is low-level control, weakly tied to dialogue; treat as a later executor, not the first integration |

Related work to cite and separate from: **Hi Robot** (Physical Intelligence 2025, hierarchical VLA handling mid-task interjections; turn-based, no duplex timing, no closed-loop user sim), **YAY Robot** (2024, verbal corrections during execution), **TEACh / DialFRED** (dialogue tasks in AI2-THOR, turn-based text). Unfilled combination: full-duplex speech + physical execution + reactive user simulator in one loop, with timing rewards.

## Design points if we build it

1. **Clock**: actions take simulated time (walk 5 s, pick 2 s) and the user may interject during them; Sim already separates simulated and wall-clock time.
2. **User sim sees the world** through privileged state (object poses, what the robot is doing), so it can notice a wrong object and correct it — easier than on a real robot.
3. **Reward**: task success as outcome; new interaction events — time from "stop" until the motion stops (physical yield latency), whether a correction was applied, whether the robot gave needed verbal updates.
4. **Agent**: simplest is cascaded — the full-duplex speech model calls robot skills as tools, and **tool calls are interruptible**; reuses the tool-environment interface.

Recommendation: a minimal prototype on AI2-THOR or Language-Table (interruptible high-level skills + 3–5 "correct mid-execution" personas), **after the 0.1.0 release**; in the paper, future work or a small demo.
