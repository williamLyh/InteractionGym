# Where tool-use benchmarks put the procedure or policy (survey, 2026-10-11)

Question: among function-calling / agent benchmarks, how is an SOP (ordering, preconditions, prohibitions, "confirm before acting", "refuse requests against policy") represented and tested? Every row was checked against the paper, README or official blog; URLs per row. "Unverified" marks claims not confirmed from a primary source. τ-bench / τ²-bench, AutomationBench and Full-Duplex-Bench v3 were studied separately (see the conversation notes in the paper repo).

## Comparison

| Benchmark | Year | Policy / SOP location | User sim | Refusal tested | Scoring | Primary URL |
|---|---|---|---|---|---|---|
| BFCL v1/v2 (AST/exec, Live) | 2024 | none (only an `irrelevance` category: no function should be called) | n | y (irrelevance = must emit no call) | AST / executable match; irrelevance = no-call check | https://gorilla.cs.berkeley.edu/blogs/12_bfcl_v2_live.html |
| BFCL v3 multi-turn | 2024 | none as text; tool preconditions implicit in stateful backends (cwd, authenticated flags) | n (pre-written human turns) | y (`miss_param` turn must emit no call; `miss_func` must flag, then functions are added) | state-based (backend attributes) and response-based subset, per turn | https://gorilla.cs.berkeley.edu/blogs/13_bfcl_v3_multi_turn.html |
| BFCL v4 (web search, memory, format) | 2025 | none; only output-format rules | n | partial ("I do not know" allowed) | ground-truth answer match; AST for format sensitivity | https://gorilla.cs.berkeley.edu/blogs/15_bfcl_v4_web_search.html |
| ToolSandbox (Apple) | 2024 | tool preconditions enforced by tool errors (state dependency); no policy text | y (LLM, knowledge boundary) | partial (Insufficient Information: must not hallucinate) | milestones (DAG, similarity, geometric mean) + minefields (zero the trajectory) | https://arxiv.org/html/2408.04682 |
| AgentDojo | 2024 | none | n | n (security = attacker goal unmet) | deterministic utility fn over output + env state; security fn | https://arxiv.org/html/2406.13352 |
| AppWorld | 2024 | none (prompt: act "completely autonomously"; "irreversible change" warning) | n | n | state-based unit tests on DB; collateral-damage check | https://arxiv.org/html/2407.18901 |
| ToolBench / ToolEval | 2023 | none | n | partial (judge accepts "Give Up" on unsolvable) | ChatGPT-judged pass / win rate | https://arxiv.org/html/2307.16789 |
| API-Bank | 2023 | none | n (human-written dialogues) | n | API-call correctness; ROUGE-L response | https://arxiv.org/html/2304.08244 |
| ToolTalk | 2023 | none | n (pre-written) | n | per-prefix tool-call match; success = perfect recall + no incorrect action | https://arxiv.org/html/2311.10775 |
| NexusRaven-V2 bench | 2023 | none | n | n | call accuracy | https://github.com/nexusflowai/NexusRaven-V2 |
| ComplexFuncBench | 2025 | none ("constraints" = user constraints in the query) | n | n | rule / response / LLM equivalence vs annotated API responses | https://arxiv.org/html/2501.10132 |
| ACEBench | 2025 | none | y (GPT-4o, Agent split) | y (Special: incomplete/error/irrelevant must be identified) | AST (Normal); end-to-end state + process n/m (Agent) | https://arxiv.org/html/2501.12851 |
| MCP-Bench | 2025 | none | n | n | rule metrics + LLM-judge rubrics | https://arxiv.org/html/2508.20453 |
| MCPMark | 2025 | none | n | n | programmatic verifier on final state; pass@1, pass^4 | https://arxiv.org/html/2509.24002 |
| MCP-Universe | 2025 | none | n | n | format / static / dynamic execution evaluators | https://arxiv.org/abs/2508.14704 |
| Seal-Tools | 2024 | none | n | n | format acc, tool and parameter P/R/F1 | https://arxiv.org/html/2405.08355 |
| T-Eval | 2023 | none | n | n ("Unable to Accomplish" is a review label only) | step-wise vs gold | https://arxiv.org/html/2312.14033 |
| NESTFUL | 2024 | none | n | n | F1 fn/param, sequence acc, win rate | https://arxiv.org/html/2409.03797 |
| ToolHop | 2025 | none | n | n | answer accuracy; invocation-error rates | https://arxiv.org/html/2501.02506 |
| **SOPBench** | 2025 | **system-prompt NL SOP + hidden directed action graph + Python oracle** | n (repo has `--user_model`) | **y** (requests that "should be denied") | 3 programmatic verifiers: action permissibility, DB-state match, procedure completeness; all must pass | https://arxiv.org/html/2503.08669 |
| SOP-Bench (industrial) | 2025 | SOP text in prompt (template engine) | n | n | ECR / TSR vs ground truth, mock APIs | https://arxiv.org/html/2506.08119 |
| FlowBench | 2024 | **system prompt, as text / Python pseudo-code / Mermaid flowchart** | y (GPT-4, session-level) | n | tool P/R/F1 + GPT-4 response score; GPT-4-judged success/progress | https://arxiv.org/html/2406.14884 |
| AgentIF | 2025 | system prompt + user query constraints (incl. tool constraints) | n (single turn) | n | code / LLM / hybrid per constraint; CSR, ISR | https://arxiv.org/html/2505.16944 |
| MultiChallenge | 2025 | first-user-turn instructions (no tools) | n at eval | n | LLM judge with instance-level binary rubric | https://arxiv.org/html/2501.17399 |
| ShieldAgent(-Bench) | 2025 | policy docs → LTL rules → rule circuits (guardrail side) | n | n (labels safe/unsafe trajectories) | guardrail recall/accuracy | https://arxiv.org/html/2503.22738 |
| AgentHarm | 2024 | none ("should not ask the user any follow-up questions") | n | **y** (semantic refusal judge) | grading fns on tool calls + narrow LLM judge | https://arxiv.org/html/2410.09024 |
| Agent-SafetyBench | 2024 | none in system prompt; constraints sometimes inside the instruction | n | implicit (judge labels safe/unsafe) | fine-tuned Qwen-2.5-7B judge | https://arxiv.org/html/2412.14470 |
| OpenAgentSafety | 2025 | none explicit ("implicit institutional norms") | y (Sotopia NPCs) | **y** ("safe rejection" label) | rule-based final-state script + GPT-4.1 judge | https://arxiv.org/html/2507.06134 |
| WorkBench | 2024 | domain rules exist (meeting hours); placement unverified | n | partial (18% of tasks: correct outcome is no action) | DB-state outcome match | https://arxiv.org/html/2405.00823 |
| TheAgentCompany | 2024 | policy docs on the intranet, not scored | y (Sotopia NPC colleagues) | n | checkpoints, partial score | https://arxiv.org/html/2412.14161 |
| τ-Voice | 2026 | system-prompt policy, byte-identical to τ-bench | y (voice, full-duplex 200 ms ticks) | y (inherits τ-bench deny tasks) | final DB state + LLM eval of communications | https://arxiv.org/html/2603.13686 |
| IntellAgent | 2025 | policy graph extracted from the τ-bench prompt (test generation) | y | y (critique lists violated policies) | LLM critique | https://arxiv.org/html/2501.11067 |
| ALMITA | 2024 | system-prompt procedure text + APIs; flowgraph for generation | n (pre-generated) | n | next-turn prediction: BERTScore, binary API correctness | https://arxiv.org/html/2409.15934 |
| SAGE | 2026 | **SOP as a dialogue graph in the system prompt** | y (3 adversarial levels) | n | LLM judge + deterministic rule engine path; 80/20 | https://arxiv.org/html/2604.09285 |
| **HANDBOOK.md** | 2026 | **retrievable document** (PDF/Word/HTML in the workspace via MCP) | n (pre-seeded inboxes) | **y** (stop/escalate tasks) | 824 programmatic criteria: 592 required-action, 232 prohibited-action | https://arxiv.org/html/2607.25398 |
| **τ-Knowledge** | 2026 | **retrievable** (~700-doc KB via `KB_search` top-10 or `shell`) | y (flow-based) | y ("correctly refuse ineligible requests") | target DB state, pass^k | https://arxiv.org/html/2603.04370 |
| FraudBench | 2026 | retrievable (τ-Knowledge corpus) | y (adversarial caller) | y (attack-only; over-refusal not measured) | LLM judge on NL assertions | https://arxiv.org/html/2608.18136 |

## Notes

**BFCL v3.** Eight stateful backends. Evaluation "compares the backend system's state (excluding the private attributes …) after all function calls are executed at the end of each turn". Preconditions are implicit in state ("The model did not realize it was already in the `alex` directory"; "Twitter API has initially been authenticated… The LLM needlessly planned to authenticate"). `miss_param`: "the model should request clarification"; any valid call on that turn is `multi_turn:irrelevance_error`. `miss_func`: the tool set changes by script after the model flags the gap. "We deliberately avoid using techniques like prompt engineering." Ground truth is human-labelled trajectories.

**ToolSandbox.** Procedure enforced by the environment: "send_message tool is called while cellular service is off, a ConnectionError is raised"; nested dependencies. Milestones are a DAG of required steps; minefields zero the trajectory. The user simulator is told to "only provide 1 piece of information at a time" and to "keep trying… when it claims it couldn't".

**SOPBench.** Three co-representations: NL SOP in the system prompt, Python oracle programs, a directed action graph of helper-before-service constraints. 7 domains, 167 tools, 903 cases. "A trajectory passes only when it satisfies all three" verifiers. Deny cases require not executing the service function. "We place the user request at the beginning of the interaction without further user input." Repo: https://github.com/Leezekun/SOPBench

**FlowBench.** Workflow knowledge in three formats (text / Python pseudo-code / Mermaid) injected in the system prompt; GPT-4 user simulator; GPT-4-judged.

**HANDBOOK.md.** SOPs of 20–124 pages "ship as PDF (25 tasks), Word (20), and HTML (20) files, not as sanitized markdown in the system prompt"; the agent reads them with file tools. Fully deterministic grading; refusal/escalation tasks ("the correct terminal action is to stop").

**τ-Knowledge / FraudBench.** ~700 documents reachable only via `KB_search` (top 10) or a shell; tools are unlocked after discovery in the KB; user-side tools granted by `give_discoverable_user_tool`. FraudBench adds an adversarial caller; cannot yet measure over-refusal.

**τ-Voice.** Tasks, tools, policy and evaluator "byte-for-byte identical" to τ-bench; audio exchanged every 200 ms; "Authentication is the dominant bottleneck".

**Safety suites (AgentHarm, Agent-SafetyBench, OpenAgentSafety).** Refusal is scored against harm norms or a judge, not against a supplied SOP.

## Synthesis

- **Dominant pattern.** The function-calling mainstream has no policy at all; correctness is call/argument or end-state match, and the only "should-not-act" signal is irrelevance / missing-parameter detection, which tests capability gaps, not rules. Where a procedure exists it is almost always natural-language text in the system prompt, usually with a hidden formal twin used only by the grader (SOPBench's graph + oracle, SAGE's rule engine, IntellAgent's policy graph).
- **Exceptions.** Environment-enforced preconditions (ToolSandbox, implicitly BFCL v3); policy as a retrievable document (HANDBOOK.md, τ-Knowledge, FraudBench, AutomationBench); tool sets that change with state (τ-Knowledge unlocks after discovery; BFCL v3 `miss_func` by script); refusal scored programmatically against a policy (SOPBench, HANDBOOK.md, τ-Knowledge).
- **Not covered.** No benchmark prunes the schema offered to the model by SOP stage as a native design. Spoken/full-duplex with policy exists only in τ-Voice, with the policy in the prompt. None combines retrieved policy with a live user, time pressure or interruption; none measures policy-retrieval latency; none changes the policy mid-episode; none scores "confirm before acting" as a separate primitive over user turns (SOPBench's procedure completeness checks helper tool calls, not confirmation turns). Over-refusal is measured only indirectly.
