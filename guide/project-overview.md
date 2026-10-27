# Project overview

## The problem
AI agents run long multi-step loops and fail often, so deployed systems wrap them in **supervisors** that step in: ask the agent to reflect, roll back a few steps, restart, or escalate. Whether stepping in helps is a **causal** question. Some failing runs can be saved, some can't, and some shaky-looking runs would have succeeded if left alone. A recent study ([The Intervention Paradox](https://arxiv.org/abs/2602.03338)) found a supervisor that was very good at predicting failure still cut one agent's success rate by 26 percentage points.

Most supervisors decide when to act by predicting *failure*. We learn to predict the *benefit of acting* and intervene only where it is expected to help.

## The four-quadrant idea

| | Succeeds if left alone | Fails if left alone |
|---|---|---|
| **Succeeds if we intervene** | **Sure thing:** intervening wastes compute | **Saveable:** worth intervening |
| **Fails if we intervene** | **Sleeping dog:** intervening breaks it | **Lost cause:** intervening wastes compute |

A failure-risk supervisor can't tell "saveable" from "lost cause" and sometimes disturbs "sleeping dogs." In the real world you see one outcome per run; in a replayable environment you can clone the run and see both.

## What the supervisor is
Not another agent, and not an LLM. It is a small, fast machine learning model that reads the agent's activity log and, at each checkpoint, decides: let the agent continue, or step in, and how. Our code does the stepping in. The arms:

| Code | Intervention | What happens |
|---|---|---|
| T0 | Continue | No change |
| T1 | Reflect | Fixed self-check message (restate goal, assess recent progress, continue) |
| T2 | Roll back | Restore state 3 steps earlier, resample |
| T3 | Restart (optional, decided Week 4) | Fresh attempt with the remaining budget |

## The two studies and the ground-truth subset
Everything runs in procedurally generated TextWorld tasks (ALFWorld is the fallback), with a ReAct-style agent. Outcomes are decided by the environment only, never by an LLM or a person. The sizes below are targets.

- **Study A, branching:** run a task, pick two random moments (one early, one late), clone the run at each, and continue each clone under a different intervention. About 500 tasks, ~3,000 continuations.
- **Ground-truth subset:** about 70 held-out states, each continued under every arm with 8 seeds. This pins down each state's true effect, so we can check our own estimators against it.
- **Study B, micro-randomized:** in about 600 full runs, every 3 steps the supervisor intervenes with probability 0.15 (reflect or roll back, at random), at most twice per run. This measures how effects depend on *timing* and context.

## Supervisors we compare
Never intervene · **risk-threshold** (intervene when predicted failure risk is high) · **LLM critic** (a language model prompted to decide; a policy being evaluated, never a source of labels) · **uplift-greedy** (act when predicted benefit minus token cost is positive) · **DR policy tree** (a shallow, readable-rule policy). Policies are scored with doubly robust off-policy evaluation.

## Hypotheses
- **H1:** A risk-threshold supervisor helps less than expected because it also harms runs that would have succeeded.
- **H2:** Effects vary by state, and models estimate them better than a constant-effect baseline.
- **H3:** Interventions help more after looping or stalling than very early in a run.
- **H4:** A benefit-targeting policy beats risk-threshold and LLM-critic supervisors at the same token budget.

Hypotheses, metrics and the analysis plan go into a short preregistration in Week 3, before the main runs ([guide/preregistration.md](preregistration.md)).

## Teams and mini-studies

Members work in **two study teams**, each owning one of the project's two experiments from
design through results. The research lead owns the shared core both studies run on.

| Team | Owns | Folder |
|---|---|---|
| **Team A · Study A** (branching) | The branching study, the ground-truth subset, effect models (T-/X-/DR-learner, causal forest, the PyTorch network), ground-truth scoring, Qini, single-decision policy evaluation, the policy tree | [pods/study-a](../pods/study-a) |
| **Team B · Study B** (micro-randomized) | The micro-randomized study, causal excursion effects, rule-based failure detectors, the LLM-critic baseline, sequential policy evaluation | [pods/study-b](../pods/study-b) |
| **Lead** | The shared core: environments, the agent loop and interventions, the model client, the experiment runner, the trace schema, W&B tracking, and the GPU data collection | `src/si/` |

Everyone also owns an **individual mini-study**: a small question you take end to end, in
`individual/<your-name>/`. Each person has a **review partner on the other team**, so both
teams end up understanding both studies.

See [team-guide.md](team-guide.md) for how the teams work day to day, and
[decisions/0003-study-teams.md](decisions/0003-study-teams.md) for why the project is organized
this way.

## Timeline (Fall 2026)

| Weeks | Focus | Checkpoint |
|---|---|---|
| 2 | Teams formed, concepts (agents and ReAct; supervision; potential outcomes) | Everyone has run the agent and parsed a trace |
| 3 | Methods and plan *(check-in)* | Environment and backbone fixed; replay test passing; preregistration merged |
| 4 | Full pipeline and dry runs *(check-in)* | Toy pipeline runs from one command; final data volumes and T3 decided |
| 5 | Study A and ground-truth collection | Study A and ground-truth data loaded and QA'd |
| 6 | Study B; average effects and rescue/harm (H1) | Effects table merged |
| 7 | Heterogeneous effects (H2) *(check-in)* | Estimator comparison merged; stretch decision |
| 8 | Policies and timing (H4, H3) | Policy comparison and timing figure merged |
| 9 | LangGraph package, report, slides | |
| 10 | Final presentation | |

## Deliverables
- Replayable agent environment and intervention library, with replay tests
- Study A and Study B datasets with dataset cards, plus the ground-truth subset
- Average effects, rescue/harm, and timing analysis
- Estimator comparison including the PyTorch model, scored against ground truth
- Doubly robust comparison of supervisor policies, including the LLM critic, and readable intervention rules
- A LangGraph-compatible supervisor package
- Five mini-studies, teaching notebooks N1-N7, a report, and the final presentation

## Week 2 reading list (about 3 hours, everyone)
1. **Video:** [Intro to Large Language Models](https://www.youtube.com/watch?v=zjkBMFhNj_g), Andrej Karpathy (1 hr). How LLMs work, for complete beginners.
2. **Video:** [What's next for AI agentic workflows](https://www.youtube.com/watch?v=sal78ACtGTc), Andrew Ng (~15 min). Why agents loop, reflect and use tools.
3. **Blog:** [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents), Anthropic. How practitioners build agent workflows.
4. **Blog:** [LLM Powered Autonomous Agents](https://lilianweng.github.io/posts/2023-06-23-agent/), Lilian Weng. The classic overview of planning, memory and tool use.
5. **Paper:** [The Intervention Paradox](https://arxiv.org/abs/2602.03338). The result this project starts from.
6. **Video:** Brady Neal, *Introduction to Causal Inference*, [Lecture 2: Potential Outcomes](https://www.youtube.com/playlist?list=PLoazKTcS0Rzb6bb9L508cyJ1z-U9iWkA0) (course page and free book: [bradyneal.com/causal-inference-course](https://www.bradyneal.com/causal-inference-course)).

**Suggested path by team** (after the list above)
- **Team A · Study A:** [The Intervention Paradox](https://arxiv.org/abs/2602.03338) (critic and intervention sections) → [Causal Inference for the Brave and True](https://matheusfacure.github.io/python-causality-handbook/landing-page.html) (heterogeneous effects and meta-learners) → [Künzel et al.](https://arxiv.org/abs/1706.03461) → [Gutierrez & Gérardy](https://proceedings.mlr.press/v67/gutierrez17a.html) (uplift and Qini) → [DragonNet](https://arxiv.org/abs/1906.02120)
- **Team B · Study B:** [Klasnja et al.](https://doi.org/10.1037/hea0000305) (micro-randomized trials) → [Qian et al.](https://arxiv.org/abs/1906.00528) (excursion effects with binary outcomes) → [distal excursion effects](https://arxiv.org/abs/2502.13500) → [Who&When](https://arxiv.org/abs/2505.00212) → [Why Do Multi-Agent LLM Systems Fail?](https://arxiv.org/abs/2503.13657)
- **Shared core (lead, useful to everyone):** [ReAct](https://arxiv.org/abs/2210.03629) → [TextWorld](https://arxiv.org/abs/1806.11532) → [TALES](https://arxiv.org/abs/2504.14128) → [Ctrl-Z](https://arxiv.org/abs/2504.10374)

## Key terms
- **Average treatment effect (ATE):** how much an intervention changes success on average.
- **Conditional effect / uplift (CATE):** how much it changes success for a run in a specific situation.
- **Micro-randomized trial:** randomizing treatment at many decision points within each run, with known probabilities, to study timing.
- **Off-policy evaluation:** estimating how a supervisor *would* perform, using randomized data already collected.
