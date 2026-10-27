# 0003: Two study teams instead of five pipeline pods

Status: accepted · Supersedes the pod structure in [0001-repo-layout.md](0001-repo-layout.md)

## Context
The project was originally organized as five pods, one per pipeline stage: P1 Infrastructure,
P2 Data & design, P3 Modeling, P4 Causal evaluation, P5 Analysis & critic baseline. With four or
five members, most pods were one person.

That structure had three problems:

1. **One-person pods.** Nobody had a teammate working on the same thing, so there was no one
   obvious to ask a question or review a PR with shared context.
2. **Idle waiting.** The pipeline runs in order: modeling and evaluation have nothing real to
   work on until collection finishes in Weeks 5–6. Those pods would spend the early weeks
   waiting for data rather than owning something.
3. **No end-to-end story.** A member who only built estimators never saw where the data came
   from, and at the end of the quarter could describe a component rather than a study.

## Decision
Organize around the two experiments instead of the pipeline stages:

| Team | Owns |
|---|---|
| **Team A · Study A** (branching) | The branching study, the ground-truth subset, effect models, ground-truth scoring, Qini, single-decision policy evaluation, the policy tree |
| **Team B · Study B** (micro-randomized) | The micro-randomized study, causal excursion effects, rule-based failure detectors, the LLM-critic baseline, sequential policy evaluation |
| **Lead** | The shared core both studies run on: `src/si/env/`, `src/si/agent/`, `src/si/runner/`, `src/si/data/schema.py`, `src/si/tracking.py`, `src/si/paths.py`, `src/si/settings.py`, and the GPU data collection |

Each team owns one experiment from design through results: the design doc, the study code, the
analysis, and the write-up.

## Why this works
- **Teams of 2–3**, so there is always someone to pair with and to review your PR.
- **Nobody waits for data.** Each team designs and builds its study immediately against the
  random agent and the simulated dataset, then switches to real data by changing a config line.
- **An end-to-end story per member.** At the end of the quarter each member can describe a whole
  randomized experiment they helped design, run and analyze.
- **The shared core stays with the lead**, so the environment, agent, runner and schema are not
  duplicated or quietly changed in two directions at once. Teams request changes through a PR
  labelled `interface-change`.
- **Cross-team review partners** mean both teams end up understanding both studies.

## What we gave up
- Deep specialization: nobody becomes the single owner of, say, causal evaluation. Both teams now
  do some estimation, so the lead reviews anything touching randomization or effect estimation.
- Some duplicated learning: both teams work through similar causal-inference material. The
  teaching block and cross-team reviews are there to spread it rather than split it.

## Consequences
- `pods/p1-infrastructure` … `pods/p5-analysis-critic` become `pods/study-a` and `pods/study-b`.
- Experiment configs live in `configs/experiment/{study-a,study-b,lead}/`.
- The `pod` field in configs becomes `team`, with `pod` kept as a deprecated alias.
- W&B run names become `<team>-<person>-<name>`, and branch names `<team>/<name>/<desc>`.
- Issue labels become `team:study-a`, `team:study-b`, `team:lead`.
