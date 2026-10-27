# Team A · Study A (branching)

## The question
When we pause a run and try each intervention from the *same moment*, which ones help, which
hurt, and in which kinds of situations?

## The experiment
Pick random branch points in agent runs, then continue each branch under continue / reflect /
roll back (and restart, if it's added at Week 4) and compare the outcomes. Because every branch
restarts from an identical replayed state, the difference between arms is causal.

Plus the **ground-truth subset**: a few dozen states replayed many times under every arm, so the
true effect of each is known closely enough to score our estimators against it.

## What this team owns
- The branching study driver and the ground-truth subset (`src/si/studies/study_a.py`)
- Effect models: T-learner, X-learner, DR-learner, causal forest, and the PyTorch network
- Scoring those models against the ground truth, and Qini curves
- Single-decision policy evaluation and the readable policy tree

## Design doc
[guide/studies/study-a.md](../../guide/studies/study-a.md) — the team writes this first; the lead
approves it, and it becomes the plan.

## Layout
| Subfolder | What goes there |
|---|---|
| `experiments/` | Scripts your experiment configs point at |
| `notebooks/` | Exploration notebooks (outputs stripped on commit) |
| `notes/` | Working notes, including your first-look notes |
| `results/` | Results notes, written up from a W&B run |
| `results/figures/` | Small figures (PNG, under 500 KB) |

## Review
A teammate reviews your PR; your review partner on Team B reviews one PR a week; the lead
reviews anything in `src/si/` or `configs/study/`. Merges are squash merges.

## Reading
[The Intervention Paradox](https://arxiv.org/abs/2602.03338) (critic and intervention sections) ·
[Causal Inference for the Brave and True](https://matheusfacure.github.io/python-causality-handbook/landing-page.html)
(heterogeneous effects and meta-learners) ·
[Künzel et al.](https://arxiv.org/abs/1706.03461) (T- and X-learner sections)

## First week
Task Set 1 is in [guide/team-guide.md](../../guide/team-guide.md) §8: the shared tasks (E1–E4)
and this team's tasks (A1–A5), which build up to one **study design PR**.
