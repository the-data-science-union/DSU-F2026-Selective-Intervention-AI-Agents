# Team B · Study B (micro-randomized)

## The question
When a supervisor steps in at random moments *throughout* a run, how does the effect depend on
*timing* and on what the agent was doing just before?

## The experiment
Every few steps, a randomized supervisor intervenes with a small known probability (at most
twice per run). Every decision and the probability it was made with is logged, which is what
makes the timing analysis causal.

## What this team owns
- The micro-randomized study driver (`src/si/studies/study_b.py`)
- Causal excursion effects: how effects change with step index, stall length and repeated actions
- Rule-based failure detectors
- The LLM-critic baseline, a policy we evaluate and never a source of labels
- Sequential policy evaluation

## Design doc
[guide/studies/study-b.md](../../guide/studies/study-b.md) — the team writes this first; the lead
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
A teammate reviews your PR; your review partner on Team A reviews one PR a week; the lead
reviews anything in `src/si/` or `configs/study/`. Merges are squash merges.

## Reading
[Klasnja et al., micro-randomized trials](https://doi.org/10.1037/hea0000305) ·
[Qian et al., excursion effects with binary outcomes](https://arxiv.org/abs/1906.00528)
(introduction and the definition) ·
[The Intervention Paradox](https://arxiv.org/abs/2602.03338) (critic section)

## First week
Task Set 1 is in [guide/team-guide.md](../../guide/team-guide.md) §8: the shared tasks (E1–E4)
and this team's tasks (B1–B5), which build up to one **study design PR**.
