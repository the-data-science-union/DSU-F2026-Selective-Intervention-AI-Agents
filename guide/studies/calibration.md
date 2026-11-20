# Calibration — picking the tier and the step budget

**Task P2. Owner: the lead, with one infra member from each pod. Due: before any collection.**

This is the gate. Neither study collects data until a pilot clears it.

## Why this exists

Intro notebook 01 ran the random agent on `easy` tasks with `max_steps=30` and measured:

```
n_episodes            10
mean_episode_length   30.0     <- every episode hit the cap
win_rate              0.0      <- nothing ever won
```

Notebook 03 found the same thing from the other side: the score moved in **1 of 20 episodes**,
so a "no progress for k steps" detector fired on **93% of all moves**.

Both members read their own numbers correctly. The problem is what those numbers mean for the
studies:

> If every run fails, every arm's success rate is 0. Every treatment effect is then exactly 0
> **by construction** — not because interventions don't work, but because the outcome cannot
> move. And nothing in the code raises an error. You get a clean table of zeros.

A 3,000-continuation collection at that operating point would cost real GPU hours and produce
nothing. The same is true at the ceiling: if every run succeeds, no intervention can help.

So a study is only measurable in a **window**, which `configs/env/textworld.yaml` names:

```yaml
target_baseline_success: [0.40, 0.70]
```

## What was measured

Random agent, 20 tasks per cell, on this repo, 2026-11-10:

| tier | budget | win rate | usable? |
|---|---|---|---|
| easy | 30 | 0.00 | **no** — floor, zero variance. *This is what intro week ran.* |
| easy | 100 | 0.10 | no — too low |
| easy | 150 | 0.30 | no |
| easy | 250 | 0.50 | in window, but see below |
| easy | 300 | 0.65 | marginal |
| easy | 400 | 0.70 | no — at the ceiling |
| medium | 30 | 0.00 | **no** — floor |
| medium | 200 | 0.05 | no |
| medium | 250 | 0.10 | — |
| medium | 300 | 0.15 | **pilot here** |
| medium | 400 | 0.20 | **pilot here** |
| hard | 30 / 100 / 300 | 0.00 | **no** — floors at every budget tried |

## How to read that table

The random agent is the **floor**, not the subject. A real LLM agent scores above it. So the
cell to pick is the one where the random floor is low but non-zero and the headroom above it is
largest.

- `medium @ 300–400` — random floor 0.15–0.20. An LLM agent has room to land inside 0.40–0.70.
  **This is where the pilot starts.**
- `easy @ 300` — random floor is already 0.65. A competent agent saturates near 1.0 and no
  intervention can improve anything. **This is the trap**: `easy` looks right for a first study
  and is the worst choice available.
- `hard` — floors at 0.00 everywhere tried. Not worth pilot time until something else changes.

That last point about an LLM agent is a **prediction**, not a measurement. Turning it into a
measurement is what P2 does.

## The procedure

1. Have your keys in place (`guide/compute.md`) -- the model is a per-token API, so there is
   nothing to serve. `make check-llm` should print `All checks passed`.

2. Run the pilot. 30 episodes per cell, the real agent, no interventions:

   ```bash
   make run EXP=lead/pilot ARGS='agent=llm env.level=medium env.max_steps=300 n_episodes=30'
   ```

3. Summarize each cell and read the verdict:

   ```python
   from si.studies.calibration import summarize, recommend

   cells = [
       summarize("medium", 300, outcomes_300, steps_to_win=wins_300),
       summarize("medium", 400, outcomes_400, steps_to_win=wins_400),
   ]
   for c in cells:
       print(c.verdict())

   chosen = recommend(cells)
   ```

4. Act on what you get:

   | result | what it means | what to do |
   |---|---|---|
   | `USABLE` | inside the window **and** the outcome varies | record it, freeze it, start collecting |
   | `TOO HARD` | below 0.40 | raise the budget, or drop `medium` → `easy` |
   | `TOO EASY` | above 0.70 | lower the budget, or raise `easy` → `medium` |
   | `UNUSABLE` | zero variance | **stop.** Change the cell. Collecting here produces zeros. |
   | `recommend()` returns `None` | no cell worked | the environment has to change before either study can run. Escalate to the lead. |

5. Write the chosen cell into `configs/env/textworld.yaml` under `pilot:`, and into section 6
   of both design docs. **After that it is frozen** — changing the budget mid-collection makes
   the runs non-comparable and silently invalidates the pooled analysis.

## Two conditions, not one

`usable` requires **both**:

- `in_target_window` — the success rate is between 0.40 and 0.70
- `has_variance` — the outcome is not constant

They are checked separately on purpose. Zero variance is the failure mode that produces a clean
table of zeros with no error, so it gets its own assertion rather than being inferred from the
rate. `tests/test_calibration.py::test_the_intro_week_result_is_rejected` is the tripwire.

## If the agent matches the random floor

`summarize` flags this:

```
WARNING: this agent did no better than the random agent. Check that the agent is
actually being used before reading anything into the numbers.
```

Almost always this means `agent=random` was left in the config, or `LLM_MODE=mock`. Check that
before concluding anything about the model.

## Watch for

- **30 episodes is a coarse instrument.** It separates 0.15 from 0.50 reliably. It does *not*
  pin a rate to within a few points. Use it to choose a cell, not to report a success rate.
- **Per-tier, not pooled.** A pooled rate of 0.5 built from `easy` at 0.9 and `hard` at 0.1 is
  two unusable cells averaging into a usable-looking number. Check each cell.
- **The budget interacts with the branch depth.** Study A branches late as well as early; a
  late branch point needs steps left after it. Section 3 of `study-a.md` has to be consistent
  with whatever budget is chosen here.
