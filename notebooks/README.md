# Notebooks

[`intro/`](intro/) holds five standalone walkthroughs of the mechanics the studies rest on:
the environment, exact replay, stall detection, the trace schema, and effect estimation. Each
runs on a laptop with the random agent — no GPU, no model, no API key — and none depends on
another's output.

The collection and training notebooks for each study live under [`../pods/`](../pods/).

## What these notebooks established

Three findings here changed the design of both studies:

| Notebook | Finding | Consequence |
|---|---|---|
| [01](intro/01_environment.ipynb) | Replay exact; random agent win rate **0.0** at `easy @ 30`, every episode cut off at the cap | the step budget had to change |
| [02](intro/02_replay.ipynb) | Replay exact at prefix lengths 3/5/10/20 across 3 games | Study A's checkpoint mechanism is sound |
| [03](intro/03_stalls.ipynb) | Score-only stall detector fires on **93%** of moves; score moved in **1 of 20** episodes | detection needs state signals, not score |
| [04](intro/04_trace_schema.ipynb) | Trace schema reference run | the shape both studies write into |
| [05](intro/05_estimating_effects.ipynb) | Difference-in-means recovered the **wrong sign** on both arms; rigging assignment biased it further | randomization and `rand_prob` are load-bearing |

Notebook 05 is worth reading carefully: the estimator returned −0.015 and −0.010 where the truth
was +0.009 and +0.010. With 6,000 rows and *correct* randomization, the error was larger than the
effect. That is a power problem, not a bug — and it is why both studies were sized before
collecting, and why this project's own null results are reported as underpowered rather than as
evidence of no effect.

## Conventions

- **Restart & Run All before committing.** The outputs are part of the record.
- **If a notebook looks wrong after you open it, do not save it.** Jupyter can write back a
  stale autosave. Run `git checkout -- notebooks/<path>` and reopen.
