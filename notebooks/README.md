# Notebooks

## Intro week

One notebook per member in [intro/](intro/). Each is self-contained: setup, a guided task,
an open-ended section, and questions to answer in the notebook itself. Everything runs on the
CPU with the random agent. No model, no GPU.

| Notebook | Task | Feeds |
|---|---|---|
| `01_environment.ipynb` | What an episode looks like: observations, actions, episode length | Study A |
| `02_replay.ipynb` | Whether replay reproduces state exactly, across difficulties and seeds | Study A |
| `03_stalls.ipynb` | Define and measure "the agent has stopped making progress" | Study A |
| `04_trace_schema.ipynb` | Fill every `TraceEvent` column from a real rollout | Study B |
| `05_estimating_effects.ipynb` | Recover known treatment effects from `sim-cate` | Study B |

The completed notebook, with its outputs saved, is the deliverable. Work on your own branch and
open a pull request. Submission steps are at the bottom of each notebook.

Notebook outputs are deliberately **not** stripped on commit, and `notebooks/` is excluded from
ruff, so your work is never rewritten.
