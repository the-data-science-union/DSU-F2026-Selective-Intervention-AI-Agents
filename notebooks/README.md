# Notebooks

## Intro week

One notebook per member in [intro/](intro/). Each is self-contained: setup, a guided task, an
open-ended section, and questions to answer in the notebook itself. Everything runs on the CPU
with the random agent. No model, no GPU.

Shared context, since each task only makes sense against it: we want to know when a supervisor
should step in on an agent that is going off track. To study that we need to be able to run an
agent, rewind it, spot the moments worth intervening at, record what happened, and measure
whether an intervention helped. These five tasks each check one of those pieces.

### 01 — Environment

Nobody on the team has actually watched this thing run yet. You'll run a random agent on a few
TextWorld games, record what happens at each step, and plot how long episodes last, how many
commands the agent can pick from, and whether the score ever moves. By the end you'll be the
person who can describe what a run actually looks like, which everyone else is currently
guessing at.

### 02 — Replay

Study A works by rewinding a run to an earlier point and trying a different intervention from
there. We don't save snapshots — we just re-run the same list of actions and trust that
TextWorld lands in the same state. You'll test whether that's actually true across different
difficulties, seeds, and rewind distances. If it isn't, Study A's whole design has a problem,
and better to find out now.

### 03 — Stalls

Intervening only makes sense at moments where the agent is in trouble. The clearest version of
that is when it's stopped making progress. There's a column in our data format for marking
these moments and nothing currently fills it. You'll look at score over time across 20
episodes, write a function that flags stalls, and measure how often it fires. There's no right
answer here — you're proposing a definition and showing how it behaves.

### 04 — Trace schema

Every experiment we run for the rest of the project writes rows in one fixed format. That
format has never been filled in from a real run. You'll run an episode, fill in every column,
and pick a random intervention arm at each step — recorded only, not actually applied. The real
output is the list of columns you couldn't fill, because that tells us what the format is
missing before we build on it.

### 05 — Effects

Eventually we want to say "this intervention helped by this much." Before trusting that on real
data, we check it on fake data where we already know the answer. You'll load a simulated
dataset with the true effects included, estimate them yourself by comparing averages across
arms, and see how close you get. Heads up: it may not come out clean, and figuring out why is
the task.

### Files

| Notebook | Feeds |
|---|---|
| `01_environment.ipynb` | Study A |
| `02_replay.ipynb` | Study A |
| `03_stalls.ipynb` | Study A |
| `04_trace_schema.ipynb` | Study B |
| `05_estimating_effects.ipynb` | Study B |

They are independent of each other, so they can be done in any order, at any time, on any
machine.

### Handing it in

The completed notebook, with its outputs saved, is the deliverable. Work on your own branch and
open a pull request. Submission steps are at the bottom of each notebook.

Notebook outputs are deliberately **not** stripped on commit, and `notebooks/` is excluded from
ruff, so your work is never rewritten.

Results also save to `outputs/intro/` on your own machine, which is gitignored, so a W&B outage
never loses your numbers.

## Pod notebooks (from Week 3)

Once the intro tasks are done the team splits into two pods of three. **Each pod owns one
study**, end to end:

| Folder | Pod | Owns | Design doc | Study code |
|---|---|---|---|---|
| [pod-a/](pod-a/) | **Pod A** | **Study A** — branching | `guide/studies/study-a.md` | `src/si/studies/study_a.py` |
| [pod-b/](pod-b/) | **Pod B** | **Study B** — micro-randomized | `guide/studies/study-b.md` | `src/si/studies/study_b.py` |

Study A rewinds a run and compares intervention arms from an identical state. Study B never
rewinds; it randomizes inside a single run and records the probability each arm was drawn with.
Both pods write their rows into the same trace schema. One named member of Pod A owns that
schema and its checks, so the two studies' data stays consistent enough to analyse together.

These are working notebooks, not the studies themselves — the study code lives in `src/si/` and
runs through `make run`. Each folder's README says what belongs there. Like the intro notebooks,
they run on a laptop with the random agent: no GPU, no model, no API key.

Each pod also has a workspace at `pods/study-a/` and `pods/study-b/` for experiment scripts and
notes. The folder and team code there is `study-a`/`study-b` because that string is what the
runner, the configs, the W&B run names and the trace schema all use: "Pod A" is the people,
"Study A" is what they build.
