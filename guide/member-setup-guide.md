# Member guide — Week 1

Read this once before you start. It covers what the project is, how the repo is
laid out, how to set up your environment, and how to submit your work. Your
actual task is in your assigned notebook.

---

## 1. The project

We are studying when a supervisor should intervene in a long-running LLM agent
loop. An agent working on a multi-step task will sometimes go off track. The
question is not whether to stop it, but when, and what kind of intervention
helps.

There are four things a supervisor can do at any step. We call these arms:

| Arm | Name | Meaning |
|---|---|---|
| 0 | `T0_CONTINUE` | Do nothing, let the agent proceed |
| 1 | `T1_REFLECT` | Make the agent reconsider before acting |
| 2 | `T2_ROLLBACK` | Undo recent steps and resume from an earlier point |
| 3 | `T3_RESTART` | Start the task over (optional, out of scope for now) |

The environment is TextWorld: text-based games where an agent reads a
description of a room, picks a command from a list of legal commands, and tries
to complete an objective. We use it because it is deterministic, which matters
for the reason below.

### The two studies

**Study A — branching.** At a chosen point in a run, fork it into several
versions, apply a different arm to each, and compare what happens. This works
because TextWorld is deterministic: replaying the same list of actions
reproduces the same state exactly, so we can rewind to any point by re-running
the action prefix. No snapshots needed.

**Study B — micro-randomization.** Instead of forking, randomize the arm at
every decision point within a single run, then estimate effects from the
resulting data.

You will be assigned to one of these in week 2. Week 1 is not split by study.

---

## 2. What week 1 is

Five tasks, one per person, each a self-contained notebook. The goal is to get
you familiar with the environment, the codebase, and the tooling before we start
running real experiments.

Budget 2–3 hours, including setup. Setup is most of the first hour.

Nothing this week uses an LLM, a GPU, or model weights. Everything runs on a
random agent, which picks a legal command at random. It is a weak agent, which
is fine — we are studying the measurement infrastructure, not the agent.

Your notebook explains your task cell by cell. You run cells, complete a few
marked `# TODO`, and answer three or four questions in markdown cells at the
end. There is no separate report to write. The completed notebook with its
outputs saved is the deliverable.

### Assignments

| # | Notebook | What you do |
|---|---|---|
| 01 | `01_environment` | Run the random agent, record what happens, plot episode length, action-space size, and score over time |
| 02 | `02_replay` | Verify that replaying an action list reproduces state exactly, across difficulties, seeds, and prefix lengths |
| 03 | `03_stalls` | Find where the agent stops making progress, write a detector, measure how often it fires |
| 04 | `04_trace_schema` | Populate every column of our trace schema from a real run, report which columns cannot be filled |
| 05 | `05_effects` | Load a simulated dataset with known effects, estimate those effects, check whether the estimate recovers the truth |

All five live in `notebooks/intro/`.

**If you have notebook 05:** it pulls a dataset from W&B, and if that download
fails it rebuilds the same data locally instead. Either way the notebook runs,
so you are not blocked. Mention it if the download fails, as that tells me
about a permissions problem.

---

## 3. Setup

Pick one path. Colab is the default and needs no local install.

### Colab

The repo is private, so Colab needs a token to clone it. One-time setup, lasts
the whole project:

1. Go to https://github.com/settings/personal-access-tokens/new
2. Repository access → Only select repositories → select this repo
3. Permissions → Repository permissions → Contents: **Read-only**
4. Generate the token and copy it
5. In Colab, click the key icon in the left sidebar → Add new secret
6. Name it `GH_TOKEN`, paste the token, enable Notebook access

Add a second secret named `WANDB_API_KEY` with your W&B key (section 4).

Then open your notebook and run the setup cell. It handles the rest.

### Local (macOS or Linux)

Windows is not supported — use Colab.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # restart your terminal after
git clone https://github.com/the-data-science-union/DSU-F2026-Selective-Intervention-AI-Agents.git
cd DSU-F2026-Selective-Intervention-AI-Agents
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e ".[dev]"
cp .env.example .env            # then open it and fill in WANDB_API_KEY
make hooks
```

Install takes about 35 seconds. Run `source .venv/bin/activate` in every new
terminal.

**Do not run `make data`.** It generates all 60 game files at roughly 3 minutes
each — about 3 hours. Your notebook generates only the 4 games it needs.

---

## 4. Weights & Biases

W&B is where we log experiment runs. Every time you run something that produces
numbers, it gets recorded with its configuration, so results are reproducible
and comparable later. A "run" is one execution with its metrics and files
attached.

Our instance is hosted by CoreWeave, not on wandb.ai. Browse it at:

```
https://forge.coreweave.com/wandb/selective-intervention
```

**Do this early.** If you do not have an account on this instance yet, create
one and send me your username or the email you signed up with. I have to add you
to the project before you can log anything.

Your notebook still runs if W&B is unavailable: it prints your results and
carries on without uploading. So a W&B problem delays sharing your numbers, it
does not block the task.

Once you have been added, get your API key from the user menu at that URL.

The client uses a different address than the web UI. Your notebook sets this,
but if you ever log in by hand:

```python
import os

os.environ["WANDB_BASE_URL"] = "https://api.forge.coreweave.com"
import wandb

wandb.login()
```

Start runs with our helper rather than `wandb.init` directly:

```python
from si.tracking import init_run

run = init_run(
    person="maya",
    desc="01-environment",
    team="lead",
    project="si-sandbox",
    job_type="analysis",
    tags=["intro"],
)
```

This produces a run named `lead-maya-01-environment`. It validates its
arguments and rejects anything outside these:

| Field | Accepted values |
|---|---|
| `project` | `si-collection`, `si-eval`, `si-models`, `si-sandbox` |
| `job_type` | `analysis`, `collect`, `dataset`, `eval`, `setup`, `train` |
| `team` | `lead`, `study-a`, `study-b` |

Week 1: everyone uses `project="si-sandbox"` and `team="lead"`. Leaving `team`
unset fails validation.

---

## 5. The repo

What you need:

| Path | What it is |
|---|---|
| `notebooks/intro/` | Your week-1 notebook. This is where you work. |
| `src/si/` | The installed package. Imported as `si`. |
| `src/si/env/` | TextWorld wrapper, game generation, the `Observation` type |
| `src/si/agent/` | Agents and the intervention arms |
| `src/si/data/schema.py` | `TraceEvent` and `Outcome` — the shape of all project data |
| `src/si/tracking.py` | `init_run` and `use_dataset` |
| `configs/` | Hydra configs — environment difficulty tiers, study settings |
| `guide/` | Project documentation, including this guide |
| `scripts/` | Utility scripts called by the make targets |
| `tests/` | Test suite |

What you do not need this week:

| Path | What it is |
|---|---|
| `pods/study-a`, `pods/study-b` | Team workspaces. Used from week 2, when we split by study. |
| `data/`, `tw_games/` | Generated game files. Gitignored — never committed. |
| `outputs/` | Created automatically when you run an experiment. Gitignored. |
| `llm_cache/` | For cached LLM responses later. Empty for now. |
| `docs/` | Lead's private notes. Gitignored, not in the repo you cloned. |

One rule: **do not modify `src/si/data/schema.py`.** Every dataset we produce
depends on it. If your task suggests a change, raise it and it goes through a
separate PR.

---

## 6. Make commands

Run these from the repo root with your venv active.

| Command | What it does |
|---|---|
| `make install` | Install the package and dev dependencies into your venv |
| `make hooks` | Install the pre-commit hooks. Run once after cloning. |
| `make doctor` | Check your setup and report what is working or missing. Run this first if something seems wrong. |
| `make test` | Run the test suite with a mock LLM and W&B disabled. 99 pass, 3 skip. |
| `make lint` | Check code style with ruff. Notebooks are excluded, so your notebook code is never reformatted. |
| `make format` | Auto-fix formatting |
| `make paths` | Print every directory the project uses and where it resolves to |
| `make settings` | Print resolved settings, with secrets masked |
| `make smoke` | Quick end-to-end check that the basics work |
| `make data` | Generate all TextWorld games. ~3 hours. Do not run this week. |
| `make run EXP=lead/env_smoke` | Run a registered experiment. Add `ARGS='seed=2'` to override config values. |
| `make new-exp TEAM=study-a PERSON=maya NAME=branch_points` | Scaffold a new experiment. Week 2 onward. |

These exist but are not implemented yet. They print a message and exit cleanly —
that is expected, not a failure: `make toy`, `make eval-estimator`,
`make eval-policy`, `make reproduce`.

---

## 7. Submitting your work

Branch name is your name, a slash, then your notebook:

```bash
git checkout -b maya/01-environment
git add notebooks/intro/01_environment.ipynb
git commit -m "intro: environment walkthrough"
git push -u origin maya/01-environment
```

Then open a pull request on GitHub against `main`. The exact steps are also in
the last cell of your notebook.

Three things to get right:

**Leave your outputs in the notebook.** Plots, printed values, tables — the
saved outputs are the deliverable. Run every cell before committing. Do not
clear outputs.

**Commit from your laptop, not from Colab.** In Colab, use File → Download →
.ipynb, move the file into `notebooks/intro/` locally, then commit. This is so
the pre-commit hooks actually run.

**Commit only your own notebook.** Nothing else should appear in your diff. If
`git status` shows generated game files or anything under `outputs/`, stop and
ask — something is not being ignored correctly.

---

## 8. What done looks like

- Every cell in your notebook runs without error, top to bottom
- Every `# TODO` is completed
- The questions at the end are answered in the markdown cells below them
- One W&B run exists in `si-sandbox` under your name
- Your PR is open

Answer the questions in your own words based on what you actually saw. If your
numbers look strange, say so and say why you think that is. An honest "this
came out wrong and here is my guess as to why" is worth more than a clean answer
that papers over something you did not understand.

Use whatever tools help — documentation, an LLM, a coding assistant. The point
is that you understand what you produced and can explain it.

---

## 9. If you get stuck

In order:

1. `make doctor` — catches most setup problems
2. Re-read the markdown cell above the code that failed
3. Read the function in `src/si/` that it calls. The codebase is small and
   readable.
4. Ask in the channel. Include the full error, what you ran, and whether you are
   on Colab or local.

Setup problems are expected and are not a reflection of you. Some of this
tooling has never been run by anyone but me. If something is broken, you found a
real bug — report it.

---

## 10. Known issues

- Non-lead read access to the private `si-eval` W&B project has not been tested.
  Notebook 05 falls back to rebuilding its data locally, so this does not block
  anyone, but tell me if the download fails.
- The Colab token flow has not been tested end to end. The first person to run
  it is the test.
- Dependency versions are unpinned, so someone installing weeks from now may get
  different versions than someone installing today. Tell me if you hit an
  install failure.
