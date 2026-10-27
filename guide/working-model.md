# How we work in this repo

Plain-language guide to the day-to-day mechanics. For the team structure, the weekly rhythm and
Task Set 1, see [team-guide.md](team-guide.md).

## One repo, branches and pull requests

Everyone works in this one repository. No forks. You make a branch, push it, and open a pull
request (PR); someone reviews it; it gets merged into `main`.

`main` always passes CI. That is the rule that keeps the repo usable: if `main` is broken,
everyone is blocked.

Branch names say who is doing what:

| Pattern | Example |
|---|---|
| `<team>/<name>/<desc>` | `study-a/maya/branch-points` |
| `indiv/<name>/<desc>` | `indiv/maya/trace-features` |
| `chore/<desc>`, `docs/<desc>` | `chore/bump-ruff` |

Keep branches short-lived: one task, a few days. Long branches drift from `main` and become
painful to merge.

## Where code goes

| Where | What | Review |
|---|---|---|
| `src/si/` | The shared library everyone relies on | PR **with tests**; the lead approves |
| `pods/<team>/` | Your team's experiments, notebooks, notes, results | PR, lighter review by a teammate |
| `individual/<name>/` | Your mini-study | PR, reviewed by your review partner |

Notebooks **import** `si`; they never copy code out of it. If you find yourself pasting a
function between notebooks, that is the signal to move it into `src/si/` with a test.

Code usually starts in `pods/<team>/`, and once the team relies on it, moves into
`src/si/studies/` (or `models/`, `eval/`, …) with tests. That move is called **promotion**.

## An experiment is a config plus a run

```bash
make new-exp TEAM=study-a PERSON=maya NAME=branch_points   # creates the config and the script
make run EXP=study-a/branch_points                         # runs it
make run EXP=study-a/branch_points ARGS='seed=2'           # override a setting for one run
```

`make new-exp` creates two files: the settings
(`configs/experiment/<team>/<name>.yaml`) and the script
(`pods/<team>/experiments/<name>.py`) with a `main(cfg, ctx)` function where your code goes.

Every run produces:
- a **run folder** on your machine, `outputs/<date>/<time>-<team>-<you>-<name>/`, holding the
  resolved config, the git commit it ran from, the log and the metrics;
- a matching **W&B run**, which is where everyone else looks.

Your run folder is local scratch. If you want a result to count, it has to be in W&B and written
up in a results note (see below).

## Where experiments run

| Situation | Where | Settings |
|---|---|---|
| Writing and testing study code, analysis, classical models | Your laptop | `LLM_MODE=mock` or `replay` |
| Training the PyTorch model, trying a small live model | Colab with a GPU | the Colab first cell |
| Real data collection with the full model | The lead's GPU box | the lead runs these |

The same code runs everywhere; only the settings change. Until real agent runs exist, use
`agent: random`, which picks a valid command at random and needs no model. You can build and
test an entire study pipeline on your laptop that way, then switch to the real agent by changing
one config line.

## How data moves

Data is collected on the GPU box, published as a **W&B artifact**, and downloaded by name and
version:

```python
from si.tracking import use_dataset

path = use_dataset(ctx.wandb_run, "sim-cate")  # newest version
path = use_dataset(ctx.wandb_run, "study-a", "frozen")  # the version used for final results
```

Never pass data files around in Discord or Drive, and never commit them. W&B records which
version each run used, which is how any number traces back to its data.

## Environments

```python
from si.env import make_env, list_tasks

list_tasks("textworld", split="easy")
with make_env("textworld", "easy/task_1000") as env:
    observation = env.reset()
```

Try one by hand: `python -m si.env --env textworld --task easy/task_1000 --steps 10`.

Both environments are deterministic given the game file, which is why `env.replay(actions)`
restores an exact earlier state. That replay is the mechanism Study A's branching depends on.

## Results notes

When a PR's point is a finding, write it up at
`pods/<team>/results/<YYYY-MM-DD>-<topic>.md` using
[pods/_results_template.md](../pods/_results_template.md): the question, what you ran (config,
commit, dataset version, W&B links), the results, what it means, caveats, and next steps.

Negative and "nothing happened" results are welcome. Write them up the same way.

## Promotion and shared interfaces

The schema, `TextEnv`, the agent and model client, the `Estimator` and `Policy` interfaces and
the runner are used by both teams. To change one:

1. Open an issue saying what and why.
2. Make the change in a PR labelled **`interface-change`**, and tag the lead.
3. Don't change them quietly inside a study PR: the other team's code may break.

## Rules for numbers that go in the report

A number can appear in the final report only if it came from:
- a config committed on `main`,
- run through `make run`,
- using a dataset version marked `frozen`.

Exploration doesn't need to meet that bar. Final results do.

## When something breaks

| Symptom | Try |
|---|---|
| "File not found" | `python -m si.paths` — shows every directory and whether it exists |
| Wrong mode or missing key | `python -m si.settings` — shows your settings, secrets masked |
| Setup seems wrong | `make smoke` |
| Missing games or data | `make data` |
| Still stuck after 30 minutes | `#help`, with the command you ran and the full error |
