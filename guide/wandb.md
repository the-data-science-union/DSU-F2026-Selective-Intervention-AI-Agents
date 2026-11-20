# Weights & Biases

W&B is where experiment results live. Your run folder under `outputs/` is a local scratch copy; W&B is the official record and the place other people look. If a number ends up in the report, it came from a W&B run.

The lead sets up the team and the projects. You need an account, an API key in `.env`, and this page.

Setup steps are in [`../SETUP.md`](../SETUP.md) §1. Conventions here are enforced in code by [`../src/si/tracking.py`](../src/si/tracking.py), so a typo fails fast rather than landing a mislabelled run.

## 1. Where things live

Entity (team): **`selective-intervention`** — set as `WANDB_ENTITY` in your `.env`.

| Project | What goes in it |
|---|---|
| `si-sandbox` | **Default.** Anything you're still working on. Keep runs here until a result is worth sharing. |
| `si-collection` | Agent data collection (the lead's GPU runs) |
| `si-models` | Model training and sweeps |
| `si-eval` | Evaluation runs, leaderboards, **and every shared dataset** |

## 2. You usually don't call W&B yourself

The experiment runner starts and finishes the W&B run for you. Write the config, and the run is named, tagged, logged and closed automatically:

```yaml
# configs/experiment/study-a/my_thing.yaml
name: my_thing
team: study-a          # study-a | study-b | lead
person: yourname           # your first name, lowercase
wandb:
  project: si-sandbox  # si-collection | si-models | si-eval | si-sandbox
  job_type: analysis   # collect | train | eval | analysis | dataset | setup
  group: null          # set this to compare runs side by side
tags: [wk5]            # your team is always added automatically
```

```bash
make run EXP=study-a/my_thing
```

The run appears as **`study-a-yourname-my_thing`**, tagged `study-a`, with the whole config, the git commit, your platform and your seed attached. Inside your script, `ctx.wandb_run` is the live run, and whatever dict you return becomes its summary metrics.

If W&B is unavailable or you set `WANDB_MODE=disabled`, the run still executes and still writes `outputs/<date>/<run>/` — tracking failure never costs you an experiment.

Calling it directly (for a notebook or a one-off script):

```python
from si.tracking import init_run

run = init_run(
    team="study-a",
    person="yourname",
    desc="xlearner-embeddings",
    project="si-models",
    job_type="train",
    group="estimator-comparison",
    config={"dataset": "sim-cate:v1", "lr": 1e-3},
)
run.summary.update({"pehe": 0.081})
run.finish()
```

## 3. Conventions

| Field | Rule | Example |
|---|---|---|
| Run name | `<team>-<person>-<desc>`, built for you from the config | `study-a-yourname-branch_points` |
| Team | `study-a`, `study-b` or `lead` — always added as a tag | `study-a` |
| Project | One of the four above; default `si-sandbox` | `si-models` |
| `job_type` | `collect` · `train` · `eval` · `analysis` · `dataset` · `setup` | `train` |
| Group | The experiment a run belongs to; set it to get a leaderboard | `estimator-comparison` |
| Tags | Week and study where useful; team is automatic | `wk7`, `study-a` |
| Config | Everything needed to rerun it: settings, dataset name **and version**, feature set | `{"dataset": "sim-cate:v1", "lr": 1e-3}` |

**Always log the dataset version you used** — `use_dataset()` records it automatically, or put it in `config`. That is how a number in the report is traced back to its data.

**Commit before a run whose result you might report.** The runner records the commit hash and warns loudly when the working tree is dirty; results from uncommitted code can't be reproduced.

**Never log** API keys or tokens, the model server address, or full raw traces. Traces go into a dataset artifact once; log summaries and a small sample.

## 4. Datasets

Shared datasets are W&B **artifacts** in `si-eval`. Never commit a dataset to Git, and never pass one around on Discord or Drive.

```python
from si.tracking import use_dataset

path = use_dataset(ctx.wandb_run, "sim-cate")  # newest version
path = use_dataset(ctx.wandb_run, "study-a", "frozen")  # the version for final results
```

Downloads land under `data/artifacts/<name>/<alias>/` (see `make paths`), so repeated runs reuse one copy.

- Every upload creates a new version `v0`, `v1`, …; the alias `latest` follows the newest.
- When the preregistered analysis begins, a version is marked **`frozen`**. From then on, report numbers only from `:frozen`.
- Each artifact page shows which runs produced and used it — that's your lineage trail.

| Artifact | Available |
|---|---|
| `sim-cate` | now — simulated data with known true effects |
| `toy-runs` | Week 3 |
| `study-a-dry`, `study-b-dry` | Week 4 |
| `study-a`, `ground-truth` | Week 5 |
| `study-b` | Week 6 |

## 5. Comparing runs

Set the same `group` on every run you want compared, then in that project open the **Runs** table, filter by `group`, pick your columns, sort, and **save the view**. That is the whole leaderboard mechanism — `group` is the only thing you have to remember.

### Keeping your pod's runs together

From a notebook, pass your pod's team code. Pod A is `study-a`, Pod B is `study-b` — the code is the study your pod owns, not the word "pod".

```python
from si.intro import start_run

run, log = start_run("yourname", "A9-branch-points", team="study-a")
```

That one argument does three things: it prefixes the run name (`study-a-yourname-A9-branch-points`), adds `study-a` as a tag, and sets the group to `study-a-A9-branch-points`. So everyone in your pod working the same task lands in the same group automatically — nobody has to agree on a name first. Filter a project by the team tag to see just your pod's runs.

Pass `group=` yourself only when you want something different, e.g. comparing several tasks:

```python
run, log = start_run("yourname", "A9", team="study-a", group="estimator-comparison")
```

Through `make run`, the same thing comes from the config instead — `team:` in the experiment file, and `wandb.group` when you want one.

For browsing agent behaviour in the browser, log a small sample rather than everything:

```python
import pandas as pd, wandb

run.log({"trace_sample": wandb.Table(dataframe=pd.read_parquet(path).head(300))})
```

## 6. Colab and the GPU box

**Colab:** put your key in Colab Secrets (the key icon) as `WANDB_API_KEY`, then:

```python
from google.colab import userdata
import wandb

wandb.login(key=userdata.get("WANDB_API_KEY"))
```

**GPU box:** `wandb login` once over SSH. On a flaky connection, set `WANDB_MODE=offline` for long jobs and upload afterwards with `wandb sync wandb/offline-run-*`.

**Tests and CI** run with `WANDB_MODE=disabled` and need no key. Use the same when you just want a run to execute without being recorded.

## 7. Check it works

- [ ] You appear under **Members** on the `selective-intervention` team.
- [ ] `WANDB_API_KEY` and `WANDB_ENTITY` are in your `.env` (never committed).
- [ ] `make settings` shows `wandb_entity selective-intervention`.
- [ ] `make run EXP=lead/env_smoke` produced a run under your own name in `si-sandbox`.
- [ ] `make test` passes offline.

Stuck? Post the error in `#help`.
