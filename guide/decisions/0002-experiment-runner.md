# 0002: One experiment runner, one entry point

Status: accepted

## Context
Every member needs to run experiments on a laptop, in Colab, and on the lead's GPU box, and every result has to be traceable back to the code and data that produced it. Left to itself, each person writes their own script with its own argument parsing, its own output folder, its own seeding and its own W&B call. Six months later nobody can tell which code produced a number, and run folders are laid out six different ways.

The project also has a hard requirement the plan calls out: if a number appears in the report, the code is in Git and the command is in the `Makefile`.

## Decision
One entry point, `python -m si.run` (wrapped by `make run EXP=<team>/<name>`), and one function, `si.runner.core.run_experiment`.

An experiment is a plain function with a fixed signature:

```python
def main(cfg, ctx) -> dict:   # returns summary metrics
```

`cfg` is the Hydra-composed config; `ctx` is a `RunContext` carrying `paths`, `settings`, `run_dir`, `logger`, `wandb_run` and `seed`. The runner owns everything around that call:

- **Validation** of `team`, `person` and `entrypoint` before anything starts, with a message saying how to fix it.
- **A run folder** `outputs/<date>/<time>-<team>-<person>-<name>/` holding `config.yaml`, `meta.json`, `metrics.json` and `run.log`.
- **Provenance** in `meta.json`: git commit, whether the tree was dirty, Python version, platform, hostname, Colab flag, seed and masked settings.
- **Seeding** of `random`, `numpy` and `torch` before the experiment runs.
- **Logging** to both the console and `run.log`.
- **A matching W&B run** named `<team>-<person>-<name>`, always tagged with the team.
- **Failure recording**: on an exception, `meta.json` gets `status: failed` and the error, the W&B run closes with a non-zero exit code, and the exception is re-raised.

An `entrypoint` is either a built-in name registered with `@builtin` (e.g. `env_smoke`), or `path/to/file.py:function`. Team folders contain hyphens and so can't be imported as packages; team entrypoints are loaded from the file path with `importlib`.

Two deliberate Hydra settings: `hydra.job.chdir: false`, so relative paths behave the same whether you run an experiment or import the code, and Hydra's own output directory disabled, because the runner creates run folders.

## Why
- **One way to run anything** means one place to fix a bug in seeding, provenance or logging, and one layout for every run folder on every machine.
- **Returning a dict** is the smallest possible contract. Returning anything else is a `TypeError`, so a run cannot silently record nothing.
- **Config, not flags.** Every setting is in a YAML file that gets saved next to the results and logged to W&B, so a run can be reproduced from its own output.
- **Tracking is best-effort, never load-bearing.** Every W&B call is wrapped; a failure downgrades to a warning and the experiment continues. Losing an hour of GPU time to a network error would be absurd.
- **The dirty-tree warning** is how we keep the "numbers come from committed code" rule honest without blocking anyone's work.

## What we gave up
- An experiment can't choose its own output layout or argument style. That is the point, but it does mean a script written outside this convention needs a small `main(cfg, ctx)` wrapper to run through the runner.
- Loading team entrypoints by file path rather than by import means they aren't type-checked or importable as modules, and an error inside one surfaces at run time.

## Consequences
- `make new-exp TEAM=… PERSON=… NAME=…` scaffolds a matching config and script, so the convention is the path of least resistance.
- `team` and `person` are required in every experiment config; the runner refuses to start without them.
- The deprecated `pod` field and the old `p1`–`p5` codes still resolve, with a `DeprecationWarning` (see [0003-study-teams.md](0003-study-teams.md)).
