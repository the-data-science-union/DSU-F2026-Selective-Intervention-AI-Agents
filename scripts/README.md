# scripts/

One-off and operational tooling. Nothing here is imported by `si`; each file is run directly.
Anything a study depends on at runtime lives in `src/si/`, not here.

## Before you collect

| Script | What it does |
|---|---|
| `check_llm.py` (`make check-llm`) | Five checks on the model endpoint: env vars set, URL reachable, key valid, model served, a real completion round-trips. Run it first when anything looks wrong. |
| `preflight.py` (`make preflight STUDY=… NB=…`) | **Run this before any unattended collection.** Checks every layer a run depends on, together: the notebook's per-task seed and placeholder state, seed distinctness *and* stability across processes, the endpoint plus its 429 retry, games on disk, and the driver/member-function contract. Exits 1 on any failure so a launcher can gate on it. |

`preflight.py` exists because fixing one layer at a time surfaced a new error six times in a row
on 2026-11-28, and because a run once died two seconds after launch on a bad assertion while its
PID sat there looking healthy for 2.5 hours. A live process is not a running job.

## After you collect

| Script | What it does |
|---|---|
| `validate_set.py` | `python scripts/validate_set.py <study> <results-dir> [n_tasks]`. Two halves: **structure** (schema exact, task count, duplicates, token sanity, invalid-action rate in range) and **design integrity** (did the randomization actually vary). Run it on your own set before opening a PR. |
| `pool_collections.py` | Combine the three per-member sets into one dataset once all three have landed. |

The design half exists because a full Study B set once passed every structural check and was
still unusable: a constant RNG seed collapsed 66 runs onto 2 intervention steps, with no error
anywhere. Structural checks ask whether rows are well formed; a randomized design also needs to
know whether the randomization varied. Read the comments in that file before adding a check —
one earlier check *failed a valid set* by comparing treated against never-treated runs, which is
length-biased by construction in a micro-randomized trial.

## Notebook generation

| Script | What it does |
|---|---|
| `make_collection_notebooks.py` (`make notebooks`) | Generates all six collection notebooks. **Edit this, never the notebooks** — they are build output. |
| `protect_executed_notebooks.py` | Runs automatically after generation. Restores any notebook whose committed outputs regeneration would have stripped, while carrying over generated-code fixes. It exists because regeneration silently reverted a merged member set three times. |

## Data and environment

| Script | What it does |
|---|---|
| `make_data.py` (`make data`) | Download ALFWorld, generate the TextWorld task set, sanity-check the games. |
| `make_sim_cate.py` | Generate the `sim-cate` Parquet with known per-row effects, for building analysis on a laptop. |
| `new_experiment.py` (`make new-exp`) | Scaffold a config + script pair from templates. |
| `install_sitecustomize.py` (`make doctor`) | Repair the macOS iCloud hidden-`.pth` import failure. |
| `smoke.sh` | Quick end-to-end shakeout. |
