# Contributing

## Getting set up

Read [SETUP.md](SETUP.md), then run `make smoke` to check the environment. For what the project
is measuring and why, see the [README](README.md) and
[results/FINAL_REPORT.md](results/FINAL_REPORT.md).

## Repo map

| Folder | What it is |
|---|---|
| `src/si/` | The shared system (one Python package, `si`). Enters only via PR with tests. |
| `results/` | Collected benchmarks, the leaderboard, and the final report. |
| `pods/` | Per-study workspaces: collection and training notebooks, plus run notes. |
| `notebooks/` | `intro/` holds five standalone walkthroughs of the core mechanics. |
| `configs/` | Hydra configs for environments, studies and experiments. |
| `tests/` | The test suite (runs in CI, fully offline). |
| `scripts/` | Data generation, notebook generation, result rendering, validation. |
| `.github/` | CI and results-rendering workflows. |

### The `src/si/` packages

The package is `si` under `src/`, so names like `data`, `models`, `env` and `eval` don't clash
with other libraries (`from si.data import ...`).

| Package | Contents |
|---|---|
| `si/env/` | TextWorld generator, ALFWorld wrapper, replay |
| `si/agent/` | ReAct loop, intervention arms, LLM client |
| `si/studies/` | Branching, micro-randomized and ground-truth drivers |
| `si/data/` | Trace schema, partitioning, resumable collection |
| `si/models/` | Shared features and effect-estimator contracts |
| `si/policy/` | Policy contracts and baselines |
| `si/eval/` | Leaderboard schema, validation, scoring |
| `si/integrations/` | LangGraph supervisor packaging (planned) |
| `si/analysis/` | Failure detectors, figures (planned) |

## Branches and pull requests

Branch names: `<topic>/<short-desc>`, or `chore/<desc>` for housekeeping.

Never commit directly to `main`. Open a PR; it needs passing CI.

PR checklist:
- [ ] Tests pass (`make test`) and lint is clean (`make lint`)
- [ ] No secrets in the diff
- [ ] Docs updated

**Shared interfaces** — the trace schema, `TextEnv`, `Estimator`, `Policy`, the runner and the
leaderboard schema — are used by every notebook in `pods/`. Changing one can break work that is
already merged, so change it in its own PR labelled **`interface-change`** rather than quietly
inside a larger change.

**Numbers that go in the report** must come from a config committed on `main` and run through
`make run`. Exploration doesn't need to meet that bar; reported results do.

## Commit messages

Short, imperative. Explain why the change is needed, not what the diff shows.

## Tests and lint

```bash
make test     # pytest, offline (LLM_MODE=mock, WANDB_MODE=disabled)
make lint     # ruff check and format check
make format   # fix formatting
make hooks    # once, after install: enables the pre-commit checks
```

Tests must not need a GPU, a model server or the network. Use `LLM_MODE=mock`.

## No secrets

Never commit tokens, API keys or a real `.env` — only `.env.example`, with placeholders.
Deleting a key in a later commit does not remove it from Git history, so a leaked key has to be
rotated at the provider.
