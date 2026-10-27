# 0001: Repository layout, with a `src/si/` package

Status: accepted

## Context
The plan names nine code areas: `env`, `agent`, `studies`, `data`, `models`, `policy`, `eval`, `integrations` and `analysis`. If they were top-level Python packages, names like `data`, `models`, `env` and `eval` would clash with other libraries (`eval` is also a Python built-in).

## Decision
Put the code in one package, `si`, using a `src/` layout:

```
src/si/env/  src/si/agent/  src/si/studies/  src/si/data/  src/si/models/
src/si/policy/  src/si/eval/  src/si/integrations/  src/si/analysis/
```

Each maps one-to-one to the area of the same name in the project plan. Everything else lives outside the package: `pods/` and `individual/` (sandboxes), `notebooks/`, `configs/`, `guide/`, `report/`, `tests/`, `scripts/`.

## Why
- No name clashes: `from si.data import schema`.
- The `src/` layout means tests run against the installed package, not against whatever is in the working directory.
- Sandboxes (`pods/`, `individual/`) are kept apart from the shared system, so code only enters `src/si/` through a PR with tests and a buddy review.

## Consequences
Install with `uv pip install -e ".[dev]"` before running tests.
