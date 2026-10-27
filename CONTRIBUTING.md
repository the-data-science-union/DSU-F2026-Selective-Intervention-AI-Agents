# Contributing

## Start here

- [ ] Read [SETUP.md](SETUP.md) and set up your accounts and environment.
- [ ] Run the smoke tests (`make smoke`) and post "✅ all passed" or the error in `#help`.
- [ ] Read [guide/team-guide.md](guide/team-guide.md): how the teams work and your first week's tasks.
- [ ] Read the Week 2 reading list in [guide/project-overview.md](guide/project-overview.md).
- [ ] Add yourself to [guide/team.md](guide/team.md). That PR is your practice run through the
      whole workflow.
- [ ] Pick up your first issue (look for `good-first-issue` or your team's label).

## Repo map

| Folder | What it is |
|---|---|
| `src/si/` | The shared system (one Python package, `si`). Enters only via PR with tests and a buddy review. |
| `pods/` | The two study teams' sandboxes (`study-a/`, `study-b/`): experiments, notebooks, notes, results. |
| `individual/` | Each member's mini-study (`individual/<name>/`). Must log to W&B and be reproducible by the end. |
| `notebooks/` | Teaching notebooks N1-N7 and Colab starters. |
| `configs/` | Hydra-style YAML configs for environments, studies and the model. |
| `guide/` | Member-facing docs: team guide, working model, project overview, study design docs, decisions, meeting notes. |
| `report/` | The final report. |
| `tests/` | The test suite (runs in CI). |
| `scripts/` | Helper scripts (e.g. the smoke tests). |
| `.github/`, `.devcontainer/` | CI, issue and PR templates; the Codespaces setup. |

### The `src/si/` packages

The package is `si` under `src/`, so names like `data`, `models`, `env` and `eval` don't clash with other libraries (`from si.data import ...`).

| Package | Contents |
|---|---|
| `si/env/` | TextWorld generator, ALFWorld wrapper, replay |
| `si/agent/` | ReAct loop, interventions, LLM client, LLM critic |
| `si/studies/` | Branching, micro-randomized, ground-truth drivers |
| `si/data/` | Trace schema, parser, QA |
| `si/models/` | Features, risk model, effect estimators, PyTorch model |
| `si/policy/` | Baselines, uplift-greedy, DR policy tree |
| `si/eval/` | ATEs, excursion effects, ground-truth scoring, Qini, off-policy evaluation |
| `si/integrations/` | LangGraph supervisor package |
| `si/analysis/` | Failure detectors, figures |

See [guide/decisions/0001-repo-layout.md](guide/decisions/0001-repo-layout.md) for why.

## How we work

**Weekly sync (60 minutes):** 15 min checkpoint demos · 30 min teaching block (rotating presenter from Week 4) · 15 min next week's tasks as GitHub issues.

**A checkpoint is something merged**, not a status update. If a number appears in the report, the code is in Git and the command is in the Makefile.

**Buddy pairs** across pods review each other's PRs.

## Branches and pull requests

Branch names:
- `pod/<pod>/<short-desc>`, e.g. `pod/p3/xlearner-baseline`
- `indiv/<name>/<short-desc>`
- `chore/<desc>` and `guide/<desc>` for housekeeping

Never commit directly to `main`. Open a PR; it needs one approval and passing CI.

PR checklist (also in the PR template):
- [ ] Tests pass (`make test`) and lint is clean (`make lint`)
- [ ] No secrets in the diff
- [ ] Docs updated
- [ ] Buddy reviewer tagged
- [ ] Large AI-generated chunks are noted in the description

**Sandbox to `src/`:** an idea starts in `pods/<team>/` (or `individual/`), shows a result on the W&B leaderboard, then moves into `src/si/` with tests through a PR. The sandbox mess doesn't reach the shared code. That move is called **promotion**.

**Results notes.** When a PR reports a finding, write it up at `pods/<team>/results/<YYYY-MM-DD>-<topic>.md` using [pods/_results_template.md](pods/_results_template.md), with small figures in `pods/<team>/results/figures/`. Negative results are welcome.

**Shared interfaces** (the trace schema, `TextEnv`, `Estimator`, `Policy`, the runner, W&B tracking) are the lead's. To change one, open an issue, then a PR labelled **`interface-change`** tagging the lead. Don't change them quietly inside a study PR: the other team's code may break.

**Numbers that go in the report** must come from a config committed on `main`, run through `make run`, using a dataset version marked `frozen`. Exploration doesn't need to meet that bar; final results do.

## Commit messages

Short, imperative, with a type prefix: `feat:`, `fix:`, `docs:`, `chore:`, `test:`, `ci:`. Example: `feat: add T-learner estimator`. Keep commits small and focused.

## How we work

[guide/working-model.md](guide/working-model.md) explains the day-to-day mechanics: experiments,
where runs and results go, how data moves, and what to try when something breaks.
[guide/team-guide.md](guide/team-guide.md) covers the team structure and the weekly rhythm.

## Tests and lint

Inside the activated environment:
```bash
make test     # pytest, offline (LLM_MODE=mock, WANDB_MODE=disabled)
make lint     # ruff check and format check
make format   # fix formatting
make hooks    # once, after install: enables the pre-commit checks
```
The pre-commit hooks run automatically when you commit. If one fixes something (usually
formatting), `git add` the change and commit again.
Tests must not need a GPU, a model server or the network. Use `LLM_MODE=mock`.

## AI assistants

Allowed. Understand what you submit, never paste secrets into an assistant, and mention large AI-written chunks in your PR.

## No secrets

Never commit tokens, API keys, server addresses or a real `.env`. Only `.env.example`, with placeholders. If you commit one by accident, tell the lead right away so it can be rotated; deleting it in a later commit does not remove it from Git history.
