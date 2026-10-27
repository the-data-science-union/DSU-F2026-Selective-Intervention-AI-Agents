# Team sandboxes

Two study teams, each owning one of the project's two experiments end to end. The research lead
owns the shared core in `src/si/` that both studies run on.

| Team | Folder | Owns |
|---|---|---|
| Team A · Study A (branching) | [study-a/](study-a/) | The branching study, the ground-truth subset, effect models, ground-truth scoring, Qini, single-decision policy evaluation, the policy tree |
| Team B · Study B (micro-randomized) | [study-b/](study-b/) | The micro-randomized study, causal excursion effects, rule-based failure detectors, the LLM-critic baseline, sequential policy evaluation |
| Lead | — | The shared core: `src/si/env/`, `src/si/agent/`, `src/si/runner/`, `src/si/data/schema.py`, `src/si/tracking.py`, `src/si/paths.py`, `src/si/settings.py`, and the GPU data collection |

Full details, including the weekly rhythm and Task Set 1: [guide/team-guide.md](../guide/team-guide.md).

## What goes in a team folder

| Subfolder | What goes there |
|---|---|
| `experiments/` | The scripts your experiment configs point at (`configs/experiment/<team>/*.yaml`) |
| `notebooks/` | Exploration notebooks. Outputs are stripped automatically when you commit |
| `notes/` | Working notes, including your first-look notes |
| `results/` | Results notes (`<YYYY-MM-DD>-<topic>.md`), written up from a W&B run |
| `results/figures/` | Small figures for those notes (PNG, under 500 KB) |

Start an experiment with `make new-exp TEAM=study-a PERSON=<you> NAME=<name>`, which creates
the config and the script together.

## Rules

- This is your team's space: PRs still apply, but review is lighter than for `src/si/`.
- Anything in `src/si/` or `configs/study/` needs a PR **with tests**, reviewed by the lead.
- Changing a shared interface (the schema, `TextEnv`, `Estimator`, `Policy`, the runner) needs a
  PR labelled `interface-change`, so the other team's code doesn't break silently.
- Never commit data, game files or run outputs. Datasets live in W&B; see
  [guide/working-model.md](../guide/working-model.md).
- A results note is how a finding becomes part of the project. Template:
  [_results_template.md](_results_template.md).

Code usually starts here and moves into `src/si/studies/` (or `models/`, `eval/`, …) with tests
once the team relies on it. That move is called **promotion**.
