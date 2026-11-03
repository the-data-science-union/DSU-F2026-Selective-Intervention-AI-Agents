# Team Guide — Selective Intervention for AI Agents

How the team is organized, what the repo looks like, and what doing your part looks like day to day: picking up a task, writing code on your own branch, running experiments, finding your results, and opening a pull request with results and analysis. It ends with Task Set 1, the first week's work for each study team.

Read [`SETUP.md`](../SETUP.md) first: it is our member guide. This guide assumes your setup and smoke tests pass.

> Some file and command names may differ slightly from what's written here, because the repo was built in stages. If something doesn't match, `guide/working-model.md` and the repo itself are the source of truth. Mention the mismatch in `#help` so we can fix this guide.

---

> **Intro week:** your work is one notebook in `notebooks/intro/`. Sections 1-4 and 6 apply to
> you now. Section 5 (running experiments) and Section 8 (Task Set 1) start in Week 2, when the
> study teams split and `pods/` appears.

## 1. How the team is organized

**Two study teams**, each owning one of the project's two experiments from design to results, plus the research lead.

| | **Team A: Study A (branching)** | **Team B: Study B (micro-randomized)** |
|---|---|---|
| **The question** | When we pause a run and try each intervention from the *same moment*, which ones help, which hurt, and for which kinds of situations? | When a supervisor steps in at random moments *throughout* a run, how does the effect depend on *timing* and on what the agent was doing? |
| **The experiment** | Pick random branch points in agent runs; continue each branch under continue / reflect / roll back (/ restart); compare outcomes. Plus the ground-truth subset: a few dozen states replayed many times so the true effect is known. | At every few steps, a randomized supervisor intervenes with a small known probability; log every decision and its probability; analyze how effects change over the run. |
| **Models and analysis it owns** | Effect models (T-, X-, DR-learner, causal forest, the PyTorch network), scoring them against the ground truth, Qini curves, single-decision policy evaluation, the readable policy tree | Causal excursion effects (effects by time and context), rule-based failure detectors, the LLM-critic baseline, sequential policy evaluation |
| **Typical size** | 3 people (2 with four members) | 2 people |

**The research lead owns the shared core** that both studies run on: the environment interface, the agent loop, the model client (record / replay / mock), the experiment runner, the data schema, W&B tracking, and the GPU runs that collect the real data. Teams build *on top of* this core. If you need it to change, ask (§6.6).

**Within a team,** people take roles for each task set (for example, one writes the design doc while another writes the first functions). Roles rotate, so everyone touches design, code and analysis over the quarter.

**Everyone also has an individual mini-study:** a small question you own end to end, in `individual/<your-name>/`.

**Review partners:** each person has a review partner on the *other* team. They review one of your PRs each week, which is how both teams understand both studies.

---

## 2. The tools and how they connect

| Tool | What it's for | You use it to… |
|---|---|---|
| **GitHub** | Code, tasks, reviews | Pick up issues, push your branch, open PRs, review others' PRs |
| **Your laptop** | Writing code, running small experiments | Edit, test, run experiments in `mock` or `replay` mode |
| **Google Colab** | Free GPU when you need one | Train the PyTorch model, try a small live AI model, follow teaching notebooks |
| **The lead's GPU box** | Running the real AI agent at scale | Nothing directly: the lead runs data collection there and publishes the results |
| **Weights & Biases (W&B)** | Experiment results and datasets | See your runs and metrics, download datasets, compare models, build weekly reports. Conventions: [wandb.md](wandb.md) |
| **Discord** | Talking | Ask questions (`#help`), share W&B links, coordinate with your team |
| **Google Drive** | Slides, readings, meeting notes | Find the reading list, slides and notes |

How they link together:
- **Issue → branch → PR:** every task is a GitHub issue. You do it on a branch and open a PR that says `Closes #<issue number>`, so merging the PR closes the issue automatically.
- **Code → W&B:** every experiment run records the git commit it ran from, so any result can be traced to the exact code.
- **W&B → PR:** when a PR reports results, it links the W&B runs or report they came from.
- **GPU box → W&B → you:** the lead's collection runs publish datasets to W&B, and you download them by name and version. Data never travels through GitHub, Discord or Drive.

---

## 3. A tour of the repo

```
DSU-F2026-Selective-Intervention-AI-Agents/
├── README.md                 Short description and acknowledgements
├── SETUP.md                  Member setup guide
├── CONTRIBUTING.md           Rules for branches, PRs, reviews
├── Makefile                  Shortcuts: make test, make run, make data, ...
├── pyproject.toml            Package definition and dependencies
├── .env.example              Template for your personal .env (never commit .env)
├── .pre-commit-config.yaml   Automatic checks that run when you commit
├── .github/                  CI workflow (tests run on every push)
│
├── src/si/                   THE SHARED LIBRARY (installed as the `si` package)
│   ├── paths.py              Where every file lives (python -m si.paths)
│   ├── settings.py           Reads your .env (python -m si.settings)
│   ├── tracking.py           W&B helpers: init_run(), use_dataset()
│   ├── env/                  Environments: make_env("textworld", task_id)
│   ├── agent/                The agent loop, interventions (T0–T3), model client
│   ├── studies/              Study A and Study B code (teams build this)
│   ├── data/                 The trace schema and data-quality checks
│   ├── models/               Effect models (Estimator interface)
│   ├── policy/               Supervisor policies (Policy interface)
│   ├── eval/                 Effects with confidence intervals, Qini, policy evaluation
│   ├── analysis/             Failure detectors, figures
│   ├── integrations/         LangGraph supervisor (Week 9)
│   └── runner/               The experiment runner behind `make run`
│
├── configs/                  Settings files (YAML)
│   ├── config.yaml           Defaults for every run
│   ├── env/                  Environment settings (TextWorld difficulty, ALFWorld)
│   ├── llm/                  Model settings
│   ├── study/                Study A / B / ground-truth sizes
│   └── experiment/           ONE FILE PER EXPERIMENT, in a folder per team
│       ├── study-a/
│       └── study-b/
│
├── notebooks/intro/          INTRO WEEK: one notebook per member, your work goes here
│
├── pods/                     TEAM SANDBOXES from Week 2 on; `make new-exp` creates it
│   ├── study-a/
│   │   ├── experiments/      Scripts that experiment configs point to
│   │   ├── notebooks/        Exploration notebooks
│   │   ├── notes/            Working notes
│   │   └── results/          Results notes (markdown) and small figures
│   └── study-b/              (same layout)
│
├── individual/<your-name>/   Your mini-study
├── notebooks/                Teaching notebooks (N1–N7) and Colab starters
├── guide/                    Project overview, working model, team guide, W&B guide,
│                             study design docs, decisions, meeting notes
├── tests/                    Automated tests (run with make test)
├── scripts/                  One-off scripts (e.g. making the simulated dataset)
└── report/                   The final report
```

**Folders that exist on your computer but never in Git:** `.venv/` (your Python environment), `data/` (downloaded datasets), `tw_games/` (generated TextWorld games), `outputs/` (your run folders), `llm_cache/` (recorded model responses), `wandb/` (W&B's local files), `.env` (your keys).

**The three places code lives**, and the rules for each:

| Where | What goes there | Rules |
|---|---|---|
| `src/si/` | Code everyone relies on | Changes only through a reviewed PR **with tests**; the lead approves |
| `pods/<team>/` | Your team's experiments, notebooks, notes, results | Your team's space; still goes through PRs, but lighter review |
| `individual/<name>/` | Your mini-study | Yours; reviewed by your review partner |

Code usually starts in `pods/<team>/`. Once it works and the team relies on it, it moves into `src/si/studies/` (or `models/`, `eval/`, …) with tests. That move is called **promotion**.

---

## 4. What doing your part looks like

A typical task, start to finish:

1. **Pick up the issue.** Your task is a GitHub issue assigned to you on the project board. Read it, including its "definition of done". Comment on it if anything is unclear.
2. **Make a branch.**
   ```bash
   cd DSU-F2026-Selective-Intervention-AI-Agents && source .venv/bin/activate
   git checkout main
   git pull
   git checkout -b study-a/maya/branch-points      # <team>/<your-name>/<short-description>
   ```
3. **Write the code.** In `pods/<team>/` for exploration, or `src/si/...` if the issue says so. Write a test for anything in `src/si/` (in `tests/`).
4. **Check it locally.**
   ```bash
   make test        # all tests pass
   make lint        # style checks pass
   ```
5. **Run an experiment, if the task involves one** (§5). Note the W&B run link.
6. **Commit and push.** Small commits with clear messages:
   ```bash
   git add pods/study-a/ tests/test_branch_points.py src/si/studies/study_a.py
   git commit -m "study-a: add branch point sampling with tests"
   git push -u origin HEAD
   ```
   The pre-commit hooks run automatically. If they fix something (e.g. formatting), run `git add` and `git commit` again.
7. **Open the PR** (§6).
8. **Respond to review.** Push more commits to the same branch; the PR updates itself.
9. **Merge.** The lead merges study and shared code; teams can merge sandbox-only PRs once approved. After merging:
   ```bash
   git checkout main && git pull
   git branch -d study-a/maya/branch-points
   ```
10. **Demo it** at the weekly sync: one or two minutes showing what merged.

**Keep branches short-lived:** a few days, one task each. Long-running branches drift from `main` and become painful to merge. If `main` changed while you worked:
```bash
git checkout main && git pull
git checkout study-a/maya/branch-points
git merge main          # fix any conflicts, then commit
```

---

## 5. Running experiments

### 5.1 An experiment is a config file plus a run
Every experiment is described by one YAML file in `configs/experiment/<team>/`, which says what to run (a script and function), on what data, with which settings, and where to log it. Running it creates a run folder on your machine and a matching W&B run.

### 5.2 Create one
```bash
make new-exp TEAM=study-a PERSON=maya NAME=branch_points_check
```
This creates two files:
- `configs/experiment/study-a/branch_points_check.yaml`: the settings.
- `pods/study-a/experiments/branch_points_check.py`: a script with a `main(cfg, ctx)` function where your code goes.

Edit both. In the script, `ctx` gives you what you need: `ctx.paths` (where files live), `ctx.settings`, `ctx.run_dir` (your run's folder), `ctx.logger`, `ctx.wandb_run`, and `ctx.seed`. Return a dictionary of the numbers you want recorded:
```python
def main(cfg, ctx):
    ...
    return {"n_branches": 40, "mean_branch_step": 11.2}
```

### 5.3 Run it
```bash
make run EXP=study-a/branch_points_check
# change a setting for one run, without editing the file:
python -m si.run experiment=study-a/branch_points_check seed=2
```

### 5.4 Where the results go

| What | Where | Kept in Git? |
|---|---|---|
| The run folder: settings used, git commit, log, metrics | `outputs/<date>/<time>-<team>-<you>-<name>/` on your machine | No |
| The official record: metrics, settings, charts, logs | W&B, `si-sandbox` project (or the project your config names) | — |
| Datasets the run produced | W&B **artifacts** (only collection runs and dataset scripts make these) | No |
| Your write-up of what you found | `pods/<team>/results/<date>-<topic>.md` | **Yes** |
| Small figures for the write-up (PNG, under 500 KB) | `pods/<team>/results/figures/` | **Yes** |

Your run folder is your local scratch copy; W&B is where others look. If you want to keep a result, it must be in W&B and written up in a results note.

### 5.5 Where to run

| Situation | Where | Settings |
|---|---|---|
| Writing and testing study code, analysis, classical models | Laptop | `LLM_MODE=mock` (fake model) or `replay` (recorded runs) |
| Training the PyTorch model, trying a small live AI model | Colab with a GPU | Use the Colab first cell; `LLM_MODE=replay`, or a small model per the notebook |
| Real data collection with the full model | The lead's GPU box | The lead runs these |

Until real runs exist, study code can use the **random agent**, which picks a random valid command each step. It needs no AI model, so you can build and test the whole study pipeline on your laptop now and switch to the real agent later by changing one config line.

### 5.6 Using datasets
```python
from si.tracking import use_dataset

path = use_dataset(ctx.wandb_run, "sim-cate")  # latest version
path = use_dataset(ctx.wandb_run, "study-a", "frozen")  # the version for final results
```
W&B records which dataset version each run used.

### 5.7 Running in Colab
1. Open the notebook from Colab's **GitHub** tab, or start from `notebooks/_colab_first_cell.py`.
2. Run the first cell. It clones the repo, installs it, loads your keys from Colab Secrets, and sets paths under `/content/`.
3. Run experiments the same way: `!make run EXP=...`, or call the function directly.
4. **Colab files disappear when the session ends.** Results are safe in W&B. Copy anything else you need to Drive (set `SAVE_TO_DRIVE = True` in the first cell).
5. **Don't commit from Colab.** Download the notebook (File → Download → .ipynb), put it in `pods/<team>/notebooks/`, and commit from your laptop, so the pre-commit hooks strip outputs and check for secrets.

### 5.8 Rules for numbers that go in the report
A number can go in the final report only if it came from:
- a config committed on `main`,
- run with `make run`,
- using a dataset version marked `frozen`.

Exploration doesn't need to meet this bar; final results do.

---

## 6. Pull requests

### 6.1 Opening one
```bash
git push -u origin HEAD
gh pr create          # or click "Compare & pull request" on GitHub
```
Fill in the PR template:
- **What changed and why**, in two or three sentences.
- **`Closes #<issue>`**
- **How you tested it:** `make test` output, or the experiment you ran.
- **W&B link(s)**, if you ran anything.
- **Reviewers:** one teammate, your review partner on the other team (when it's their week), and the lead for anything in `src/si/` or `configs/study/`.
- **Checkboxes:** tests pass, no secrets, docs updated, large AI-written chunks noted.

Mark it **Draft** if it isn't ready, so you can get early feedback without anyone merging it.

### 6.2 A PR that reports results
When the PR's point is a finding, include a **results note** at `pods/<team>/results/<YYYY-MM-DD>-<topic>.md` with these sections:
1. **Question:** what you wanted to know.
2. **What I ran:** config path(s), commit, dataset name and version, W&B run or report links.
3. **Results:** a small table and one or two figures.
4. **What it means:** your interpretation in plain words.
5. **Caveats:** sample size, anything that might be wrong, what you didn't check.
6. **Next steps:** what you'd do next.

Negative and "nothing happened" results are welcome; write them up the same way.

### 6.3 CI
GitHub runs the checks automatically on every push to a PR: lint, tests, and the pre-commit checks. A red ✗ means something failed. Click **Details**, read the error, fix it locally, and push again. PRs only merge when CI is green.

### 6.4 Reviewing someone else's PR
- Pull their branch and try it: `gh pr checkout <number>`, then `make test` and run their experiment.
- Comment on specific lines with questions or suggestions. Be specific and kind.
- **Approve** when it works and makes sense, or **Request changes** with what's needed.
- Reviewing is part of the work, and a good way to learn the other study.

### 6.5 Merging
Merging uses **squash**: the PR becomes one commit on `main`. The lead merges anything touching `src/si/` or `configs/study/`.

### 6.6 Changing the shared core
The schema, `TextEnv`, the agent and model client, the `Estimator` / `Policy` interfaces, and the runner are used by both teams. If you need one changed:
1. Open an issue explaining what and why.
2. Make the change in a PR labeled **`interface-change`**, and tag the lead.
3. Don't change these quietly inside a study PR: the other team's code may break.

---

## 7. The weekly rhythm

| When | What |
|---|---|
| Start of the week | Pick up your issues from the board |
| During the week | Work on branches; open PRs early (Draft is fine); ask in `#help` when stuck for more than 30 minutes |
| Day before the sync | Get your PR open and green; review your partner's PR |
| **Weekly sync (60 min)** | 15 min: each team shows what merged · 30 min: teaching block (members take turns) · 15 min: next week's issues assigned |
| After the sync | Meeting notes kept by the lead; new issues on the board |

"A checkpoint is something merged." Saying "I'm working on it" isn't a checkpoint; "merged PR #14 with the branch-point sampler and tests" is.

---

## 8. Task Set 1: the first working week

Due before the next weekly sync. The goal is to understand the codebase and your study well enough to design it yourselves, and to get one small piece of real code reviewed and merged. **The team's main deliverable is a study design PR for the lead to approve.**

### 8.1 Everyone

| # | Task | Done when |
|---|---|---|
| E1 | Finish the member setup guide (`SETUP.md`) and all smoke tests; run `make run EXP=lead/env_smoke` | You've posted the W&B run link in `#help` |
| E2 | **Practice PR:** add yourself to `guide/team.md` (name, team, GitHub username, W&B username, one line on what you want to learn) | Merged. This is your practice run of branch → commit → push → PR → review → merge |
| E3 | **Explore:** play 3 TextWorld games yourself (`tw-play`, see the setup guide); run `python -m si.env --env textworld --task <id> --steps 15 --seed 0` on 3 tasks; read `guide/working-model.md` and §3 of this guide; skim `src/si/env/`, `src/si/agent/`, `src/si/data/schema.py` and `src/si/runner/` | You've written `pods/<team>/notes/<your-name>-first-look.md`: 5–10 bullets on how an agent could get stuck in these games, plus 3 questions about the codebase |
| E4 | **Reading:** the Week 2 list in `guide/project-overview.md`, plus your team's papers below | Ready to discuss at the sync |

### 8.2 Team A: Study A (branching)

**Reading:** [The Intervention Paradox](https://arxiv.org/abs/2602.03338) (the critic and intervention sections) · [Causal Inference for the Brave and True](https://matheusfacure.github.io/python-causality-handbook/landing-page.html) (heterogeneous treatment effects and meta-learner chapters) · [Künzel et al., meta-learners](https://arxiv.org/abs/1706.03461) (introduction and the T-/X-learner sections).

**Team PR: "Study A design + first functions"**

| # | Task | Suggested owner | Done when |
|---|---|---|---|
| A1 | **Design doc**, using the template in §8.4; the lead says where it goes | Person 1 (whole team contributes) | Covers every template section; the lead has commented |
| A2 | **Branch-point sampling:** `choose_branch_points(run_length, n_points, rng)` returns `n_points` distinct steps, one in the early half and one in the late half, never step 0 or the last step | Person 2 | Function plus tests (edge cases: short runs, fixed seed gives the same result) |
| A3 | **Arm assignment and budgets:** `assign_arms(arms, n_seeds)` gives the list of continuations for one branch point; `token_budget(...)` computes the per-arm budget so every arm gets the same number of tokens | Person 2 or 3 | Functions plus tests |
| A4 | **Compute estimate:** a short script (or notebook in `pods/study-a/`) computing the number of continuations and approximate agent steps for the planned sizes (about 500 tasks × 2 branch points × 3 arms, plus the ground-truth subset of about 70 states × 3 arms × 8 seeds) | Person 3 | Numbers in the design doc |
| A5 *(stretch)* | **Dry run with the random agent:** an experiment config `study-a/dryrun_random` that runs 5 tasks with the random agent, picks branch points with A2, continues each branch under T0 and T2 (roll back) using `env.replay`, and saves rows in the trace schema to the run folder | Anyone | It runs with `make run`, and the run folder contains the rows |

The functions go in `src/si/studies/study_a.py`, with tests in `tests/test_study_a.py`. The lead reviews them.

### 8.3 Team B: Study B (micro-randomized)

**Reading:** [Klasnja et al., micro-randomized trials](https://doi.org/10.1037/hea0000305) · [Qian et al., causal excursion effects with binary outcomes](https://arxiv.org/abs/1906.00528) (introduction and the definition of the effect) · [The Intervention Paradox](https://arxiv.org/abs/2602.03338) (critic section).

**Team PR: "Study B design + first functions"**

| # | Task | Suggested owner | Done when |
|---|---|---|---|
| B1 | **Design doc** `guide/studies/study-b.md`, using the template in §8.4 | Person 1 (both contribute) | Covers every template section; the lead has commented |
| B2 | **Decision points:** `is_decision_point(step, every=3, start=3)` | Person 2 | Function plus tests |
| B3 | **Randomized supervisor:** `sample_intervention(rng, p, arms, n_so_far, cap)` returns the chosen arm **and the probability it was chosen with**. It never exceeds `cap` interventions per run. | Person 2 | Tests check, over many draws with a fixed seed, that the intervention rate is close to `p`, the arms are roughly equally likely, the cap is respected, and the logged probabilities are correct |
| B4 | **Simulation:** given a range of run lengths, how many decision points and interventions does a run get on average, for `p` = 0.10, 0.15, 0.20? | Person 1 | A small table in the design doc |
| B5 *(stretch)* | **Dry run with the random agent:** an experiment config `study-b/dryrun_random` that runs 5 full episodes with the random agent and the randomized supervisor from B2–B3, and saves rows (including `rand_prob`) in the trace schema | Anyone | It runs with `make run`, and the run folder contains the rows |

The functions go in `src/si/studies/study_b.py`, with tests in `tests/test_study_b.py`. The lead reviews them.

### 8.4 Design doc template (both teams)

Write it in plain language: someone on the other team should understand it.

1. **The question:** what this study finds out, in two or three sentences.
2. **What we measure:** the effect in one sentence, then the formula from the project overview, with each symbol explained.
3. **Units and randomization:** what one "unit" is (a task? a branch point? a decision point?), what gets randomized, and with what probabilities.
4. **Interventions:** which arms (T0–T3), and how the token budget is kept equal.
5. **What gets logged:** which trace-schema fields you need, and any field that's missing (that becomes an `interface-change` request).
6. **Sizes and compute:** target numbers from the project overview, and your estimate (A4 or B4).
7. **How it uses the codebase:** which existing pieces you call (`make_env`, `env.replay`, the agent, the model client, the runner, the schema, `use_dataset`) and which new functions you'll write, with their signatures.
8. **Pseudocode:** the study loop in 15–30 lines.
9. **Tests:** what you'll test, and how you'll know the study code is correct before real data exists.
10. **Risks and open questions:** what could go wrong, and what you need the lead to decide.

### 8.5 How the team PR gets reviewed
1. Open it as a **Draft** early in the week, with the design doc started. This lets the lead comment on direction before you write much code.
2. Mark it **Ready for review** when A1–A4 (or B1–B4) are done and CI is green.
3. **Reviewers:** the lead (required) and one person from the other team.
4. The lead approves the design and the code, and merges. The approved design doc becomes the plan for your study.

---

## 9. Quick reference

| I want to… | Do this |
|---|---|
| See where files live | `python -m si.paths` |
| Check my settings (masked) | `python -m si.settings` |
| Get the games and data | `make data` |
| Try an environment by hand | `python -m si.env --env textworld --task <id> --steps 10` |
| Start an experiment | `make new-exp TEAM=<team> PERSON=<you> NAME=<name>` |
| Run it | `make run EXP=<team>/<name>` |
| Run tests / lint | `make test` / `make lint` |
| Start a task | `git checkout main && git pull && git checkout -b <team>/<you>/<desc>` |
| Open a PR | `git push -u origin HEAD && gh pr create` |
| Try someone's PR | `gh pr checkout <number>` |
| Get a dataset | `use_dataset(ctx.wandb_run, "<name>", "<alias>")` |
| Get help | `#help` with the command and the full error |
