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

Each task checks one piece of the machinery the studies need: running an agent, rewinding it,
spotting the moments worth intervening at, recording what happened, and measuring whether an
intervention helped.

| # | Notebook | What it checks |
|---|---|---|
| 01 | `01_environment` | **Running the agent.** Nobody has watched this run yet. Run a random agent, record every move, plot episode length, how many commands it can choose from, and whether the score moves. You become the person who can describe what a run looks like. |
| 02 | `02_replay` | **Rewinding.** Study A rewinds a run and tries a different intervention. We re-run the move list rather than saving snapshots. Test whether that lands in the same state, across difficulties, seeds and rewind distances. If it does not, Study A has a design problem. |
| 03 | `03_stalls` | **Choosing the moment.** Intervening only makes sense where the agent is in trouble. Look at score over time across 20 episodes, write a function that flags stalls, measure how often it fires. No right answer: you propose a definition and show how it behaves. |
| 04 | `04_trace_schema` | **Recording it.** Every future experiment writes rows in one fixed format that has never been filled from a real run. Fill every column, picking a random arm each move (recorded, not applied). The real output is the columns you could not fill. |
| 05 | `05_estimating_effects` | **Measuring the effect.** Before trusting "this helped by this much" on real data, check the method on fake data where the answer is known. Estimate the effects by comparing averages across arms. It may not come out clean; working out why is the task. |

All five live in `notebooks/intro/`.

**If you have notebook 05:** it pulls a dataset from W&B, and if that download
fails it rebuilds the same data locally instead. Either way the notebook runs,
so you are not blocked. Mention it if the download fails, as that tells me
about a permissions problem.

---

## 3. Setup

### Pick how you want to work

You need a copy of the repo on your own computer either way, because that is where you commit
from. The only question is where you *run* the notebook.

**Option 1: run it on your laptop.** Recommended. Do the local setup below and nothing else.
Everything in week 1 runs on a CPU in seconds, so there is nothing to gain from a GPU.

**Option 2: run it in Google Colab.** Pick this if you would rather not install Python on your
machine, or your laptop struggles. You still need the local setup for committing, plus a GitHub
token so Colab can download the code.

Rough time either way: 20 minutes for setup, then 2 to 3 hours for the task. If the setup takes
longer than that, stop and ask rather than grinding at it.

Checklist before you start the notebook:

- [ ] Repo cloned on your laptop and `python -c "import si"` prints `ok`
- [ ] W&B account created on our instance, and I have added you to the project
- [ ] Your W&B key pasted into `.env`
- [ ] (Colab only) `GH_TOKEN` and `WANDB_API_KEY` saved as Colab secrets

### Local setup

macOS or Linux. On Windows, use WSL2 or work in Colab.

```bash
# 1. Install uv, the tool that manages Python versions and packages for this project.
curl -LsSf https://astral.sh/uv/install.sh | sh
# Close the terminal and open a new one, so `uv` is on your PATH.

# 2. Get the code.
git clone https://github.com/the-data-science-union/DSU-F2026-Selective-Intervention-AI-Agents.git
cd DSU-F2026-Selective-Intervention-AI-Agents

# 3. Create an isolated Python 3.11 environment, so this project's packages
#    cannot clash with anything else on your machine.
uv venv --python 3.11
source .venv/bin/activate

# 4. Install the project and everything it needs. Takes about 35 seconds.
uv pip install -e ".[dev]"

# 5. Create your private settings file and put your W&B key in it (section 4).
cp .env.example .env

# 6. Install the checks that run automatically when you commit.
make hooks
```

Then confirm it worked:

```bash
python -c "import si; print('ok')"
```

If that prints `ok`, you are done. If it fails, run `make install` again, which fixes the usual
causes.

**Fill in `.env`.** Open it and set your W&B key. The rest of the file can stay as it is;
nothing in week 1 uses the other values.

```
WANDB_API_KEY=<your key from section 4>
```

`.env` is gitignored, so it never gets committed. Do not paste its contents anywhere.

**Open the notebook.** From the repo root, with the environment active:

```bash
jupyter notebook notebooks/intro/01_environment.ipynb
```

Use your own notebook's filename. If you prefer VS Code, open the repo folder and click the
file; when VS Code asks which kernel to use, choose the one in `.venv`.

Two things to remember:

- Run `source .venv/bin/activate` every time you open a new terminal. Without it, Python does
  not know about this project's packages.
- **Run `make data` once.** It generates the 200 TextWorld tasks the studies collect on. It
  skips any you already have, so running it again is free and safe. It does **not** download
  ALFWorld — that is a fallback environment nobody needs (`make data-alfworld`, 2.2 GB, only if
  the lead asks).
- **Always *Restart & Run All* before you commit a notebook.** The outputs are part of what you
  hand in, so they should come from one clean top-to-bottom pass.
- **A notebook keeps state between cells, which trips everyone up once.** If you re-run a cell
  that calls `env.step(...)`, the game advances again — so a command that was legal when you
  first ran the cell may print `I didn't understand that sentence` the second time. That is the
  game refusing a move from a different position, not a bug. Re-run the cell that calls
  `env.reset()` to start the episode over.
- **If a notebook looks wrong right after you open it, do not save it.** Jupyter occasionally
  writes back an older autosave. Run `git checkout -- notebooks/<path-to-file>.ipynb` and reopen.

### Colab setup, only if you want to run on Colab

Skip this entirely if you are working on your laptop.

**Why this is needed.** You already have access to the repo, since you were added as a
collaborator. The problem is that a Colab machine cannot prove it is you.

Your laptop can: when you cloned the repo, git saved a credential, and it reuses that silently
every time. A Colab runtime is a fresh, temporary machine with no saved logins, and Google
deletes it when you close the tab. So when the notebook runs `git clone`, GitHub asks who is
calling, there is nobody to type a password, and it fails with
`fatal: could not read Username`.

A **personal access token**, or PAT, is a password-like string that stands in for you. You give
it to Colab once, Colab passes it to GitHub, and GitHub recognises your account. If this repo
were public none of this would be needed, because downloading a public repo requires no
identity at all.

The token below is restricted to reading this one repository. It cannot push, cannot touch your
other repos, and cannot change anything.

**Create the token:**

1. Go to https://github.com/settings/personal-access-tokens/new
2. **Token name:** anything, for example `colab-selective-intervention`
3. **Expiration:** 90 days is fine, which covers the project
4. **Resource owner:** select **the-data-science-union**
5. **Repository access:** choose **Only select repositories**, then pick
   `DSU-F2026-Selective-Intervention-AI-Agents`
6. **Permissions → Repository permissions → Contents:** set to **Read-only**
7. Click **Generate token** and copy the string. It starts with `github_pat_`. GitHub shows it
   only once, so copy it now.

If step 4 does not list **the-data-science-union**, the organisation has not approved
fine-grained tokens. Tell me and I will enable it.

**Give it to Colab:**

1. Open your notebook in Colab
2. Click the **key icon** in the left sidebar
3. **Add new secret**, name it exactly `GH_TOKEN`, paste the token as the value
4. Turn on **Notebook access** for it
5. Add a second secret named exactly `WANDB_API_KEY` with your W&B key from section 4

Colab secrets are tied to your Google account, not to one notebook, so this is a one-time
setup for the whole project.

**Never paste the token into a notebook cell.** It would be saved into the file and committed.
Secrets exist precisely so that does not happen.

Then run the setup cells at the top of your notebook. They clone the repo, install the project
and generate the games.

## 4. Weights & Biases

W&B is where the project logs experiment runs. It matters for the real studies: a number in a
report has to be traceable to the run that produced it. For this week it is just a familiarity
exercise, so you have seen one before it counts.

Our instance is hosted by CoreWeave, not on wandb.ai. Browse it at
https://forge.coreweave.com/wandb/selective-intervention

**You do not need W&B to start.** Open your notebook and work through it today. Every result you
produce is saved to `outputs/intro/` on your own machine and is stored in the notebook you commit,
so your work is complete and reviewable with no W&B account at all. If you have no key set, the
first cell prints

```
No W&B API key found, so this run is saved locally only.
```

and the notebook runs normally. That line is information, not an error.

**To also record your runs on W&B, when you get round to it:**

1. Create an account at https://forge.coreweave.com/wandb/selective-intervention
2. Send me your username or signup email — only I can add you to the project, so this step is
   not something you can finish on your own.
3. Copy your API key from the user menu on that site.
4. Put it in your `.env` file in the repo root, as `WANDB_API_KEY=<your key>`. On Colab, add it
   as a Colab Secret named `WANDB_API_KEY` instead (the key icon in the left sidebar).

Then re-run the notebook and the first cell prints a run name and a link instead.

**Using it in a notebook** is two lines:

```python
from si.intro import start_run

run, log = start_run("yourname", "01-environment")
```

`log({"win_rate": 0.0})` records a number and `run.finish()` closes the run at the end. Both work
whether or not W&B is set up.

**If W&B rejects your login,** you will see `W&B rejected the login (AuthenticationError)`. That
means either the key is wrong or you have an account but are not in the project yet — message me
and keep working; nothing in week 1 depends on it.

## 5. The codebase

### How the pieces connect

Everything importable lives in `src/si/`, installed as the package `si`. A notebook does not
reach into files; it imports from the package.

The chain your notebook uses, in order:

```
si.paths        where every file lives
                      |
si.env          make_env(task) -> an environment you can step and rewind
                      |
si.agent        make_agent("random") -> something that picks a command
                      |
   your loop: obs = env.step(agent.act(obs, history))
                      |
si.data.schema  TraceEvent / Outcome: the shape every recorded row must take
                      |
si.intro        start_run() -> a W&B run and a log() that also saves locally
```

The five modules you will actually touch:

| Module | What you get from it | Used in |
|---|---|---|
| `si.env` | `make_env(name, task_id)`, `list_tasks(name, tier)`, the `Observation` type | 01, 02, 03, 04 |
| `si.agent` | `make_agent("random", seed=0)`, and `Intervention` for the arm codes | 01, 02, 03, 04 |
| `si.data.schema` | `TraceEvent`, `Outcome`, `TRACE_COLUMNS`, `OUTCOME_COLUMNS` | 04 |
| `si.intro` | `start_run(person, desc)` returning `(run, log)` | all five |
| `si.tracking` | `use_dataset(run, name, alias)` to pull a shared dataset | 05 |

Two objects are worth knowing by name.

**`Observation`** is what the environment hands back after every move: `text`, `objective`,
`admissible_commands`, `score`, `step`, `done`, `won`, `lost`. It is everything known at one
moment, and it is what a supervisor would look at when deciding whether to step in.

**`TraceEvent`** is one recorded row per move. Notebook 04 is about filling it in. Every dataset
the project ever produces has this shape, which is why it does not get changed casually.

### The rest of the tree

| Path | What it is | Do you touch it in week 1 |
|---|---|---|
| `notebooks/intro/` | Your notebook. This is where you work. | **Yes** |
| `src/si/` | The package, described above | Read it, do not edit it |
| `configs/` | YAML settings: difficulty tiers, experiment definitions | Read if curious |
| `tests/` | The test suite, run by `make test` and by CI on every push | No |
| `scripts/` | Helpers behind the make targets, e.g. game generation | No |
| `guide/` | This guide and the project documentation | No |
| `tw_games/` | The generated game files. Gitignored. | Created for you |
| `outputs/` | Run results, including `outputs/intro/`. Gitignored. | Written for you |
| `data/` | Datasets and downloaded artifacts. Gitignored. | Written by 04 |
| `pods/` | Team workspaces, from week 2 when we split by study | Not yet |
| `llm_cache/` | For cached model responses later. Empty for now. | No |

Anything gitignored never appears in your pull request, so you cannot accidentally commit game
files or results.

**One rule: do not edit `src/si/data/schema.py`.** Every dataset depends on it, so changes go
through a pull request to the lead. If your task suggests a change, write it in your answers
instead.

## 6. Make commands

Run these from the repo root with your venv active. From anywhere else you get
`make: *** No rule to make target`, which just means you are in the wrong directory: `cd` back
to the repo root.

| Command | What it does |
|---|---|
| `make install` | Install the package and dev dependencies into your venv |
| `make hooks` | Install the pre-commit hooks. Run once after cloning. |
| `make test` | Run the test suite with a mock LLM and W&B disabled. 99 pass, 3 skip. |
| `make lint` | Check code style with ruff. Notebooks are excluded, so your notebook code is never reformatted. |
| `make format` | Auto-fix formatting |
| `make paths` | Print every directory the project uses and where it resolves to |
| `make settings` | Print resolved settings, with secrets masked |
| `make smoke` | Quick end-to-end check that the basics work |
| `make data` | Generate the 200 TextWorld tasks. Skips ones you have. Does not download ALFWorld. |
| `make check-llm` | Check the model endpoint end to end. Run this before collecting. |
| `make run EXP=lead/env_smoke` | Run a registered experiment. Add `ARGS='seed=2'` to override config values. |
| `make new-exp TEAM=study-a PERSON=yourname NAME=branch_points` | Scaffold a new experiment. Week 2 onward. |

---

## 7. Submitting your work

Branch name is your name, a slash, then your notebook:

```bash
git checkout -b yourname/01-environment
git add notebooks/intro/01_environment.ipynb
git commit -m "intro: environment walkthrough"
git push -u origin yourname/01-environment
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

1. **Check the virtual environment is active.** Run `source .venv/bin/activate`, then
   `python -c "import si; print('ok')"`. A missing or inactive venv causes most setup problems.
   If that fails, run `make install` again.
2. Re-read the markdown cell directly above the code that failed.
3. Read the function in `src/si/` that it calls. The codebase is small and meant to be read.
4. Ask in the channel. Include the full error, what you ran, and whether you are on Colab or
   local.

The three most common problems, and what they look like:

| What you see | What it means |
|---|---|
| `ModuleNotFoundError: No module named 'si'` | The virtual environment is not active. Run `source .venv/bin/activate`, then `make install`. Every `make` target uses the venv's own Python, so `make test` works even when a plain `python` does not. |
| `No module named 'hydra'` (or any project dependency) | Your shell's `python` is not the project's. On macOS Anaconda often shadows it. Use `make <target>` rather than calling `python` directly. |
| `No such file or directory: 'tw-make'` | Same cause. `make data` puts the venv's tools on PATH; running the script by hand does not. |
| `make: *** No rule to make target` | You are not in the repo root. `cd` to the folder containing `Makefile`. |
| `No W&B API key found, so this run is saved locally only.` | Expected if you have not set up W&B. **Not an error** — keep going; your results save to `outputs/intro/` and into the notebook you commit. |
| `W&B rejected the login (AuthenticationError)` | Your key is wrong, or you have an account but I have not added you to the project yet. The notebook still runs; carry on and message me. |
| A cell runs for minutes with no output, the first time | The first `import` of a big library compiles itself to disk, which is slow on a loaded machine. Give the first cell a few minutes. It is fast every run after that. If it is still stuck after five minutes, interrupt the kernel and run the cell again. |

Setup problems are expected and are not a reflection of you. Some of this tooling has only ever
been run by me. If something is broken, you found a real bug, so report it.

## 10. Known issues

- **W&B accounts are not set up for everyone yet.** This blocks nothing: the notebooks
  run and save results locally without an account. See section 4.
- Non-lead read access to the private `si-eval` W&B project has not been tested.
  Notebook 05 falls back to rebuilding its data locally, so this does not block
  anyone, but tell me if the download fails.
- The Colab token flow has not been tested end to end. The first person to run
  it is the test.
- Dependency versions are unpinned, so someone installing weeks from now may get
  different versions than someone installing today. Tell me if you hit an
  install failure.
