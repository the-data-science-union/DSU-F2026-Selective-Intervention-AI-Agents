# Setup

Do this once, before your first meeting if you can. It takes about an hour. Stuck? Post the error in `#help`.

## 1. Accounts

| Account | Link | What to do |
|---|---|---|
| GitHub | https://github.com/signup | Create an account and send your username to the lead. |
| GitHub Student Developer Pack (optional) | https://education.github.com/pack | Free Copilot and cloud credits with a school email. |
| Hugging Face | https://huggingface.co/join | Create an account. |
| Hugging Face token | https://huggingface.co/settings/tokens | Create a **Read** token. It goes in `.env` only, never in code or chat. |
| Google Colab | https://colab.research.google.com | US students and faculty can request a free one-year Colab Pro at https://colab.research.google.com/signup; supply is limited. |
| Weights & Biases | https://id.coreweave.com/signup | Sign up with your **school email**; the lead adds you to the team. |
| Team chat | Invite from the lead | Join. |

## 2. Windows only: WSL2

TextWorld doesn't run on Windows directly. Install WSL2 (https://learn.microsoft.com/windows/wsl/install): run `wsl --install` in an admin PowerShell, reboot, open **Ubuntu**, and do everything below inside it.

## 3. System packages

macOS ([Homebrew](https://brew.sh)):
```bash
brew install libffi curl git
```
Ubuntu / WSL2:
```bash
sudo apt update && sudo apt install -y build-essential libffi-dev python3-dev curl git
```

## 4. uv and the project environment

We use Python 3.11, managed with [uv](https://docs.astral.sh/uv/getting-started/installation/).
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # then restart the terminal
git clone https://github.com/the-data-science-union/DSU-F2026-Selective-Intervention-AI-Agents.git
cd DSU-F2026-Selective-Intervention-AI-Agents
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e ".[dev]"
cp .env.example .env                                # then fill it in (next section)
make hooks                                          # once: installs the pre-commit checks
```
Activate the environment (`source .venv/bin/activate`) every time you open a new terminal. No laptop luck? Use GitHub Codespaces instead: on the repo page choose **Code → Codespaces → Create codespace**.

## 5. `.env`

Fill in `.env` (copied from `.env.example`). It is ignored by Git. **Never commit it or paste its contents anywhere.**

| Variable | What to put |
|---|---|
| `HF_TOKEN` | Your Hugging Face Read token |
| `WANDB_API_KEY` | From https://wandb.ai/authorize |
| `WANDB_ENTITY` | `selective-intervention` |
| `LLM_BASE_URL`, `LLM_API_KEY` | Only if you need the live model server; the lead tells you how |
| `LLM_MODEL` | Leave as is |
| `LLM_MODE` | `replay` (default). Use `mock` for tests |

Most work doesn't need the live server: `replay` re-runs recorded episodes on your laptop.

## 6. The environments

**TextWorld** (primary). Generates text adventures from a seed:
```bash
mkdir -p tw_games
tw-make custom --world-size 5 --nb-objects 10 --quest-length 5 --seed 1234 --output tw_games/custom_game.z8
tw-play tw_games/custom_game.z8
```
`--world-size` (rooms), `--nb-objects` and `--quest-length` set the difficulty. Docs: https://github.com/microsoft/TextWorld

**ALFWorld** (fallback). The pip package is the text-only version, which is all we need:
```bash
alfworld-download        # game files go to ~/.cache/alfworld/
alfworld-play-tw         # play a text-only game
```
On Apple Silicon it normally installs fine; if not, tell us in `#help`. Docs: https://github.com/alfworld/alfworld

## 7. How the team is organized

Members work in **two study teams**, each owning one of the project's two experiments from
design through results. The research lead owns the shared core in `src/si/` that both studies
run on. Full details, including the weekly rhythm and your first week's tasks:
[guide/team-guide.md](guide/team-guide.md).

| | Team A · Study A (branching) | Team B · Study B (micro-randomized) |
|---|---|---|
| **The question** | When we pause a run and try each intervention from the same moment, which help and which hurt? | When a supervisor steps in at random moments throughout a run, how does the effect depend on timing? |
| **Owns** | The branching study, the ground-truth subset, effect models, ground-truth scoring, Qini, single-decision policy evaluation, the policy tree | The micro-randomized study, causal excursion effects, failure detectors, the LLM-critic baseline, sequential policy evaluation |
| **Folder** | `pods/study-a/` | `pods/study-b/` |
| **Design doc** | written in Week 3; the lead shares the template | written in Week 3; the lead shares the template |
| **First week** | [team-guide.md](guide/team-guide.md) §8.2 (A1–A5) | [team-guide.md](guide/team-guide.md) §8.3 (B1–B5) |

Everyone also owns an individual mini-study in `individual/<your-name>/`, and has a review
partner on the other team.

### Extra setup by team

Both teams need only the setup above. Beyond that:

- **Team A:** you'll train the PyTorch effect model, so set up Colab (section 1) and check you
  can get a GPU runtime. Classical models run fine on your laptop.
- **Team B:** you'll prototype the LLM-critic baseline, which needs either a small model on
  Colab or `LLM_MODE=replay` with the shared cache. The lead runs the final critic calls.

Nobody needs the live model server to start: `LLM_MODE=replay` re-runs recorded episodes, and
`agent: random` lets you build and test a whole study pipeline with no model at all.

## 8. Weights & Biases conventions

Team: `selective-intervention`. Projects: `si-collection` (data collection), `si-models` (training runs), `si-eval` (eval harness and leaderboards), `si-sandbox` (your experiments and mini-studies).

- **Run name:** `<team>-<person>-<desc>`, built for you by `init_run`, e.g. `study-a-maya-branch-points`. In intro week pass `team="lead"` unless you have been given a study team.
- **Group:** the experiment, e.g. `estimator-comparison`.
- **job_type:** `collect`, `train`, `eval` or `analysis`.
- **Tags:** your team is added automatically. Add your own, e.g. week (`wk1`).
- **Config:** log the full config and the dataset artifact version you used.
- **Datasets and models are Artifacts:** `run.use_artifact("sim-cate:latest")` to read, `run.log_artifact(...)` to write.
- **Don't log:** secrets, or every raw trace as individual logs. Log summaries and samples.

Datasets: `sim-cate` (simulated, known effects), `toy-runs`, `study-a-dry` / `study-b-dry`, then `study-a`, `ground-truth`, `study-b`. They appear over the first weeks. `latest` can change; `frozen` is final. Final numbers only come from `frozen` versions.

## 9. Smoke tests

Run from the repo root with the environment activated. Post "✅ all passed" or the error in `#help`.
```bash
make paths                           # where every file lives
make settings                        # your settings, with secrets masked
make data                            # generate the TextWorld games (see the note below)
make smoke                           # libraries and environments
make run EXP=lead/env_smoke          # plays tasks and verifies exact replay
```
**`make data` is slow.** Each game takes about three minutes to generate and the full set is 60
games, so a first run from a clean clone takes a few hours. It skips games that already exist, so
it is quick afterwards. The intro-week notebooks generate only the four games they need, so you
do not have to wait for the full set before starting.

`make run EXP=lead/env_smoke` is the one that matters most: it should report
`replay_match_rate: 1.0`. Post the W&B run link in `#help`.

`make smoke` checks the libraries, TextWorld and ALFWorld. Two more checks are enabled once the lead publishes the pieces they need:
```bash
wandb login
python -c "import wandb; r=wandb.init(project='si-sandbox', job_type='smoke'); r.use_artifact('sim-cate:latest'); r.finish(); print('wandb ok')"
make toy LLM_MODE=replay        # the agent in replay mode; available from Week 4
```
Also run `make test` and `make lint`; both should pass on a fresh clone.

### If something says `No module named 'si'`

Run `make doctor`. It diagnoses the usual causes and fixes them.

One to know about on macOS: if your repo lives under `~/Desktop` or `~/Documents` **and** iCloud
Drive syncs those folders, iCloud marks files inside `.venv/` as hidden, and Python then ignores
the file that makes `import si` work. `make doctor` installs a permanent workaround, and all the
`make` targets work regardless. The cleanest fix is to keep the repo somewhere iCloud does not
sync, such as `~/code/`.

## 10. How we work

Read [guide/working-model.md](guide/working-model.md) for the day-to-day mechanics (branches,
PRs, experiments, where results go) and [guide/team-guide.md](guide/team-guide.md) for the team
structure, the weekly rhythm and your first week's tasks. [CONTRIBUTING.md](CONTRIBUTING.md) has
the rules in short form.
