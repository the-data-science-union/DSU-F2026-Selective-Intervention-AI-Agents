# Setup

One-time setup; it takes about an hour.

## 1. Accounts

| Account | Link | What to do |
|---|---|---|
| GitHub | https://github.com/signup | Create an account. |
| GitHub Student Developer Pack (optional) | https://education.github.com/pack | Free Copilot and cloud credits with a school email. |
| Hugging Face | https://huggingface.co/join | Create an account. |
| Hugging Face token | https://huggingface.co/settings/tokens | Create a **Read** token. It goes in `.env` only, never in code or chat. |
| Google Colab | https://colab.research.google.com | US students and faculty can request a free one-year Colab Pro at https://colab.research.google.com/signup; supply is limited. |
| Weights & Biases (optional) | https://wandb.ai/signup | Experiment tracking. Runs work without it. |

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
| `WANDB_API_KEY` | From your W&B account, if you use tracking |
| `WANDB_ENTITY` | Your W&B entity, if you use tracking |
| `LLM_BASE_URL`, `LLM_API_KEY` | Your OpenAI-compatible endpoint and key, for live runs |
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
On Apple Silicon it normally installs fine. Docs: https://github.com/alfworld/alfworld

## 7. The two studies

The project runs two complementary experiments on the same 200-task pool, so they differ only in
design. Both run on the shared core in `src/si/`.

| | Study A (branching) | Study B (micro-randomized) |
|---|---|---|
| **The question** | When we pause a run and try each intervention from the same moment, which help and which hurt? | When a supervisor steps in at random moments throughout a run, how does the effect depend on timing? |
| **Folder** | `pods/study-a/` | `pods/study-b/` |

### Extra setup by team

Both teams need only the setup above. Beyond that:

- **Team A:** you'll train the PyTorch effect model, so set up Colab (section 1) and check you
  can get a GPU runtime. Classical models run fine on your laptop.
- **Team B:** you'll prototype the LLM-critic baseline, which needs either a small model on
  Colab or `LLM_MODE=replay` with the shared cache. The lead runs the final critic calls.

Nobody needs the live model server to start: `LLM_MODE=replay` re-runs recorded episodes, and
`agent: random` lets you build and test a whole study pipeline with no model at all.

## 8. Weights & Biases conventions

Projects: `si-collection` (data collection), `si-models` (training runs), `si-eval` (eval harness and leaderboards), `si-sandbox` (exploratory runs).

- **Run name:** `<team>-<person>-<desc>`, built by `init_run`, e.g. `study-a-yourname-branch-points`.
- **Group:** the experiment, e.g. `estimator-comparison`.
- **job_type:** `collect`, `train`, `eval` or `analysis`.
- **Tags:** your team is added automatically. Add your own, e.g. week (`wk1`).
- **Config:** log the full config and the dataset artifact version you used.
- **Datasets and models are Artifacts:** `run.use_artifact("sim-cate:latest")` to read, `run.log_artifact(...)` to write.
- **Don't log:** secrets, or every raw trace as individual logs. Log summaries and samples.

Datasets: `sim-cate` (simulated, known effects), `toy-runs`, `study-a-dry` / `study-b-dry`, then `study-a`, `ground-truth`, `study-b`. They appear over the first weeks. `latest` can change; `frozen` is final. Final numbers only come from `frozen` versions.

## 9. Check your setup

Run from the repo root with the environment activated.
```bash
make smoke                           # checks everything the intro notebooks need
```
It should end with `all checks passed`.

Two more commands are useful when you want to see where things live:
```bash
make paths                           # where every file lives
make settings                        # your settings, with secrets masked
```

That is all you need before opening `notebooks/intro/01_environment.ipynb`. The notebooks
generate the few games they use, so you do **not** have to wait for the full dataset.

### Generate the tasks

```bash
make data
```

This generates the **200 TextWorld tasks** both studies collect on, at roughly two seconds per
game. It skips games that already exist, so re-running it is safe and fast.

It does **not** download ALFWorld. That is a fallback environment the studies do not use;
`make data-alfworld` fetches it (2.2 GB) if you want it.

`make run EXP=lead/env_smoke` plays tasks and verifies exact replay; it should report
`replay_match_rate: 1.0`.

`make test` and `make lint` both pass on a fresh clone.

### If something says `No module named 'si'`

Run `make install` again, with the virtual environment activated (`source .venv/bin/activate`).

One to know about on macOS: if your repo lives under `~/Desktop` or `~/Documents` **and** iCloud
Drive syncs those folders, iCloud marks files inside `.venv/` as hidden, and Python then ignores
the file that makes `import si` work. `make install` installs a permanent workaround, and all the
`make` targets work regardless. The cleanest fix is to keep the repo somewhere iCloud does not
sync, such as `~/code/`.

## 10. How we work

[CONTRIBUTING.md](CONTRIBUTING.md) covers the conventions: branches, pull requests, where runs
and results go, and the shared interfaces that other work depends on.
