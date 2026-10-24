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

## 7. Where each pod works

| Pod | Main environment | Compute |
|---|---|---|
| P1 Infrastructure | Laptop + SSH to the GPU box (the lead sets it up) | GPU box; laptop for TextWorld |
| P2 Data & design | Laptop or Codespaces | CPU |
| P3 Modeling | Laptop for tabular; Colab for PyTorch | Colab GPU |
| P4 Causal evaluation | Laptop or Codespaces | CPU |
| P5 Analysis & critic | Colab for critic prototyping; laptop for analysis | Colab with a small model |

Pod sandboxes live in `pods/<pod>/`; mini-studies in `individual/<your-name>/`. Colab starter notebooks (`notebooks/colab_start_<pod>.ipynb`) are coming; see [notebooks/README.md](notebooks/README.md).

## 8. Weights & Biases conventions

Team: `selective-intervention`. Projects: `si-collection` (data collection), `si-models` (training runs), `si-eval` (eval harness and leaderboards), `si-sandbox` (your experiments and mini-studies).

- **Run name:** `<pod>-<name>-<short-desc>`, e.g. `p3-maya-xlearner-embeddings`.
- **Group:** the experiment, e.g. `estimator-comparison`.
- **job_type:** `collect`, `train`, `eval` or `analysis`.
- **Tags:** study (`study-a`), week (`wk5`), pod (`p3`).
- **Config:** log the full config and the dataset artifact version you used.
- **Datasets and models are Artifacts:** `run.use_artifact("sim-cate:latest")` to read, `run.log_artifact(...)` to write.
- **Don't log:** secrets, or every raw trace as individual logs. Log summaries and samples.

Datasets: `sim-cate` (simulated, known effects), `toy-runs`, `study-a-dry` / `study-b-dry`, then `study-a`, `ground-truth`, `study-b`. They appear over the first weeks. `latest` can change; `frozen` is final. Final numbers only come from `frozen` versions.

## 9. Smoke tests

Run from the repo root with the environment activated. Post "✅ all passed" or the error in `#help`.
```bash
make smoke
```
That checks the libraries, TextWorld and ALFWorld. Two more checks are enabled once the lead publishes the pieces they need:
```bash
wandb login
python -c "import wandb; r=wandb.init(project='si-sandbox', job_type='smoke'); r.use_artifact('sim-cate:latest'); r.finish(); print('wandb ok')"
make toy LLM_MODE=replay        # the agent in replay mode; available from Week 4
```
Also run `make test` and `make lint`; both should pass on a fresh clone.
