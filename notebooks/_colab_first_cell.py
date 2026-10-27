# ruff: noqa: E402
"""First cell for a Colab notebook: clone, install, configure, and report.

Copy the whole file into the first cell of a Colab notebook and run it. It is safe to re-run.

What it does:
  1. clones (or updates) the repo
  2. installs the project
  3. points the project's directories at Colab storage, so nothing is lost in /content
  4. optionally saves run outputs to Google Drive, so they survive a disconnect
  5. generates the TextWorld tasks
  6. prints the paths and the (secret-masked) settings

Secrets: put WANDB_API_KEY and HF_TOKEN in Colab Secrets (the key icon in the left sidebar),
never in the notebook.
"""

# --- options ------------------------------------------------------------------------------
REPO_URL = (
    "https://github.com/the-data-science-union/DSU-F2026-Selective-Intervention-AI-Agents.git"
)
BRANCH = "main"
SAVE_TO_DRIVE = False  # True: mount Drive and keep run outputs there
DRIVE_SUBFOLDER = "si-outputs"  # used only when SAVE_TO_DRIVE is True
GET_ALFWORLD = False  # True: also download the ALFWorld game files (slow, ~a few GB)

# --- clone or update ----------------------------------------------------------------------
import os
import subprocess
import sys

REPO_DIR = "/content/" + REPO_URL.rstrip("/").split("/")[-1].removesuffix(".git")

if not os.path.isdir(REPO_DIR):
    subprocess.run(["git", "clone", "--branch", BRANCH, REPO_URL, REPO_DIR], check=True)
else:
    subprocess.run(["git", "-C", REPO_DIR, "pull", "--ff-only"], check=False)
os.chdir(REPO_DIR)

# --- install ------------------------------------------------------------------------------
# Colab already has torch and pandas, so install the project plus the lighter extras.
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "-e", ".[data,tracking,env]"], check=True
)

# --- where things go ----------------------------------------------------------------------
os.environ["SI_DATA_DIR"] = "/content/si-data"
os.environ["SI_OUTPUTS_DIR"] = "/content/si-outputs"
os.environ["SI_GAMES_DIR"] = "/content/tw_games"
os.environ["LLM_MODE"] = "replay"  # no model server from Colab by default

if SAVE_TO_DRIVE:
    from google.colab import drive

    drive.mount("/content/drive")
    drive_outputs = f"/content/drive/MyDrive/{DRIVE_SUBFOLDER}"
    os.makedirs(drive_outputs, exist_ok=True)
    os.environ["SI_OUTPUTS_DIR"] = drive_outputs
    print(f"run outputs will be saved to {drive_outputs}")

# --- secrets from Colab Secrets -----------------------------------------------------------
try:
    from google.colab import userdata

    for name in ("WANDB_API_KEY", "HF_TOKEN"):
        try:
            value = userdata.get(name)
        except Exception:
            value = None
        if value:
            os.environ[name] = value
            print(f"{name}: loaded from Colab Secrets")
        else:
            print(f"{name}: not set (add it via the key icon if you need it)")
except ImportError:
    pass  # not running in Colab

os.environ.setdefault("WANDB_ENTITY", "selective-intervention")

# --- generate the TextWorld tasks ---------------------------------------------------------
from si.paths import describe, ensure_dirs

ensure_dirs()
data_args = [sys.executable, "scripts/make_data.py"]
if not GET_ALFWORLD:
    data_args.append("--no-alfworld")
subprocess.run(data_args, check=False)

# --- report -------------------------------------------------------------------------------
from si.settings import get_settings

print()
print(describe())
print()
print(get_settings().describe())
print()
print("Ready. Try:  !make run EXP=lead/env_smoke")
