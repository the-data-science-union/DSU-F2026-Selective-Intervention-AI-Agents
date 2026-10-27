"""Small helpers used across the project.

Owner: P1 Infrastructure. Due: Week 2.
"""

import os
import random
import subprocess


def seed_everything(seed: int) -> int:
    """Seed `random`, `numpy` and `torch` (if installed) so a run is reproducible.

    Seeding does not make an LLM-driven run deterministic by itself: the model server also has
    to be given the seed. That's what the LLM client's cache key records (see
    `si.agent.llm_client`).

    Returns:
        The seed, so callers can log it.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    return seed


def _git(*args: str) -> str | None:
    """Run a git command in the repo, returning None if it fails."""
    from si.paths import repo_root

    try:
        result = subprocess.run(
            ["git", *args], cwd=repo_root(), capture_output=True, text=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def git_commit() -> str | None:
    """The current commit hash, or None outside a git checkout."""
    return _git("rev-parse", "HEAD")


def git_is_dirty() -> bool | None:
    """Whether the working tree has uncommitted changes. None if git isn't available."""
    status = _git("status", "--porcelain")
    return None if status is None else bool(status)
