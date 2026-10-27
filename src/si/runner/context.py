"""The `ctx` object every experiment receives.

Owner: P1 Infrastructure. Due: Week 2.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from si.paths import Paths
from si.settings import Settings


@dataclass(frozen=True)
class RunContext:
    """Everything an experiment needs from the runner.

    Attributes:
        paths: the project's directories (see `si.paths`).
        settings: settings from `.env`, with secrets masked when printed.
        run_dir: this run's folder under `OUTPUTS_DIR`. Write any output files here.
        logger: logs to both the console and `run.log` in `run_dir`.
        wandb_run: the W&B run, or None when W&B is disabled.
        seed: the seed already applied to `random`, `numpy` and `torch`.
    """

    paths: Paths
    settings: Settings
    run_dir: Path
    logger: logging.Logger
    wandb_run: Any | None
    seed: int
