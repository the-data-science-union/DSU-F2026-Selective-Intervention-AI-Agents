"""The experiment runner: one way to run anything, on any machine.

Every run gets a folder under `OUTPUTS_DIR` containing the resolved config, metadata about the
code that produced it, a log, and the metrics it returned. A matching W&B run carries the same
information, so any number can be traced back to the code and data that produced it.

Owner: P1 Infrastructure. Due: Week 2. See guide/decisions/0002-experiment-runner.md.
"""

import json
import logging
import platform
import socket
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from si.paths import get_paths, is_colab
from si.runner.context import RunContext
from si.runner.registry import resolve_entrypoint, resolve_team
from si.settings import get_settings
from si.utils import git_commit, git_is_dirty, seed_everything

LOG_FORMAT = "%(asctime)s  %(levelname)-7s  %(message)s"


def _to_plain(value: Any) -> Any:
    """Convert an OmegaConf object (or anything else) into plain Python."""
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(value):
            return OmegaConf.to_container(value, resolve=True)
    except ImportError:
        pass
    return value


def _get(cfg: Any, key: str, default: Any = None) -> Any:
    """Read a key from either a dict or an OmegaConf config."""
    if hasattr(cfg, "get"):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def team_of(cfg: Any) -> str:
    """The team that owns this run.

    Reads `team`, falling back to the deprecated `pod` field so older configs keep working.
    """
    raw = _get(cfg, "team") or _get(cfg, "pod")
    if not raw:
        return ""
    return resolve_team(str(raw))


def run_name(cfg: Any) -> str:
    """The run's name: `<team>-<person>-<name>`, matching the W&B convention."""
    explicit = _get(cfg, "run_name")
    if explicit:
        return str(explicit)
    return f"{team_of(cfg)}-{_get(cfg, 'person')}-{_get(cfg, 'name', 'run')}"


def _validate(cfg: Any) -> None:
    """Check the fields every run needs, with a message saying how to fix it."""
    if not (_get(cfg, "team") or _get(cfg, "pod")):
        raise ValueError(
            "`team` is not set in the experiment config.\n"
            "Add `team: study-a` (or study-b, or lead) to your experiment YAML, or pass it on "
            "the command line:\n"
            "  make run EXP=<team>/<name> ARGS='team=study-a'\n"
            "It identifies which team ran the experiment, which is how W&B runs are named."
        )
    # Fail early on an unknown team rather than deep inside W&B.
    team_of(cfg)
    if not _get(cfg, "person"):
        raise ValueError(
            "`person` is not set in the experiment config.\n"
            "Add `person: <your first name, lowercase>` to your experiment YAML, or pass it on "
            "the command line:\n"
            "  make run EXP=<team>/<name> ARGS='person=maya'\n"
            "It identifies who ran the experiment, which is how W&B runs are named."
        )
    if not _get(cfg, "entrypoint"):
        raise ValueError(
            "`entrypoint` is not set in the experiment config.\n"
            "Set it to a built-in name (e.g. `env_smoke`) or to "
            "`pods/<pod-folder>/experiments/<file>.py:main`."
        )


def _make_run_dir(cfg: Any) -> Path:
    """Create `OUTPUTS_DIR/<date>/<time>-<team>-<person>-<name>/`."""
    now = datetime.now()
    folder = f"{now:%H%M%S}-{run_name(cfg)}"
    run_dir = get_paths().outputs_dir / f"{now:%Y-%m-%d}" / folder
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _setup_logger(run_dir: Path, name: str) -> logging.Logger:
    """Log to the console and to `run.log` inside the run folder."""
    logger = logging.getLogger(f"si.run.{name}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    file_handler = logging.FileHandler(run_dir / "run.log")
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
    logger.addHandler(file_handler)

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(logging.Formatter(LOG_FORMAT))
    logger.addHandler(console)
    return logger


def _write_meta(run_dir: Path, meta: dict) -> None:
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")


def _save_config(run_dir: Path, cfg: Any) -> None:
    """Write the fully resolved config next to the results."""
    plain = _to_plain(cfg)
    try:
        import yaml

        text = yaml.safe_dump(plain, sort_keys=False)
    except ImportError:
        text = json.dumps(plain, indent=2, default=str)
    (run_dir / "config.yaml").write_text(text)


def _start_wandb(cfg: Any, name: str, logger: logging.Logger):
    """Start a W&B run, or return None if W&B is unavailable or disabled."""
    try:
        from si.tracking import init_run
    except ImportError:
        logger.warning("wandb is not installed; skipping W&B logging.")
        return None

    wandb_cfg = _to_plain(_get(cfg, "wandb", {})) or {}
    team = team_of(cfg)
    # The team is always a tag, so W&B can filter by it even if the config forgot.
    tags = tuple(dict.fromkeys((*(_to_plain(_get(cfg, "tags", ())) or ()), team)))
    try:
        return init_run(
            team=team,
            person=str(_get(cfg, "person")),
            desc=str(_get(cfg, "name", "run")),
            project=wandb_cfg.get("project", "si-sandbox"),
            job_type=wandb_cfg.get("job_type", "analysis"),
            group=wandb_cfg.get("group"),
            tags=tags,
            config=_to_plain(cfg),
        )
    except Exception as exc:  # noqa: BLE001 - a tracking failure must not lose the experiment
        logger.warning("Could not start a W&B run (%s). Continuing without it.", exc)
        return None


def run_experiment(cfg: Any) -> dict:
    """Run one experiment described by `cfg`, and return its summary metrics."""
    _validate(cfg)

    paths = get_paths().ensure_dirs()
    settings = get_settings()
    name = run_name(cfg)
    run_dir = _make_run_dir(cfg)
    logger = _setup_logger(run_dir, name)
    seed = seed_everything(int(_get(cfg, "seed", 0) or 0))

    dirty = git_is_dirty()
    meta = {
        "run_name": name,
        "team": team_of(cfg),
        "person": _get(cfg, "person"),
        "entrypoint": _get(cfg, "entrypoint"),
        "seed": seed,
        "git_commit": git_commit(),
        "git_dirty": dirty,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "is_colab": is_colab(),
        "settings": settings.describe(),
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "status": "running",
    }
    _save_config(run_dir, cfg)
    _write_meta(run_dir, meta)

    logger.info("run      : %s", name)
    logger.info("run dir  : %s", run_dir)
    logger.info("seed     : %s", seed)
    logger.info("llm mode : %s", settings.llm_mode)
    if dirty:
        logger.warning(
            "The git working tree has uncommitted changes. Results from uncommitted code "
            "cannot be reproduced, so don't report numbers from this run."
        )

    wandb_run = _start_wandb(cfg, name, logger)
    if wandb_run is not None:
        logger.info("wandb    : %s", getattr(wandb_run, "url", "(offline)"))

    entrypoint = resolve_entrypoint(str(_get(cfg, "entrypoint")))
    ctx = RunContext(
        paths=paths,
        settings=settings,
        run_dir=run_dir,
        logger=logger,
        wandb_run=wandb_run,
        seed=seed,
    )

    started = time.perf_counter()
    try:
        metrics = entrypoint(cfg, ctx) or {}
    except Exception as exc:
        meta.update(
            status="failed",
            error=f"{type(exc).__name__}: {exc}",
            ended_at=datetime.now().isoformat(timespec="seconds"),
            duration_seconds=round(time.perf_counter() - started, 3),
        )
        _write_meta(run_dir, meta)
        logger.exception("Experiment failed.")
        if wandb_run is not None:
            try:
                wandb_run.summary["status"] = "failed"
                wandb_run.finish(exit_code=1)
            except Exception:  # noqa: BLE001
                pass
        raise

    if not isinstance(metrics, dict):
        raise TypeError(
            f"{_get(cfg, 'entrypoint')} returned {type(metrics).__name__}; "
            f"an experiment must return a dict of summary metrics."
        )

    duration = round(time.perf_counter() - started, 3)
    meta.update(
        status="ok",
        ended_at=datetime.now().isoformat(timespec="seconds"),
        duration_seconds=duration,
    )
    _write_meta(run_dir, meta)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str) + "\n")

    logger.info("metrics  : %s", json.dumps(metrics, default=str))
    logger.info("duration : %ss", duration)

    if wandb_run is not None:
        try:
            wandb_run.summary.update({**metrics, "status": "ok"})
            for filename in ("config.yaml", "meta.json"):
                wandb_run.save(str(run_dir / filename), base_path=str(run_dir))
            wandb_run.finish()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not finish the W&B run cleanly (%s).", exc)

    return metrics
