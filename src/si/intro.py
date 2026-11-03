"""One-call setup for the intro-week notebooks.

`start_run` hides the W&B plumbing so a notebook needs two lines rather than forty:

    from si.intro import start_run
    run, log = start_run("maya", "01-environment")
    ...
    log({"win_rate": 0.0})
    run.finish()

W&B is never load-bearing here. If it cannot be reached, `start_run` returns a stand-in whose
methods do nothing, and `log` still prints the metrics and still writes them to
`OUTPUTS_DIR/intro/<desc>-<person>.json`. The notebook runs either way.

Owner: the lead. Intro week only; the real studies use `si.tracking.init_run` through the
experiment runner.
"""

import json
import os
from collections.abc import Callable
from typing import Any

from si.paths import get_paths

WANDB_HOST = "https://api.forge.coreweave.com"
PROJECT = "si-sandbox"


class _NoRun:
    """Stand-in for a W&B run when W&B is unavailable. Every method is a no-op."""

    name = "(local only)"
    url = "(no W&B run)"

    def log(self, *_args, **_kwargs) -> None:
        return None

    def finish(self, *_args, **_kwargs) -> None:
        print("nothing to close; your results are in outputs/intro/")

    def log_artifact(self, *_args, **_kwargs) -> None:
        print("W&B unavailable, so the dataset was not uploaded. The file is saved locally.")


def _colab_secret(name: str) -> str | None:
    try:
        from google.colab import userdata  # noqa: PLC0415
    except ImportError:
        return None
    try:
        return userdata.get(name)
    except Exception:
        return None


def start_run(person: str, desc: str) -> tuple[Any, Callable[[dict], None]]:
    """Log in to W&B and start an intro-week run.

    Args:
        person: your first name, lowercase.
        desc: the task slug, e.g. `01-environment`.

    Returns:
        `(run, log)`. Call `log({"name": value})` to record metrics and `run.finish()` at the
        end. Both work whether or not W&B is reachable.
    """
    os.environ.setdefault("WANDB_BASE_URL", WANDB_HOST)
    key = _colab_secret("WANDB_API_KEY")
    if key:
        os.environ["WANDB_API_KEY"] = key

    run: Any
    try:
        import wandb

        wandb.login(timeout=30)
        from si.tracking import init_run

        run = init_run(
            person=person,
            desc=desc,
            team="lead",
            project=PROJECT,
            job_type="analysis",
            tags=["intro"],
        )
        print(f"W&B run: {run.name}")
        print(f"open it: {run.url}")
    except Exception as exc:
        run = _NoRun()
        print(f"W&B is not reachable ({type(exc).__name__}). Carrying on without it.")
        print("Your results will still print here and save to outputs/intro/.")

    def log(metrics: dict) -> None:
        """Print metrics, send them to W&B, and save a local copy."""
        for name, value in metrics.items():
            print(f"{name:28s} {value}")
        try:
            run.log(metrics)
        except Exception as exc:
            print(f"(W&B upload skipped: {type(exc).__name__})")

        folder = get_paths().outputs_dir / "intro"
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f"{desc}-{person}.json"
        target.write_text(json.dumps(metrics, indent=2, default=str) + "\n")
        print()
        # OUTPUTS_DIR can sit outside the repo (on Colab it is /content/si-outputs), so
        # relative_to would raise. Shorten only when the path really is inside the repo.
        root = get_paths().repo_root
        shown = target.relative_to(root) if target.is_relative_to(root) else target
        print(f"saved to {shown}")

    return run, log
