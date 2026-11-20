"""One-call setup for the intro-week notebooks.

`start_run` hides the W&B plumbing so a notebook needs two lines rather than forty:

    from si.intro import start_run
    run, log = start_run("yourname", "01-environment")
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
from si.runner.registry import TEAM_FOLDERS
from si.settings import load_env

WANDB_HOST = "https://api.forge.coreweave.com"
PROJECT = "si-sandbox"

# The valid team codes, taken from the registry so this never drifts from the runner. Read from
# `registry` rather than `si.tracking` on purpose: `si.tracking` imports `wandb` at module level,
# and `si.intro` has to import cleanly on a machine where W&B is not installed.
TEAMS = frozenset(TEAM_FOLDERS)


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


def _make_log(run: Any, person: str, desc: str) -> Callable[[dict], None]:
    """Build the `log` function: prints metrics, sends them to W&B, saves a local copy."""

    def log(metrics: dict) -> None:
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

    return log


def start_run(
    person: str,
    desc: str,
    team: str = "lead",
    *,
    project: str = PROJECT,
    group: str | None = None,
    tags: tuple[str, ...] = (),
) -> tuple[Any, Callable[[dict], None]]:
    """Log in to W&B and start a run for a notebook.

    Args:
        person: your first name, lowercase.
        desc: the task slug, e.g. `01-environment` or `A9-branch-points`.
        team: your pod's team code — `study-a` (Pod A), `study-b` (Pod B), or `lead`. This is
            what puts your run with the rest of your pod's: it becomes the run-name prefix and
            a tag, so filtering a project by it shows exactly one pod's runs. Pass your own
            pod's code for pod work; the intro notebooks leave it as the default.
        project: which W&B project to log to. Keep the default (`si-sandbox`) for notebook work
            and move to `si-collection` / `si-models` / `si-eval` only for real runs.
        group: the W&B group, for runs meant to be compared side by side. Everyone in a pod
            working the same task should pass the same string — that is what collects a pod's
            runs into one comparable set. Defaults to `<team>-<desc>`, so a pod's runs for one
            task group themselves without anyone having to remember a name.
        tags: extra tags. The team is always added on top of these.

    Returns:
        `(run, log)`. Call `log({"name": value})` to record metrics and `run.finish()` at the
        end. Both work whether or not W&B is reachable.
    """
    # Fail loudly on a bad team code rather than letting it fall into the `except` below, which
    # would silently log the run locally and leave the member wondering where it went.
    if team not in TEAMS:
        raise ValueError(
            f"team must be one of {sorted(TEAMS)}, got {team!r}. Pod A is 'study-a' and Pod B "
            f"is 'study-b' — the team code is the study the pod owns, not the word 'pod'."
        )

    os.environ.setdefault("WANDB_BASE_URL", WANDB_HOST)
    # Load `.env` so a key kept there is found. Without this, a member who followed the setup
    # guide and put WANDB_API_KEY in `.env` still fell through to the local-only path below,
    # because the key-present check reads `os.environ` and nothing had populated it.
    # Real environment variables still win: `load_env` does not override them.
    load_env()
    key = _colab_secret("WANDB_API_KEY")
    if key:
        os.environ["WANDB_API_KEY"] = key

    run: Any
    # `wandb.login()` blocks forever waiting for a key to be typed in when none is set, and it
    # ignores its own `timeout=`. In a notebook that shows up as a cell that never finishes, so
    # check for a key ourselves and skip W&B entirely when there isn't one.
    if not os.environ.get("WANDB_API_KEY"):
        print("No W&B API key found, so this run is saved locally only.")
        print("That is fine for the intro tasks: everything below still works.")
        print("To record it on W&B, see 'Weights & Biases' in guide/member-setup-guide.md.")
        offline = _NoRun()
        return offline, _make_log(offline, person, desc)

    try:
        import wandb

        wandb.login(timeout=30)
        from si.tracking import init_run

        run = init_run(
            person=person,
            desc=desc,
            team=team,
            project=project,
            job_type="analysis",
            group=group if group is not None else f"{team}-{desc}",
            tags=list(tags),
        )
        print(f"W&B run: {run.name}")
        print(f"open it: {run.url}")
    except Exception as exc:
        run = _NoRun()
        name = type(exc).__name__
        if "Auth" in name or "Permission" in name or "Forbidden" in name:
            # The usual causes early in the term: the key is wrong, or the account exists but
            # has not been added to the W&B project yet.
            print(f"W&B rejected the login ({name}), so this run is saved locally only.")
            print("Check your key, and that the lead has added you to the project.")
        else:
            print(f"W&B is not reachable ({name}), so this run is saved locally only.")
        print("That is fine for the intro tasks: everything below still works.")

    return run, _make_log(run, person, desc)
