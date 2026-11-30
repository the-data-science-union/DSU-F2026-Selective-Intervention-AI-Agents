"""The two leaderboards the project reports, and the one way to write to them.

Six members train six different models on the same data. Without one writer they would each
invent a row shape and the "comparison" at the end would be six incomparable numbers, so this
module owns the schema and every notebook calls `submit_estimator` / `submit_policy`.

The two tables come from the infrastructure plan section 3.5:

- **Estimator leaderboard** -- how well a model estimates the BENEFIT of intervening:
  Qini/AUUC against a constant-effect baseline, absolute error against the ground-truth
  slice, calibration, training time.
- **Policy leaderboard** -- how well a supervisor built from those estimates actually does:
  doubly robust policy value at a MATCHED TOKEN BUDGET, with rescue and harm rates.

The headline number of the whole project is one cell of the policy table: H4 asks whether a
benefit-targeting policy beats a risk-threshold one at the same token budget. Everything else
is support.

Rows are append-only JSONL so two members running at once cannot clobber each other, and a
re-run by the same person for the same model replaces that entry at render time rather than
double-counting it.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from si.paths import get_paths

ESTIMATOR_FILE = "estimators.jsonl"
POLICY_FILE = "policies.jsonl"

# The arms, repeated here so a notebook never hard-codes an integer.
ARM_NAMES = {0: "T0_CONTINUE", 1: "T1_REFLECT", 2: "T2_ROLLBACK"}


def leaderboard_dir(base: Path | str | None = None) -> Path:
    """Where the leaderboards live, created on demand.

    Resolved through `si.paths` rather than a relative path, so a notebook works whether its
    cwd is the repo root, `pods/study-a/training/`, or `/content/<repo>` on Colab -- the three
    places members actually run from.
    """
    if base is not None:
        out = Path(base)
    else:
        # `results/` is not one of si.paths' declared directories (those are the ones that are
        # env-overridable and gitignored); it is committed data, anchored at the repo root.
        out = get_paths().repo_root / "results" / "leaderboard"
    out.mkdir(parents=True, exist_ok=True)
    return out


def _provenance() -> dict[str, Any]:
    """Enough to find the code that produced a row, months later."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"], capture_output=True, text=True, timeout=10
            ).stdout.strip()
        )
    except Exception:  # noqa: BLE001 - provenance must never break a submission
        commit, dirty = "", False
    return {
        "submitted_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "git_commit": commit,
        "git_dirty": dirty,
        "python": platform.python_version(),
        "host": platform.node(),
    }


@dataclass
class EstimatorEntry:
    """One member's estimator, scored.

    `qini` is the metric H2 turns on: can the model RANK states where intervening helps above
    states where it does not? A model with no ranking ability scores ~0 however accurate its
    average is, which is the point -- a constant-effect model can have low error and be useless
    for targeting.
    """

    person: str
    study: str  # "study-a" | "study-b"
    model: str  # e.g. "lightgbm-risk", "x-learner", "tarnet"
    family: str  # "risk" | "meta-learner" | "neural" | "forest" | "excursion" | "ope"
    n_train: int
    n_eval: int
    qini: float | None = None  # Qini / AUUC vs a constant-effect baseline
    qini_baseline: float | None = None  # the constant-effect baseline it must beat
    pehe: float | None = None  # sqrt mean (tau_hat - tau_true)^2, ground-truth slice
    mae_tau: float | None = None  # absolute error vs ground truth
    calibration_slope: float | None = None  # 1.0 is perfect
    train_seconds: float | None = None
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=_provenance)


@dataclass
class PolicyEntry:
    """One supervisor policy, evaluated off-policy.

    `dr_value` at `mean_tokens` is the project's headline: H4 is defined at a MATCHED token
    budget, so a value reported without its token cost is not an answer. T1 adds a reflect
    message and T2 re-runs rolled-back steps, so an unmatched comparison makes intervening
    look free.
    """

    person: str
    study: str
    policy: str  # e.g. "never", "risk-threshold", "llm-critic", "uplift-greedy", "dr-tree"
    n_eval: int
    dr_value: float | None = None  # doubly robust policy value
    dr_se: float | None = None  # task-clustered standard error
    dr_ci_low: float | None = None
    dr_ci_high: float | None = None
    mean_tokens: float | None = None  # the budget the value was achieved at
    intervention_rate: float | None = None  # share of decision points treated
    rescue_rate: float | None = None  # failed under T0, succeeded under the policy
    harm_rate: float | None = None  # succeeded under T0, failed under the policy
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=_provenance)


def _validate(entry: EstimatorEntry | PolicyEntry) -> None:
    """Refuse a row that would quietly corrupt the comparison.

    Checked here rather than left to each notebook, because a malformed row does not raise at
    write time -- it surfaces as a nonsense leaderboard at the end of the quarter.
    """
    if not entry.person or not entry.person.replace("-", "").isalnum():
        raise ValueError(f"person must be a simple name, got {entry.person!r}")
    if entry.study not in ("study-a", "study-b"):
        raise ValueError(f"study must be 'study-a' or 'study-b', got {entry.study!r}")
    for f in fields(entry):
        v = getattr(entry, f.name)
        if f.name.endswith(("_rate", "_slope")) and v is not None and not 0.0 <= v <= 2.0:
            raise ValueError(f"{f.name} looks wrong at {v} -- a rate is a share, not a percent")
    if isinstance(entry, PolicyEntry) and entry.dr_value is not None and entry.mean_tokens is None:
        raise ValueError(
            "a policy value without mean_tokens is not an answer to H4: the hypothesis is "
            "defined at a matched token budget, so the cost has to travel with the value"
        )


def submit_estimator(entry: EstimatorEntry, base: Path | str | None = None) -> Path:
    """Append one estimator result. Returns the file written."""
    _validate(entry)
    path = leaderboard_dir(base) / ESTIMATOR_FILE
    _append(path, asdict(entry))
    return path


def submit_policy(entry: PolicyEntry, base: Path | str | None = None) -> Path:
    """Append one policy result. Returns the file written."""
    _validate(entry)
    path = leaderboard_dir(base) / POLICY_FILE
    _append(path, asdict(entry))
    return path


def _append(path: Path, row: dict[str, Any]) -> None:
    """Append one JSON line, flushed, so a killed kernel cannot leave a half row."""
    line = json.dumps(row, default=str)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def read_entries(kind: str, base: Path | str | None = None) -> list[dict[str, Any]]:
    """Every row of one leaderboard, newest submission per (person, model) kept.

    A member who re-runs their notebook should replace their own entry, not appear twice --
    otherwise the person who iterated most looks like the biggest contributor.
    """
    name = {"estimator": ESTIMATOR_FILE, "policy": POLICY_FILE}[kind]
    path = leaderboard_dir(base) / name
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a truncated line from a killed kernel: skip, do not fail the render
    key = "model" if kind == "estimator" else "policy"
    latest: dict[tuple[str, str, str], dict[str, Any]] = {}
    for r in rows:
        latest[(r.get("person", ""), r.get("study", ""), r.get(key, ""))] = r
    return list(latest.values())
