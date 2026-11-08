"""Quality checks every dataset passes before anyone analyses it.

Both studies write rows into the same `TraceEvent`/`Outcome` schema, and every model in Weeks
7-8 reads those rows. A corrupt dataset does not raise an error downstream: it produces numbers
that are quietly wrong. These checks are the gate that stops that.

The checks are deliberately blunt assertions rather than warnings. A dataset either passes and
is safe to analyse, or it fails and gets fixed.

Owner: the schema owner — one named member of Pod A, as a second hat. The schema itself
(`schema.py`) is owned by the lead.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - import-time only, keeps pandas optional here
    import pandas as pd


class QAError(AssertionError):
    """A dataset failed a quality check. The message says which rows and why."""


def check_trace(df: pd.DataFrame) -> None:
    """Assert a table of trace rows is analysable.

    Checks, in the order they are most likely to catch a real bug:

    1. Every column in `schema.TRACE_COLUMNS` is present.
    2. No duplicate `(run_id, branch_id, step)` — a duplicate means a run was recorded twice,
       which silently double-weights it in every average.
    3. `rand_prob` is non-null wherever `decision_point` is True, and null elsewhere. **This is
       the one that matters most.** Study B's analysis reweights by `rand_prob`; a null or wrong
       probability at a decision point makes the estimate non-causal while raising no error.
    4. `rand_prob` is in (0, 1]. A probability of 0 means the arm could not have been drawn, so
       a row claiming it was is a contradiction.
    5. `arm` is always a valid `Intervention` value.
    6. `step` is non-negative, and steps within a run are consecutive with no gaps.
    7. Study A rows carry a `branch_id`; Study B rows do not.

    Args:
        df: trace rows, one per agent step.

    Raises:
        QAError: on the first failing check, naming the offending rows.

    Owner: task S2.
    """
    raise NotImplementedError("S2: owned by the schema owner. See guide/studies/schema-notes.md.")


def check_outcomes(df: pd.DataFrame) -> None:
    """Assert a table of outcome rows is analysable.

    Checks:

    1. Every column in `schema.OUTCOME_COLUMNS` is present.
    2. One row per `(run_id, branch_id, arm, seed)`, no duplicates.
    3. `success` is boolean, never null. It is decided by the environment only — if this column
       was ever filled by a model or a person, the study is invalid.
    4. `tokens_used` and `steps_used` are non-negative.
    5. **The outcome actually varies.** If `success` is all-True or all-False within a
       `(task difficulty, step budget)` group, no treatment effect is measurable from that
       group, however good the agent is: every arm difference is exactly zero by construction.
       Measured on 2026-11-07, the random agent at `max_steps=30` on easy tasks gives
       `success = False` for every episode and every seed, so this is a live risk and not a
       hypothetical one. Report it loudly rather than letting Week 7 discover it.

    Args:
        df: outcome rows, one per continuation (Study A) or full run (Study B).

    Raises:
        QAError: on the first failing check, naming the offending rows.

    Owner: task S2.
    """
    raise NotImplementedError("S2: owned by the schema owner. See guide/studies/schema-notes.md.")


def check_arms_balanced(df: pd.DataFrame, tolerance: float = 0.15) -> None:
    """Assert the arms were assigned about as often as their probabilities claim.

    This is the empirical counterpart to the unit tests on `sample_intervention`: the tests
    prove the function is right, this proves the data that came out of a real run is right.
    A mismatch means something between the sampler and the written row dropped or re-ordered
    assignments.

    Args:
        df: trace rows, filtered to decision points.
        tolerance: allowed relative gap between the observed rate and the mean `rand_prob`.

    Raises:
        QAError: if an arm's observed share differs from its logged probability by more than
            `tolerance`.

    Owner: task S2.
    """
    raise NotImplementedError("S2: owned by the schema owner. See guide/studies/schema-notes.md.")
