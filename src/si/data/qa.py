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


def check_randomization_varied(df: pd.DataFrame, min_distinct: int = 20) -> None:
    """Assert the randomization actually varied across runs, not just within one.

    Every other check in this module can pass on a dataset whose design has collapsed. On
    2026-11-28 a full Study B set did exactly that: schema exact on all 12,091 rows, no
    duplicates, `rand_prob` correctly marginal at 0.075/0.85/1.0, both treatment arms present,
    9.3% invalid-action rate -- and completely unusable. The collection loop had called its
    runner without a seed, so all 66 tasks reused `seed=0`, the driver's `random.Random(seed)`
    drew the identical sequence every time, and **every run intervened at steps 78 and 99 and
    nowhere else**: 2 distinct intervention steps across the set instead of ~42.

    Note that `check_arms_balanced` passes on that data. Arm shares matched their logged
    probabilities exactly; what was missing was variation in *when* the draws landed. So this
    is a separate check, not a stronger version of that one.

    Checks:

    1. The randomized quantity takes at least `min_distinct` distinct values across the set --
       intervention `step` for Study B, branch step for Study A. A value of 1 or 2 means one
       shared RNG sequence.
    2. No single value holds more than ~25% of the draws.
    3. Both early (step <= 40) and late (step > 40) interventions occur. H3 is a timing
       hypothesis; it is unanswerable without both.
    4. The observed number of interventions is within ~2x of the analytic prediction,
       `n_decision_points * n_runs * p`.
    5. The untreated group is not ~100% successful. If it is, it is not a control group but the
       set of runs that finished before any intervention could fire -- selection on run length.
       The collapsed set showed 100% untreated against 27.9% treated this way.

    Args:
        df: trace rows for one collected set.
        min_distinct: how many distinct values of the randomized quantity to require.

    Raises:
        QAError: naming the collapsed quantity and how many distinct values it took.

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
