"""The QA checks (task S2).

The point of a QA check is that it fails on bad data, so every test here builds a deliberately
corrupted table and asserts the check catches it. A QA function that passes everything is worse
than no QA function, because it buys false confidence.

Marked xfail until S2 is implemented; delete the marker as you go.
"""

import pandas as pd
import pytest

from si.data.qa import (
    QAError,
    check_arms_balanced,
    check_outcomes,
    check_randomization_varied,
    check_trace,
)
from si.data.schema import OUTCOME_COLUMNS, TRACE_COLUMNS

# Applied to the tests that call into S2. The schema-contract test at the bottom deliberately
# carries no mark: it passes today and is the tripwire for a schema change.
needs_s2 = pytest.mark.xfail(reason="S2 not implemented yet", strict=False)


def _trace_row(**overrides):
    """A single valid trace row; override one field to make it invalid."""
    row = {
        "task_id": "easy/task_1000",
        "run_id": "run-1",
        "branch_id": None,
        "study": "study-b",
        "step": 1,
        "decision_point": False,
        "arm": 0,
        "rand_prob": None,
        "seed": 0,
        "action": "look",
        "observation": "You are in a kitchen.",
        "valid_action": True,
        "proposed_action": "look",
        "proposed_valid": True,
        "subgoal_progress": 0.0,
        "tokens_in": 10,
        "tokens_out": 5,
    }
    row.update(overrides)
    return row


def _outcome_row(**overrides):
    row = {
        "run_id": "run-1",
        "branch_id": None,
        "task_id": "easy/task_1000",
        "arm": 0,
        "seed": 0,
        "success": False,
        "tokens_used": 100,
        "steps_used": 30,
    }
    row.update(overrides)
    return row


# --- check_trace ---------------------------------------------------------------------------


@needs_s2
def test_a_valid_trace_passes():
    df = pd.DataFrame([_trace_row(step=i) for i in range(1, 6)])
    check_trace(df)  # must not raise


@needs_s2
def test_a_missing_column_is_caught():
    df = pd.DataFrame([_trace_row()]).drop(columns=["rand_prob"])
    with pytest.raises(QAError):
        check_trace(df)


@needs_s2
def test_duplicate_steps_in_one_run_are_caught():
    """A duplicated row silently double-weights that run in every average."""
    df = pd.DataFrame([_trace_row(step=1), _trace_row(step=1)])
    with pytest.raises(QAError):
        check_trace(df)


@needs_s2
def test_a_decision_point_without_a_probability_is_caught():
    """The most important check: this is what makes Study B's analysis causal."""
    df = pd.DataFrame([_trace_row(decision_point=True, arm=1, rand_prob=None)])
    with pytest.raises(QAError):
        check_trace(df)


@needs_s2
def test_a_probability_on_a_non_decision_point_is_caught():
    df = pd.DataFrame([_trace_row(decision_point=False, rand_prob=0.075)])
    with pytest.raises(QAError):
        check_trace(df)


@needs_s2
def test_a_zero_probability_is_caught():
    """p=0 means the arm could not have been drawn, so a row claiming it was is a contradiction."""
    df = pd.DataFrame([_trace_row(decision_point=True, arm=1, rand_prob=0.0)])
    with pytest.raises(QAError):
        check_trace(df)


@needs_s2
def test_an_unknown_arm_is_caught():
    df = pd.DataFrame([_trace_row(arm=99)])
    with pytest.raises(QAError):
        check_trace(df)


@needs_s2
def test_a_gap_in_the_steps_is_caught():
    df = pd.DataFrame([_trace_row(step=1), _trace_row(step=2), _trace_row(step=7)])
    with pytest.raises(QAError):
        check_trace(df)


@needs_s2
def test_a_study_a_row_without_a_branch_id_is_caught():
    df = pd.DataFrame([_trace_row(study="study-a", branch_id=None)])
    with pytest.raises(QAError):
        check_trace(df)


# --- check_outcomes ------------------------------------------------------------------------


@needs_s2
def test_a_valid_outcome_table_passes():
    df = pd.DataFrame(
        [_outcome_row(run_id="run-1", success=True), _outcome_row(run_id="run-2", success=False)]
    )
    check_outcomes(df)


@needs_s2
def test_duplicate_outcomes_are_caught():
    df = pd.DataFrame([_outcome_row(), _outcome_row()])
    with pytest.raises(QAError):
        check_outcomes(df)


@needs_s2
def test_a_null_success_is_caught():
    df = pd.DataFrame([_outcome_row(success=None)])
    with pytest.raises(QAError):
        check_outcomes(df)


@needs_s2
def test_negative_tokens_are_caught():
    df = pd.DataFrame([_outcome_row(tokens_used=-1)])
    with pytest.raises(QAError):
        check_outcomes(df)


@needs_s2
def test_an_outcome_that_never_varies_is_caught():
    """Zero outcome variance means no treatment effect is measurable, by construction.

    Measured 2026-11-07: the random agent at max_steps=30 on easy tasks gives success=False on
    every episode and every seed. So this is the check that would have caught a wasted
    collection run.
    """
    df = pd.DataFrame([_outcome_row(run_id=f"run-{i}", success=False) for i in range(50)])
    with pytest.raises(QAError):
        check_outcomes(df)


# --- check_arms_balanced -------------------------------------------------------------------


@needs_s2
def test_balanced_arms_pass():
    rows = [_trace_row(decision_point=True, arm=1, rand_prob=0.075) for _ in range(100)]
    rows += [_trace_row(decision_point=True, arm=2, rand_prob=0.075) for _ in range(100)]
    check_arms_balanced(pd.DataFrame(rows))


@needs_s2
def test_an_arm_drawn_far_more_often_than_its_probability_is_caught():
    """Catches a sampler whose logged probability does not describe what it actually did."""
    rows = [_trace_row(decision_point=True, arm=1, rand_prob=0.075) for _ in range(190)]
    rows += [_trace_row(decision_point=True, arm=2, rand_prob=0.075) for _ in range(10)]
    with pytest.raises(QAError):
        check_arms_balanced(pd.DataFrame(rows))


# --- check_randomization_varied ------------------------------------------------------------
#
# These come from a real collapsed set (2026-11-28). Every OTHER check in this module passes
# on that data -- including check_arms_balanced, because the arm shares matched their logged
# probabilities exactly. What was gone was variation in WHEN the draws landed.


@needs_s2
def test_varied_intervention_timing_passes():
    """A healthy set: interventions spread across many steps, early and late."""
    rows = []
    for step in range(3, 300, 3):
        rows.append(_trace_row(step=step, decision_point=True, arm=0, rand_prob=0.85))
    for step in (6, 21, 33, 48, 57, 102, 120, 147, 171, 255):
        rows.append(_trace_row(step=step, decision_point=True, arm=1, rand_prob=0.075))
    check_randomization_varied(pd.DataFrame(rows), min_distinct=10)


@needs_s2
def test_one_shared_rng_sequence_is_caught():
    """THE regression case: every run intervenes at the same two steps.

    66 runs, all seeded identically, all treated at steps 78 and 99 and nowhere else. The rows
    are individually perfect; the design is gone.
    """
    rows = []
    for run in range(66):
        for step in range(3, 300, 3):
            rows.append(
                _trace_row(
                    run_id=f"run-{run}", step=step, decision_point=True, arm=0, rand_prob=0.85
                )
            )
        for step in (78, 99):
            rows.append(
                _trace_row(
                    run_id=f"run-{run}", step=step, decision_point=True, arm=1, rand_prob=0.075
                )
            )
    with pytest.raises(QAError):
        check_randomization_varied(pd.DataFrame(rows))


@needs_s2
def test_interventions_only_ever_late_is_caught():
    """No early interventions means H3, a timing hypothesis, cannot be answered."""
    rows = [
        _trace_row(run_id=f"run-{r}", step=s, decision_point=True, arm=1, rand_prob=0.075)
        for r in range(30)
        for s in (120, 150, 180, 210, 240, 270)
    ]
    with pytest.raises(QAError):
        check_randomization_varied(pd.DataFrame(rows))


# --- the schema contract -------------------------------------------------------------------


def test_the_helper_rows_match_the_real_schema():
    """If the schema gains a field, this test fails and the helpers above get updated.

    This one does not depend on S2, so it is live from the start: it is the tripwire that tells
    the schema owner a schema change has landed.
    """
    assert set(_trace_row()) == set(TRACE_COLUMNS)
    assert set(_outcome_row()) == set(OUTCOME_COLUMNS)
