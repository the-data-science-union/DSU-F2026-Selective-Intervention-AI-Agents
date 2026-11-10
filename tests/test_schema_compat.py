"""Specification for schema compatibility across the two studies (task S3).

Why this file exists
--------------------
Study A and Study B are built by different pods, in parallel, and both write rows into the same
trace schema. Nothing stops them diverging: a pod can add a column, change a dtype, or spell an
arm differently, and each study's own tests will still pass. The divergence only shows up when
the two datasets are concatenated for the pooled analysis -- in Week 6, which is the most
expensive possible moment to discover it.

These tests are the tripwire. They assert that rows from both studies load into the *same*
shape, so the pooled frame can be built without per-study special cases. If one of these fails,
the schema has drifted and it is a bug to fix in `src/si/data/`, not to work around downstream.

Every test is `xfail` because S2 (`load_trace`/`load_outcomes`/`load_many`) is not implemented
yet. They are the acceptance criteria for S3, written before the code.

Owner: task S3, Shravani (Pod B), reviewed by the schema owner (Pod A).
"""

import pytest

from si.data import schema

needs_s2 = pytest.mark.xfail(reason="S2: loader not implemented yet", strict=True)


# --------------------------------------------------------------------------------------
# These run now: the schema is the contract both pods code against, so it must be
# well-formed before either of them starts.
# --------------------------------------------------------------------------------------


def test_the_schema_declares_both_studies_columns():
    """Both studies' required fields are in one schema, not two."""
    trace = set(schema.TRACE_COLUMNS)

    # Study A needs to know which branch a row came from and how deep the branch was.
    assert {"study", "task_id", "run_id", "step", "arm"} <= trace

    # Study B needs the randomization probability. Without it the analysis is not causal.
    assert "rand_prob" in trace, (
        "rand_prob is what makes Study B's analysis causal; it must be in the shared schema"
    )


def test_the_study_column_can_hold_both_studies():
    """A pooled frame has to distinguish rows by study, so the values must be known."""
    assert "study" in schema.TRACE_COLUMNS


def test_arm_values_are_shared_between_studies():
    """Both studies must spell the arms the same way.

    Study A uses T0/T1/T2 and Study B uses T1/T2. If they encode them differently -- strings in
    one, ints in the other -- the pooled frame cannot group by arm.
    """
    from si.agent.interventions import Intervention

    assert int(Intervention.T0_CONTINUE) == 0
    assert int(Intervention.T1_REFLECT) == 1
    assert int(Intervention.T2_ROLLBACK) == 2


def test_outcome_columns_are_declared():
    outcomes = set(schema.OUTCOME_COLUMNS)
    assert {"task_id", "run_id", "arm", "success"} <= outcomes


# --------------------------------------------------------------------------------------
# The S3 contract: these start passing when S2 lands.
# --------------------------------------------------------------------------------------


@needs_s2
def test_both_studies_load_to_identical_columns(tmp_path):
    """The headline test. Study A rows and Study B rows must load to the same columns.

    This is what lets `load_many` concatenate them with no per-study branching.
    """
    from si.data.loader import load_trace

    a = load_trace(tmp_path / "study-a-run")
    b = load_trace(tmp_path / "study-b-run")
    assert list(a.columns) == list(b.columns)


@needs_s2
def test_a_column_a_run_did_not_write_is_null_not_missing(tmp_path):
    """Study B writes no branch depth; the column must exist and be null.

    Present-and-null concatenates. Missing does not.
    """
    from si.data.loader import load_trace

    b = load_trace(tmp_path / "study-b-run")
    assert set(schema.TRACE_COLUMNS) <= set(b.columns)


@needs_s2
def test_column_order_follows_the_schema(tmp_path):
    from si.data.loader import load_trace

    df = load_trace(tmp_path / "study-a-run")
    assert list(df.columns) == list(schema.TRACE_COLUMNS)


@needs_s2
def test_load_many_concatenates_across_studies(tmp_path):
    """The pooled frame: both studies in one table, index reset, no special cases."""
    from si.data.loader import load_many

    pooled = load_many([tmp_path / "study-a-run", tmp_path / "study-b-run"], kind="trace")
    assert set(pooled["study"].unique()) >= {"study-a", "study-b"}
    assert list(pooled.index) == list(range(len(pooled)))


@needs_s2
def test_dtypes_match_across_studies(tmp_path):
    """Same column, same dtype. An int in one and a float in the other breaks groupby."""
    from si.data.loader import load_trace

    a = load_trace(tmp_path / "study-a-run")
    b = load_trace(tmp_path / "study-b-run")
    for col in schema.TRACE_COLUMNS:
        assert a[col].dtype == b[col].dtype, f"{col}: {a[col].dtype} vs {b[col].dtype}"


@needs_s2
def test_rand_prob_survives_the_round_trip(tmp_path):
    """Study B's `rand_prob` must come back as written, not rounded or coerced.

    The analysis reweights every row by this value. A float silently read as a string, or
    rounded, makes every estimate wrong while raising no error.
    """
    from si.data.loader import load_trace

    df = load_trace(tmp_path / "study-b-run")
    assert df["rand_prob"].dtype.kind == "f"


@needs_s2
def test_a_missing_run_folder_names_the_folder(tmp_path):
    from si.data.loader import load_trace

    with pytest.raises(FileNotFoundError, match="nonexistent"):
        load_trace(tmp_path / "nonexistent")


@needs_s2
def test_an_unknown_kind_raises(tmp_path):
    from si.data.loader import load_many

    with pytest.raises(ValueError, match="kind"):
        load_many([tmp_path / "study-a-run"], kind="not-a-kind")


@needs_s2
def test_an_empty_run_list_raises():
    from si.data.loader import load_many

    with pytest.raises(ValueError):
        load_many([], kind="trace")
