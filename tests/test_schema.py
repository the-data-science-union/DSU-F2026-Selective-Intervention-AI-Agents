from si.data.schema import OUTCOME_COLUMNS, TRACE_COLUMNS


def test_trace_columns():
    assert TRACE_COLUMNS == (
        "task_id", "run_id", "branch_id", "study", "step", "decision_point", "arm",
        "rand_prob", "seed", "action", "observation", "valid_action",
        "proposed_action", "proposed_valid", "subgoal_progress",
        "tokens_in", "tokens_out",
    )  # fmt: skip


def test_outcome_columns():
    assert OUTCOME_COLUMNS == (
        "run_id", "branch_id", "task_id", "arm", "seed", "success", "tokens_used", "steps_used",
    )  # fmt: skip
