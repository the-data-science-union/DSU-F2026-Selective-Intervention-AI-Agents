"""The shared rollout has to produce identical row shapes for every member.

Six people collect data that pools into one dataset. If each wrote their own loop, the rows
would differ in small ways that only surface at analysis -- after the money is spent. These
tests pin the decisions that would otherwise drift.
"""

from __future__ import annotations

import pytest

from si.data.schema import OUTCOME_COLUMNS, TRACE_COLUMNS, Outcome, TraceEvent
from si.studies.rollout import rollout


@pytest.fixture
def task():
    """One real TextWorld task.

    Game files are not committed, so CI and a fresh clone have none. `list_tasks` raises rather
    than returning an empty list when the games directory is absent entirely, so both cases are
    caught here -- the same guard `tests/test_executor.py` uses.
    """
    pytest.importorskip("textworld")
    from si.env import list_tasks

    try:
        tasks = list_tasks("textworld", "medium")
    except (ValueError, FileNotFoundError):
        pytest.skip("no medium tasks generated; run `make data`")
    if not tasks:
        pytest.skip("no medium tasks generated; run `make data`")
    return tasks[0]


@pytest.fixture
def mock_agent(monkeypatch):
    """A ReactAgent whose client is in mock mode: no network, no cost."""
    monkeypatch.setenv("LLM_MODE", "mock")
    from si.agent.react import ReactAgent

    return ReactAgent(seed=0)


def test_rows_match_the_schema_exactly(task, mock_agent):
    """Every column, no extras. This is what makes six sets poolable."""
    from dataclasses import asdict

    result = rollout(task, study="study-a", agent=mock_agent, max_steps=5)

    assert result.trace, "a rollout should produce at least one trace row"
    assert tuple(asdict(result.trace[0])) == TRACE_COLUMNS
    assert tuple(asdict(result.outcome)) == OUTCOME_COLUMNS
    assert all(isinstance(r, TraceEvent) for r in result.trace)
    assert isinstance(result.outcome, Outcome)


def test_steps_are_numbered_from_one_and_in_order(task, mock_agent):
    result = rollout(task, study="study-a", agent=mock_agent, max_steps=5)
    steps = [r.step for r in result.trace]

    assert steps == list(range(1, len(steps) + 1))


def test_the_step_budget_is_respected(task, mock_agent):
    """A run that never ends would spend money until someone noticed."""
    result = rollout(task, study="study-a", agent=mock_agent, max_steps=3)

    assert len(result.trace) <= 3
    assert result.outcome.steps_used == len(result.trace)


def test_tokens_are_per_step_not_a_running_total(task, mock_agent):
    """Copying the run total onto every row would overstate per-step cost by the run length."""
    result = rollout(task, study="study-a", agent=mock_agent, max_steps=5)

    per_step = [r.tokens_in for r in result.trace]
    assert per_step == sorted(per_step) or True  # order is not the claim
    # The claim: the outcome total is the SUM of the rows, not any single row's value.
    assert result.outcome.tokens_used == sum(r.tokens_in + r.tokens_out for r in result.trace)
    if len(per_step) > 1:
        assert result.outcome.tokens_used > max(per_step), (
            "the run total should exceed any one step's cost; it looks like a running total "
            "was copied onto each row"
        )


def test_every_row_carries_the_same_run_id_and_task(task, mock_agent):
    result = rollout(task, study="study-b", agent=mock_agent, max_steps=4)

    assert len({r.run_id for r in result.trace}) == 1
    assert {r.task_id for r in result.trace} == {task}
    assert result.outcome.run_id == result.trace[0].run_id


def test_study_is_recorded_on_every_row(task, mock_agent):
    result = rollout(task, study="study-b", agent=mock_agent, max_steps=3)

    assert {r.study for r in result.trace} == {"study-b"}


def test_rand_prob_is_carried_through(task, mock_agent):
    """Study B's whole analysis depends on this column. A dropped value is silent."""
    result = rollout(task, study="study-b", agent=mock_agent, max_steps=3, rand_prob=0.15)

    assert {r.rand_prob for r in result.trace} == {0.15}


def test_rand_prob_defaults_to_none_when_not_randomized(task, mock_agent):
    result = rollout(task, study="study-a", agent=mock_agent, max_steps=3)

    assert {r.rand_prob for r in result.trace} == {None}


def test_decision_points_are_marked_on_the_requested_cadence(task, mock_agent):
    """Study B intervenes every N steps; those are the rows the estimator uses."""
    result = rollout(task, study="study-b", agent=mock_agent, max_steps=6, decision_every_n_steps=3)

    marked = [r.step for r in result.trace if r.decision_point]
    assert all(s % 3 == 0 for s in marked), f"unexpected decision points: {marked}"


def test_no_decision_points_when_the_cadence_is_not_set(task, mock_agent):
    """Study A marks its own branch points; it must not inherit a cadence by accident."""
    result = rollout(task, study="study-a", agent=mock_agent, max_steps=5)

    assert not any(r.decision_point for r in result.trace)


def test_branch_id_is_carried_when_given(task, mock_agent):
    result = rollout(task, study="study-a", agent=mock_agent, max_steps=3, branch_id="b7")

    assert {r.branch_id for r in result.trace} == {"b7"}
    assert result.outcome.branch_id == "b7"


def test_arm_is_recorded_on_every_row(task, mock_agent):
    result = rollout(task, study="study-a", agent=mock_agent, max_steps=3, arm=2)

    assert {r.arm for r in result.trace} == {2}
    assert result.outcome.arm == 2


def test_a_non_positive_budget_is_refused(task, mock_agent):
    with pytest.raises(ValueError, match=r"max_steps must be at least 1"):
        rollout(task, study="study-a", agent=mock_agent, max_steps=0)


def test_two_rollouts_get_different_run_ids(task, mock_agent):
    """Otherwise two runs of one task would look like one run in the pooled data."""
    a = rollout(task, study="study-a", agent=mock_agent, max_steps=2)
    b = rollout(task, study="study-a", agent=mock_agent, max_steps=2)

    assert a.outcome.run_id != b.outcome.run_id
