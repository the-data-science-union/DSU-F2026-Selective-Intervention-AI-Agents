"""Resume has to be correct, or an interrupted member loses work and money.

The cases below are the ones that actually happen: a kernel dies mid-set, a process is killed
while writing, someone re-runs the whole loop "just to be safe".
"""

from __future__ import annotations

import json

import pytest

from si.data.collect import CollectionStore
from si.data.schema import Outcome, TraceEvent


def trace_row(task_id: str, step: int = 0) -> TraceEvent:
    return TraceEvent(
        task_id=task_id,
        run_id=f"{task_id}-run",
        branch_id=None,
        study="study-a",
        step=step,
        decision_point=False,
        arm=0,
        rand_prob=None,
        seed=0,
        action="look",
        observation="a room",
        valid_action=True,
        subgoal_progress=0.0,
        tokens_in=100,
        tokens_out=10,
    )


def outcome_row(task_id: str, success: bool = True) -> Outcome:
    return Outcome(
        run_id=f"{task_id}-run",
        branch_id=None,
        task_id=task_id,
        arm=0,
        seed=0,
        success=success,
        tokens_used=110,
        steps_used=1,
    )


@pytest.fixture
def store(tmp_path):
    return CollectionStore.open("study-a-set-1", root=tmp_path)


# --- resume ---------------------------------------------------------------------------------


def test_a_fresh_store_has_everything_remaining(store):
    tasks = ["medium/task_2000", "medium/task_2001"]
    assert store.remaining(tasks) == tasks


def test_finished_tasks_are_skipped_on_resume(store):
    tasks = ["medium/task_2000", "medium/task_2001", "medium/task_2002"]

    store.append_trace([trace_row(tasks[0])])
    store.finish_task(outcome_row(tasks[0]))

    assert store.remaining(tasks) == tasks[1:]


def test_resume_survives_reopening_the_store(tmp_path):
    """The real case: the kernel died, the member reopens the notebook tomorrow."""
    tasks = ["medium/task_2000", "medium/task_2001"]

    first = CollectionStore.open("study-b-set-3", root=tmp_path)
    first.append_trace([trace_row(tasks[0])])
    first.finish_task(outcome_row(tasks[0]))

    reopened = CollectionStore.open("study-b-set-3", root=tmp_path)
    assert reopened.remaining(tasks) == ["medium/task_2001"]
    assert reopened.counts()["tasks_done"] == 1


def test_a_task_with_trace_but_no_outcome_is_re_run(store):
    """Interrupted halfway: the trace landed, the outcome did not.

    That task must be re-run, not treated as done -- a half trajectory in the dataset is worse
    than a missing one, because nothing downstream can tell it is truncated.
    """
    task = "medium/task_2000"
    store.append_trace([trace_row(task, step=0), trace_row(task, step=1)])

    assert store.remaining([task]) == [task]


def test_a_truncated_final_line_does_not_break_resume(store):
    """A process killed mid-write leaves half a line. The set must still be resumable."""
    task = "medium/task_2000"
    store.finish_task(outcome_row(task))
    with store.outcome_path.open("a") as fh:
        fh.write('{"task_id": "medium/task_20')  # killed here

    assert store.completed_tasks() == {task}
    assert store.remaining([task, "medium/task_2001"]) == ["medium/task_2001"]


# --- schema enforcement at write time -------------------------------------------------------


def test_rows_are_written_with_exactly_the_schema_columns(store):
    store.append_trace([trace_row("medium/task_2000")])

    written = json.loads(store.trace_path.read_text().strip())
    from si.data.schema import TRACE_COLUMNS

    assert tuple(written) == TRACE_COLUMNS


def test_a_row_missing_a_field_is_refused_at_write_time(store):
    """Catching this now costs nothing; catching it at analysis means re-collecting."""
    with pytest.raises(ValueError, match=r"missing"):
        store.append_trace([{"task_id": "medium/task_2000", "step": 0}])


def test_a_row_with_an_unexpected_field_is_refused(store):
    bad = {**{k: v for k, v in trace_row("t").__dict__.items()}, "note": "extra"}
    with pytest.raises(ValueError, match=r"unexpected"):
        store.append_trace([bad])


def test_a_non_row_object_is_refused_with_a_pointer_to_the_schema(store):
    with pytest.raises(TypeError, match=r"si.data.schema"):
        store.append_trace(["medium/task_2000"])


# --- progress -------------------------------------------------------------------------------


def test_progress_reports_done_and_remaining(store):
    tasks = [f"medium/task_{2000 + i}" for i in range(4)]
    store.finish_task(outcome_row(tasks[0]))

    line = store.progress(tasks)
    assert "1/4" in line
    assert "3 to go" in line


def test_progress_says_complete_when_the_set_is_done(store):
    tasks = ["medium/task_2000"]
    store.finish_task(outcome_row(tasks[0]))

    assert "set complete" in store.progress(tasks)


def test_appending_nothing_writes_nothing(store):
    assert store.append_trace([]) == 0
    assert not store.trace_path.exists()
