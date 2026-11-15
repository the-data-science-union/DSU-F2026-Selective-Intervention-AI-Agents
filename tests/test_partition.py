"""The task split has to be covering, disjoint and stable, or the pooled dataset is wrong.

These are not style tests. Each one stands for a failure that produces a plausible-looking
dataset and no error message:

- not covering  -> the dataset is quietly smaller than the preregistered size
- not disjoint  -> one task contributes twice and biases every estimate
- not stable    -> two members disagree about who owns a task, and both or neither run it
"""

from __future__ import annotations

import pytest

from si.data.partition import (
    DEFAULT_N_SETS,
    describe_partition,
    partition_tasks,
    tasks_for_member,
)


def tasks(n: int, start: int = 2000) -> list[str]:
    """`n` TextWorld-shaped task ids."""
    return [f"medium/task_{start + i}" for i in range(n)]


# --- the three guarantees -------------------------------------------------------------------


@pytest.mark.parametrize("n_tasks", [3, 9, 20, 67, 200, 201, 202])
def test_every_task_lands_in_exactly_one_set(n_tasks):
    """Covering and disjoint, checked together: the union is the input and nothing repeats."""
    source = tasks(n_tasks)
    groups = partition_tasks(source, n_sets=DEFAULT_N_SETS)

    pooled = [t for g in groups for t in g]
    assert sorted(pooled) == sorted(source), "the sets do not reconstruct the input"
    assert len(pooled) == len(set(pooled)), "a task appears in more than one set"


def test_input_order_does_not_change_the_answer():
    """A member whose `list_tasks` returns a different order must still get the same set.

    This is the one that silently breaks pooling: two members, same set number, different tasks.
    """
    source = tasks(50)
    forward = partition_tasks(source)
    backward = partition_tasks(list(reversed(source)))
    shuffled = partition_tasks(source[17:] + source[:17])

    assert forward == backward == shuffled


@pytest.mark.parametrize("n_tasks,expected", [(200, [67, 67, 66]), (9, [3, 3, 3]), (4, [2, 1, 1])])
def test_sizes_differ_by_at_most_one(n_tasks, expected):
    """Earlier sets take the remainder, so nobody gets a much larger share than anyone else."""
    sizes = [len(g) for g in partition_tasks(tasks(n_tasks), n_sets=3)]
    assert sizes == expected
    assert max(sizes) - min(sizes) <= 1


# --- the member-facing call -----------------------------------------------------------------


def test_each_set_index_returns_its_own_slice():
    source = tasks(9)
    got = [tuple(tasks_for_member(source, "study-a", i).tasks) for i in (1, 2, 3)]

    assert got[0] == ("medium/task_2000", "medium/task_2001", "medium/task_2002")
    assert got[1] == ("medium/task_2003", "medium/task_2004", "medium/task_2005")
    assert got[2] == ("medium/task_2006", "medium/task_2007", "medium/task_2008")


def test_both_studies_draw_the_same_tasks():
    """Study A set 2 and Study B set 2 must be the identical task list.

    This is the whole point of using one pool: the studies differ by design, not by which
    problems they were handed, so they can be compared at synthesis.
    """
    source = tasks(200)
    a = tasks_for_member(source, "study-a", 2)
    b = tasks_for_member(source, "study-b", 2)

    assert a.tasks == b.tasks
    assert a.label == "study-a-set-2"
    assert b.label == "study-b-set-2"


def test_partition_keeps_the_full_list_for_checking():
    source = tasks(20)
    p = tasks_for_member(source, "study-a", 1)

    assert p.all_tasks == tuple(sorted(source))
    assert set(p.tasks) <= set(p.all_tasks)
    assert len(p) == len(p.tasks)


# --- refusals: each one is a mistake a member could plausibly make ---------------------------


@pytest.mark.parametrize("bad", [0, 4, -1])
def test_a_set_index_outside_the_range_is_refused(bad):
    """Typing `set_index=4` for a 3-way split should say so, not return an empty list."""
    with pytest.raises(ValueError, match=r"set_index must be between 1 and 3"):
        tasks_for_member(tasks(9), "study-a", bad)


def test_duplicate_tasks_are_refused():
    """A duplicate in the input would put one task in the dataset twice."""
    with pytest.raises(ValueError, match=r"duplicate task ids"):
        partition_tasks(["a", "b", "a"])


def test_too_few_tasks_is_refused_with_a_pointer_to_the_fix():
    """Fewer tasks than sets would hand someone an empty set and no explanation."""
    with pytest.raises(ValueError, match=r"n_tasks"):
        partition_tasks(["a", "b"], n_sets=3)


def test_describe_names_the_set_and_the_counts():
    text = describe_partition(tasks_for_member(tasks(200), "study-b", 3))

    assert "study-b-set-3" in text
    assert "3 of 3" in text
    assert "66 of 200" in text
