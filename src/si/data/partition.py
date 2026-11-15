"""Split one study's task list into per-member sets.

Why this exists: six people collect data that has to pool into one dataset. If two members run
the same task, the duplicate rows bias every estimate downstream, and nothing raises an error --
the dataset simply has two copies of one task wearing different `run_id`s. If a task is missed,
the dataset is quietly smaller than the preregistered size. Both failures are invisible at
collection time and expensive at analysis time.

So the split is computed, never typed. A member asks for set 2 of 3 and gets exactly the tasks
that belong to set 2, every time, on every machine.

Three properties this module guarantees, each covered by a test:

- **Covering.** Every task in the input lands in exactly one set.
- **Disjoint.** No task appears in two sets.
- **Stable.** The same inputs give the same answer on any machine, in any Python version. The
  order of the input does not matter -- the task list is sorted before splitting -- so a member
  whose `list_tasks` returns a different order still gets the same set.

Both studies draw the SAME task ids on purpose. Study A and Study B then differ only in design
(branching vs micro-randomized), not in which problems they were given, so the two can be
compared at synthesis. See `configs/study/study_b.yaml`.

Owner: the lead. Members use `tasks_for_member`; they should not need anything else here.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

__all__ = [
    "DEFAULT_N_SETS",
    "Partition",
    "partition_tasks",
    "tasks_for_member",
    "describe_partition",
]

# Three members per pod. Changing this changes everyone's set, so it is a deliberate edit, not
# a parameter members pass.
DEFAULT_N_SETS = 3


@dataclass(frozen=True)
class Partition:
    """One member's slice of a study's tasks.

    Attributes:
        study: `"study-a"` or `"study-b"`.
        set_index: 1-based set number, as members say it out loud ("set 2").
        n_sets: how many sets the study was split into.
        tasks: this member's task ids, sorted.
        all_tasks: every task in the study, sorted. Kept so a member can see the whole and
            check that their slice really is a slice of it.
    """

    study: str
    set_index: int
    n_sets: int
    tasks: tuple[str, ...]
    all_tasks: tuple[str, ...]

    def __len__(self) -> int:
        return len(self.tasks)

    @property
    def label(self) -> str:
        """The name this set is known by everywhere: W&B runs, output paths, guides."""
        return f"{self.study}-set-{self.set_index}"


def partition_tasks(tasks: Sequence[str], n_sets: int = DEFAULT_N_SETS) -> list[tuple[str, ...]]:
    """Split `tasks` into `n_sets` contiguous, near-equal groups.

    The split is deterministic: the task list is sorted first, so the result does not depend on
    the order `list_tasks` happened to return.

    When the count does not divide evenly the earlier sets take one extra task each, so sizes
    differ by at most one. With 200 tasks in 3 sets that is 67, 67, 66.

    Args:
        tasks: task ids. Duplicates are an error, not silently collapsed -- a duplicate here
            means the caller built the list wrong, and quietly deduplicating would hide that.
        n_sets: how many sets to split into.

    Returns:
        `n_sets` tuples of task ids, in set order.

    Raises:
        ValueError: if `n_sets` is not positive, if there are fewer tasks than sets, or if
            `tasks` contains duplicates.

    Examples:
        >>> partition_tasks(["c", "a", "b", "d"], n_sets=2)
        [('a', 'b'), ('c', 'd')]
        >>> [len(s) for s in partition_tasks([str(i) for i in range(200)], n_sets=3)]
        [67, 67, 66]
    """
    if n_sets < 1:
        raise ValueError(f"n_sets must be at least 1, got {n_sets}")

    ordered = sorted(tasks)
    if len(set(ordered)) != len(ordered):
        seen: set[str] = set()
        dupes = sorted({t for t in ordered if t in seen or seen.add(t)})  # type: ignore[func-returns-value]
        raise ValueError(
            f"duplicate task ids in the input: {dupes[:5]}"
            f"{'...' if len(dupes) > 5 else ''}. "
            f"Pass each task once -- a duplicate here would put the same task in the dataset twice."
        )
    if len(ordered) < n_sets:
        raise ValueError(
            f"cannot split {len(ordered)} tasks into {n_sets} sets: at least one set would be "
            f"empty. Generate more tasks first (see configs/env/textworld.yaml, `n_tasks`)."
        )

    base, extra = divmod(len(ordered), n_sets)
    out: list[tuple[str, ...]] = []
    start = 0
    for i in range(n_sets):
        size = base + (1 if i < extra else 0)
        out.append(tuple(ordered[start : start + size]))
        start += size
    return out


def tasks_for_member(
    tasks: Sequence[str],
    study: str,
    set_index: int,
    n_sets: int = DEFAULT_N_SETS,
) -> Partition:
    """Return the tasks belonging to one member's set.

    This is the function members call. Everything else here supports it.

    Args:
        tasks: every task id in the study, in any order.
        study: `"study-a"` or `"study-b"`. Recorded on the result and used in the label.
        set_index: which set, 1-based. Set 2 of 3 is `set_index=2`.
        n_sets: how many sets the study is split into.

    Returns:
        A `Partition` carrying this member's tasks and the full list they came from.

    Raises:
        ValueError: if `set_index` is outside `1..n_sets`, or if `partition_tasks` rejects
            the input.

    Examples:
        >>> p = tasks_for_member([f"medium/task_{i}" for i in range(2000, 2009)], "study-a", 2, 3)
        >>> p.label
        'study-a-set-2'
        >>> p.tasks
        ('medium/task_2003', 'medium/task_2004', 'medium/task_2005')
    """
    if not 1 <= set_index <= n_sets:
        raise ValueError(
            f"set_index must be between 1 and {n_sets}, got {set_index}. "
            f"Sets are numbered the way people say them: set 1, set 2, set 3."
        )

    groups = partition_tasks(tasks, n_sets=n_sets)
    return Partition(
        study=study,
        set_index=set_index,
        n_sets=n_sets,
        tasks=groups[set_index - 1],
        all_tasks=tuple(sorted(tasks)),
    )


def describe_partition(partition: Partition) -> str:
    """A short human-readable summary, for printing at the top of a notebook.

    Shows the member what they own and what they do not, so a wrong `set_index` is obvious
    immediately rather than after a few hours of collection.
    """
    tasks = partition.tasks
    if not tasks:
        body = "  (no tasks -- this is a bug; every set should be non-empty)"
    else:
        shown = ", ".join(tasks[:3])
        tail = f" ... {tasks[-1]}" if len(tasks) > 3 else ""
        body = f"  {shown}{tail}"

    return (
        f"{partition.label}\n"
        f"  study    : {partition.study}\n"
        f"  your set : {partition.set_index} of {partition.n_sets}\n"
        f"  tasks    : {len(tasks)} of {len(partition.all_tasks)} in the study\n"
        f"{body}"
    )
