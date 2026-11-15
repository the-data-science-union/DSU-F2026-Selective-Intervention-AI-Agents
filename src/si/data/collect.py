"""Write a member's collected rows to disk, one task at a time, so work can stop and resume.

Why this exists: a member's set is tens of tasks and hours of wall-clock. Laptops sleep, kernels
restart, people go to class. Without resume, every interruption costs the whole session's work
and the money already spent on it -- and the natural reaction, "just run it again overnight", is
how a budget disappears.

The design is deliberately boring, because the failure it prevents is silent data loss:

- **Append-only JSONL.** One file for trace rows, one for outcomes. A crash mid-write loses at
  most the line being written, never the file.
- **A task is finished only when its outcome row is written.** Resume reads the outcome file,
  not the trace file, so a task interrupted halfway is re-run from the start rather than left
  as a half-trajectory in the dataset.
- **`flush()` after every task.** Python buffers writes; an unflushed buffer is exactly what is
  lost when a kernel dies. The cost is negligible at one task per few minutes.

What this module does NOT do: it does not decide what a row contains. That is
`si.data.schema`, which both studies share. This module only puts rows on disk and tells you
which tasks still need running.

Owner: the lead. Members call `CollectionStore.open`, `remaining`, `append_trace`,
`finish_task`.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from si.data.schema import OUTCOME_COLUMNS, TRACE_COLUMNS
from si.paths import get_paths

__all__ = ["CollectionStore", "collection_dir", "results_dir"]

TRACE_FILE = "trace.jsonl"
OUTCOME_FILE = "outcomes.jsonl"

# Collected rows live in the repo, not in `outputs/`.
#
# `outputs/` is gitignored, which is right for run folders and scratch but wrong for the thing
# the project exists to produce. A member works on their own branch, collects their third of a
# study, and opens a pull request: the rows should ride along with it, so merging to `main`
# accumulates the dataset instead of leaving it on six laptops.
#
# Size is why this is safe: a trace row is ~580 bytes, so a member's 67-task set is ~19 MB and
# the whole project ~97 MB -- under GitHub's 100 MB per-file limit, and JSONL compresses well.
RESULTS_ROOT = "results"


def results_dir(study: str, set_index: int, root: Path | None = None) -> Path:
    """Where a member's collected rows live **inside the repo**, so a PR carries them.

    Args:
        study: `"study-a"` or `"study-b"`.
        set_index: 1-based set number.
        root: repo root. Defaults to the project root.

    Returns:
        `results/<study>/set-<n>/`, created if missing.

    Examples:
        >>> results_dir("study-a", 2).name
        'set-2'
    """
    base = Path(root) if root is not None else get_paths().repo_root
    out = base / RESULTS_ROOT / study / f"set-{set_index}"
    out.mkdir(parents=True, exist_ok=True)
    return out


def collection_dir(label: str, root: Path | None = None) -> Path:
    """Where one member's collection lives, by set label.

    Prefer `results_dir` for real collection: it puts rows inside the repo so a pull request
    carries them. This stays for scratch and for tests that want a temporary directory.

    Args:
        label: the set label, e.g. `study-a-set-2`. Comes from `Partition.label`, so the
            directory name and the W&B run name agree without anyone typing either twice.
        root: parent directory. Defaults to the project's outputs dir.

    Returns:
        `<root>/collections/<label>/`, created if missing.
    """
    base = root if root is not None else get_paths().outputs_dir
    out = Path(base) / "collections" / label
    out.mkdir(parents=True, exist_ok=True)
    return out


def _as_row(obj: Any, columns: Sequence[str], kind: str) -> dict[str, Any]:
    """Coerce a dataclass or mapping into a plain dict with exactly `columns`.

    Rejecting unknown and missing fields here, at write time, is the point: a typo'd field name
    discovered during analysis means re-collecting, and re-collecting means paying again.
    """
    if is_dataclass(obj) and not isinstance(obj, type):
        row = asdict(obj)
    elif isinstance(obj, dict):
        row = dict(obj)
    else:
        raise TypeError(
            f"{kind} rows must be a {kind} dataclass or a dict, got {type(obj).__name__}. "
            f"Build one with si.data.schema."
        )

    missing = [c for c in columns if c not in row]
    extra = [c for c in row if c not in columns]
    if missing or extra:
        parts = []
        if missing:
            parts.append(f"missing {missing}")
        if extra:
            parts.append(f"unexpected {extra}")
        raise ValueError(
            f"{kind} row does not match the schema: {'; '.join(parts)}. "
            f"The schema is si.data.schema -- every study writes the same columns, which is "
            f"what lets the six sets pool into one dataset."
        )
    return {c: row[c] for c in columns}


class CollectionStore:
    """Append-only JSONL store for one member's set, with resume.

    Typical use in a notebook:

        store = CollectionStore.open(partition.label)
        for task_id in store.remaining(partition.tasks):
            rows, outcome = run_one_task(task_id)
            store.append_trace(rows)
            store.finish_task(outcome)

    Re-running that loop after an interruption picks up where it stopped: `remaining` skips
    every task that already has an outcome row.
    """

    def __init__(self, directory: Path):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.trace_path = self.dir / TRACE_FILE
        self.outcome_path = self.dir / OUTCOME_FILE

    @classmethod
    def open(cls, label: str, root: Path | None = None) -> CollectionStore:
        """Open (or create) a scratch store for a set label such as `study-a-set-2`.

        Writes under `outputs/`, which is gitignored. Use `for_member` for real collection.
        """
        return cls(collection_dir(label, root=root))

    @classmethod
    def for_member(cls, study: str, set_index: int, root: Path | None = None) -> CollectionStore:
        """Open the store a member collects into: `results/<study>/set-<n>/`.

        This is the one members call. The directory is **tracked by git**, so the rows travel
        with the pull request and merging to `main` builds up the dataset. Collection is still
        resumable: re-opening the same store skips every task that already has an outcome row.

        Args:
            study: `"study-a"` or `"study-b"`.
            set_index: which set, 1-based.
            root: repo root. Defaults to the project root.

        Examples:
            >>> CollectionStore.for_member("study-a", 2).dir.name
            'set-2'
        """
        return cls(results_dir(study, set_index, root=root))

    # --- resume ---------------------------------------------------------------------------

    def completed_tasks(self) -> set[str]:
        """Task ids that already have an outcome row, so they do not need running again.

        A malformed line is skipped rather than raised on: a half-written final line from a
        killed process should not make the whole set unresumable.
        """
        done: set[str] = set()
        if not self.outcome_path.exists():
            return done
        with self.outcome_path.open() as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                task_id = row.get("task_id")
                if task_id:
                    done.add(str(task_id))
        return done

    def remaining(self, tasks: Sequence[str]) -> list[str]:
        """The tasks in `tasks` that have not been completed yet, in order.

        Args:
            tasks: this member's full set, from `Partition.tasks`.

        Returns:
            Task ids still to run. Empty when the set is finished.
        """
        done = self.completed_tasks()
        return [t for t in tasks if t not in done]

    # --- writing --------------------------------------------------------------------------

    def append_trace(self, rows: Iterable[Any]) -> int:
        """Append trace rows (one per agent step). Returns how many were written."""
        return self._append(self.trace_path, rows, TRACE_COLUMNS, "trace")

    def append_outcomes(self, rows: Iterable[Any]) -> int:
        """Append outcome rows. Prefer `finish_task` for the one-task-at-a-time loop."""
        return self._append(self.outcome_path, rows, OUTCOME_COLUMNS, "outcome")

    def finish_task(self, outcome: Any) -> None:
        """Mark one task done by writing its outcome row.

        Call this LAST for a task, after its trace rows. Resume keys off this file, so writing
        it first would mark a task complete whose trace never landed.
        """
        self.append_outcomes([outcome])

    def _append(self, path: Path, rows: Iterable[Any], columns: Sequence[str], kind: str) -> int:
        payload = [_as_row(r, columns, kind) for r in rows]
        if not payload:
            return 0
        with path.open("a") as fh:
            for row in payload:
                fh.write(json.dumps(row, default=str) + "\n")
            fh.flush()  # an unflushed buffer is what a dead kernel loses
        return len(payload)

    # --- reading back ---------------------------------------------------------------------

    def counts(self) -> dict[str, int]:
        """Row counts on disk, for a progress line in a notebook."""
        return {
            "trace_rows": _count_lines(self.trace_path),
            "outcomes": _count_lines(self.outcome_path),
            "tasks_done": len(self.completed_tasks()),
        }

    def progress(self, tasks: Sequence[str]) -> str:
        """A one-line progress summary a member can print at any time."""
        done = len(self.completed_tasks() & set(tasks))
        total = len(tasks)
        pct = (100.0 * done / total) if total else 0.0
        left = total - done
        tail = "set complete" if left == 0 else f"{left} to go"
        return f"{self.dir.name}: {done}/{total} tasks ({pct:.0f}%) -- {tail}"


def _count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open() as fh:
        return sum(1 for line in fh if line.strip())
