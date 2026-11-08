"""Read run folders into DataFrames.

Every study writes its rows into a run folder under `outputs/<date>/<time>-<team>-<person>-<name>/`.
This module is the single way anything reads them back, so that Study A's rows and Study B's
rows arrive in the same shape and can be concatenated without anyone reconciling columns by
hand.

That last point is the whole reason this file exists rather than each pod calling
`pd.read_json` its own way. See `tests/test_schema_compat.py` (task S3).

Owner: the schema owner — one named member of Pod A, as a second hat (task S2).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - import-time only, keeps pandas optional here
    import pandas as pd


def load_trace(run_dir: Path | str) -> pd.DataFrame:
    """Read one run folder's trace rows.

    Columns come from `schema.TRACE_COLUMNS`, in that order, with the schema's types. A column
    the run did not write is present and null rather than missing, so two runs always
    concatenate.

    Args:
        run_dir: a run folder, or any folder containing trace files.

    Returns:
        One row per agent step.

    Raises:
        FileNotFoundError: if `run_dir` does not exist, or holds no trace file. The message
            should name the folder and say what it looked for.

    Owner: task S2.
    """
    raise NotImplementedError("S2: owned by the schema owner. See guide/studies/schema-notes.md.")


def load_outcomes(run_dir: Path | str) -> pd.DataFrame:
    """Read one run folder's outcome rows.

    Columns come from `schema.OUTCOME_COLUMNS`, same contract as `load_trace`.

    Args:
        run_dir: a run folder.

    Returns:
        One row per continuation (Study A) or full run (Study B).

    Raises:
        FileNotFoundError: if there is no outcome file, naming the folder.

    Owner: task S2.
    """
    raise NotImplementedError("S2: owned by the schema owner. See guide/studies/schema-notes.md.")


def load_many(run_dirs: list[Path | str], kind: str = "trace") -> pd.DataFrame:
    """Read several run folders into one table.

    This is how a week's collection gets assembled, and how Study A's and Study B's data end up
    in a single frame. Because every folder is read through `load_trace`/`load_outcomes`, the
    concatenation needs no per-study special cases — if it ever does, the schema has drifted and
    that is a bug to fix here, not to work around downstream.

    Args:
        run_dirs: the folders to read.
        kind: `"trace"` or `"outcomes"`.

    Returns:
        The concatenated rows, with the index reset.

    Raises:
        ValueError: if `kind` is neither `"trace"` nor `"outcomes"`, or if `run_dirs` is empty.

    Owner: task S2.
    """
    raise NotImplementedError("S2: owned by the schema owner. See guide/studies/schema-notes.md.")
