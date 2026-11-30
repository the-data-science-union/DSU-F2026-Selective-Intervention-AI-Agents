"""The six training notebooks must be runnable by a member, not merely well-formed.

These tests exist because a shipped notebook failed on its first code cell. The generator
built `source` with `text.split("\\n")`, which drops the trailing newline each line needs.
`nbformat.validate` passed (a list of strings is a valid `source`), and the checker that was
supposed to catch it joined the lines with "\\n" itself -- so it tested its own assumption
rather than what Jupyter does. A member opened the notebook and got:

    from si.models.features import (    load_study_a, build_features, ...
    SyntaxError: invalid syntax

Every test here reads the file back through `nbformat` and works on the RECONSTRUCTED source
string, which is what a kernel actually executes. That is the only way this class of bug
shows up.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import nbformat
import pytest

NOTEBOOK_DIRS = ("pods/study-a/training", "pods/study-b/training")
EXPECTED = 6


def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise RuntimeError("repo root not found")


def _notebooks() -> list[Path]:
    root = _repo_root()
    found: list[Path] = []
    for d in NOTEBOOK_DIRS:
        found.extend(sorted((root / d).glob("*.ipynb")))
    return found


def _is_placeholder(src: str) -> bool:
    """A TODO cell is intentionally incomplete and cannot parse as shipped."""
    return "TODO" in src or "= ..." in src or src.strip().endswith("...")


@pytest.fixture(scope="module")
def notebooks() -> list[tuple[Path, nbformat.NotebookNode]]:
    paths = _notebooks()
    assert len(paths) == EXPECTED, (
        f"expected {EXPECTED} training notebooks, found {len(paths)}: "
        f"{[p.name for p in paths]}. Run `make notebooks-training`."
    )
    return [(p, nbformat.read(p, as_version=4)) for p in paths]


def test_every_code_cell_parses_as_python(notebooks):
    """The reconstructed source must be valid Python -- the bug that shipped.

    Reads through nbformat so the cell text is assembled exactly as a kernel assembles it.
    Joining the raw `source` list with "\\n" would hide a missing-newline bug completely.
    """
    failures: list[str] = []
    for path, nb in notebooks:
        for i, cell in enumerate(nb.cells):
            if cell.cell_type != "code" or _is_placeholder(cell.source):
                continue
            try:
                ast.parse(cell.source)
            except SyntaxError as exc:
                first = cell.source.split("\n")[0][:70]
                failures.append(f"{path.name} cell {i}: {exc.msg} -- starts {first!r}")
    assert not failures, "code cells do not parse:\n  " + "\n  ".join(failures)


def test_source_lines_keep_their_trailing_newlines(notebooks):
    """`source` is concatenated, not joined, so every line but the last needs its own "\\n".

    Checked directly on the raw JSON rather than through nbformat, because this is a property
    of the file on disk. A cell whose lines lack newlines still validates and still round-trips
    through json -- it just runs as one line.
    """
    failures: list[str] = []
    for path, _ in notebooks:
        raw = json.loads(path.read_text(encoding="utf-8"))
        for i, cell in enumerate(raw["cells"]):
            src = cell["source"]
            if not isinstance(src, list) or len(src) < 2:
                continue
            missing = [j for j, line in enumerate(src[:-1]) if not line.endswith("\n")]
            if missing:
                failures.append(
                    f"{path.name} cell {i}: {len(missing)} of {len(src) - 1} lines have no "
                    f"trailing newline (first at line {missing[0]})"
                )
    assert not failures, (
        "cell source lines are missing trailing newlines, so Jupyter will run each cell as a "
        "single line:\n  " + "\n  ".join(failures)
    )


def test_notebooks_are_valid_nbformat(notebooks):
    for path, nb in notebooks:
        try:
            nbformat.validate(nb)
        except nbformat.ValidationError as exc:  # pragma: no cover - only on a broken file
            pytest.fail(f"{path.name} fails nbformat.validate: {exc}")


def test_cell_ids_are_unique_within_a_notebook(notebooks):
    """Duplicate ids make Jupyter renumber cells on open, which shows up as a spurious diff."""
    for path, nb in notebooks:
        ids = [c.get("id") for c in nb.cells if c.get("id")]
        assert len(ids) == len(set(ids)), f"{path.name} has duplicate cell ids"


def test_every_notebook_has_todo_cells_and_matching_checks(notebooks):
    """A notebook with no TODOs is not an exercise, and a TODO with no check is unguarded."""
    for path, nb in notebooks:
        todos = [c for c in nb.cells if c.cell_type == "code" and _is_placeholder(c.source)]
        checks = [
            c for c in nb.cells if c.cell_type == "code" and c.source.lstrip().startswith("# Check")
        ]
        assert todos, f"{path.name} has no TODO cells -- members have nothing to do"
        assert len(checks) >= len(todos) - 1, (
            f"{path.name} has {len(todos)} TODO cells but only {len(checks)} check cells. "
            "Every TODO should be followed by a cell that validates the answer."
        )


def test_no_placeholder_leaks_into_a_non_todo_cell(notebooks):
    """`...` outside a TODO cell means the generator emitted an unfinished scaffold."""
    failures: list[str] = []
    for path, nb in notebooks:
        for i, cell in enumerate(nb.cells):
            if cell.cell_type != "code" or _is_placeholder(cell.source):
                continue
            for line in cell.source.split("\n"):
                stripped = line.strip()
                if stripped == "..." or stripped.endswith("= ..."):
                    failures.append(f"{path.name} cell {i}: {stripped!r}")
    assert not failures, "unfinished scaffold outside a TODO cell:\n  " + "\n  ".join(failures)


def test_notebooks_import_only_what_the_member_needs(notebooks):
    """Each notebook should import its own model library, not every pod's.

    A member running the LightGBM notebook should not need torch installed. Catching this
    here is cheaper than a member hitting ImportError on a library their assignment never
    uses.
    """
    heavy = {"torch": "neural", "econml": "meta_learners", "lightgbm": "risk_baseline"}
    for path, nb in notebooks:
        src = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
        for lib, owner in heavy.items():
            if f"import {lib}" in src:
                assert owner in path.name, (
                    f"{path.name} imports {lib}, which belongs to the {owner} notebook. "
                    "A member should not need another pod's dependencies."
                )
