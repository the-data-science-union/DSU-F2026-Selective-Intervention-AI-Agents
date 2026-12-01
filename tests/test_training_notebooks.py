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
    """Does this cell contain member-facing placeholders?

    Used to decide which cells are *exercises*, NOT which cells are allowed to be broken.
    A TODO cell parses perfectly well as shipped: `x = ...` is valid Python binding
    `Ellipsis`, which is exactly why the TODO guard can detect it at runtime. An earlier
    version of this module claimed such a cell "cannot parse as shipped" and skipped it in
    the parse test -- so the only cells the guard injector rewrites were the only cells never
    syntax-checked, and six notebooks shipped with an unparseable leaderboard cell.
    """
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

    EVERY code cell is checked, including TODO cells. A TODO cell parses as shipped -- `...`
    is `Ellipsis` -- so exempting it buys nothing and hides the guard-injection bugs, which
    can only ever appear in exactly those cells.
    """
    failures: list[str] = []
    for path, nb in notebooks:
        for i, cell in enumerate(nb.cells):
            if cell.cell_type != "code":
                continue
            try:
                ast.parse(cell.source)
            except SyntaxError as exc:
                first = cell.source.split("\n")[0][:70]
                failures.append(f"{path.name} cell {i}: {exc.msg} -- starts {first!r}")
    assert not failures, "code cells do not parse:\n  " + "\n  ".join(failures)


def test_todo_guard_is_at_module_level_and_after_the_placeholders(notebooks):
    """The guard must be a top-level statement, placed after every `...` it checks.

    Two ways this has been wrong, both of which produce a notebook a member cannot run:
    placed before the computation it guards (so `roc_auc_score(...)` ran on `Ellipsis` and
    raised a cryptic TypeError), and placed inside an open call (`notes=...,` followed by the
    closing paren at column 0), which is a SyntaxError for the whole cell.
    """
    failures: list[str] = []
    for path, nb in notebooks:
        for i, cell in enumerate(nb.cells):
            if cell.cell_type != "code" or "_unfilled" not in cell.source:
                continue
            lines = cell.source.split("\n")
            guard_at = next(
                (j for j, ln in enumerate(lines) if ln.startswith("def _has_ellipsis")), None
            )
            if guard_at is None:
                failures.append(f"{path.name} cell {i}: `_unfilled` without the guard helper")
                continue
            # module level: the guard's own lines must start at column 0
            if lines[guard_at] != "def _has_ellipsis(v, _d=0):":
                failures.append(f"{path.name} cell {i}: guard is indented, so it may not run")
            # every placeholder must sit ABOVE the guard, or it is unguarded
            below = [
                j
                for j, ln in enumerate(lines[guard_at:], start=guard_at)
                if ln.strip().endswith("= ...") or ln.strip() == "..."
            ]
            if below:
                failures.append(
                    f"{path.name} cell {i}: placeholder on line {below[0]} is BELOW the "
                    "guard, so it executes unchecked"
                )
            # and the guard must actually raise before the cell's own output
            raise_at = next((j for j, ln in enumerate(lines) if "NotImplementedError" in ln), None)
            print_at = next((j for j, ln in enumerate(lines) if ln.startswith("print(")), None)
            if raise_at is not None and print_at is not None and print_at < raise_at:
                failures.append(
                    f"{path.name} cell {i}: a top-level print() precedes the guard's raise"
                )
    assert failures == [], "TODO guard placement is wrong:\n  " + "\n  ".join(failures)


def test_a_filled_in_todo_cell_still_parses(notebooks):
    """Substituting real values for `...` must leave a parseable cell.

    This is the member's actual experience: they replace each `...` and run. If the guard was
    spliced into the middle of a statement the cell is broken no matter what they type, and a
    test that only parses the shipped scaffold cannot tell the difference -- `x = ...` and
    `x = 0.5` are equally valid Python.
    """
    failures: list[str] = []
    for path, nb in notebooks:
        for i, cell in enumerate(nb.cells):
            if cell.cell_type != "code" or not _is_placeholder(cell.source):
                continue
            filled = "\n".join(
                (
                    line.replace('"..."', '"a real sentence of at least thirty chars"').replace(
                        "...", "0.5"
                    )
                    if (line.strip().endswith("= ...") or line.strip().endswith('= "..."'))
                    else line
                )
                for line in cell.source.split("\n")
            )
            try:
                ast.parse(filled)
            except SyntaxError as exc:
                failures.append(f"{path.name} cell {i}: {exc.msg} (line {exc.lineno})")
    assert not failures, (
        "a TODO cell does not parse once its placeholders are filled in:\n  "
        + "\n  ".join(failures)
    )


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


def _is_executed(nb) -> bool:
    """Has a member run this notebook? Output on a code cell is the signal."""
    return any(c.cell_type == "code" and c.get("outputs") for c in nb.cells)


def test_every_notebook_has_todo_cells_and_matching_checks(notebooks):
    """A scaffold with no TODOs is not an exercise, and a TODO with no check is unguarded.

    Applies to SCAFFOLDS only. Once a member fills their notebook in and runs it, the
    placeholders are gone by design -- that is the notebook working, not a defect. An earlier
    version asserted this over every file and so failed as soon as anyone completed their
    assignment, which is the one outcome the whole phase is aiming at.
    """
    checked = 0
    for path, nb in notebooks:
        if _is_executed(nb):
            continue
        checked += 1
        todos = [c for c in nb.cells if c.cell_type == "code" and _is_placeholder(c.source)]
        checks = [
            c for c in nb.cells if c.cell_type == "code" and c.source.lstrip().startswith("# Check")
        ]
        assert todos, f"{path.name} has no TODO cells -- members have nothing to do"
        assert len(checks) >= len(todos) - 1, (
            f"{path.name} has {len(todos)} TODO cells but only {len(checks)} check cells. "
            "Every TODO should be followed by a cell that validates the answer."
        )
    # If every notebook is executed the assertion above is vacuous; say so rather than
    # reporting a silent pass that checked nothing.
    if checked == 0:
        pytest.skip("every training notebook has been executed; no scaffold left to check")


def test_an_executed_notebook_kept_its_check_cells(notebooks):
    """A completed notebook must still contain the checks that validated its answers.

    Deleting a failing check cell is the easy way to make a notebook "pass", and it would
    leave a leaderboard row with nothing standing behind it. The checks are the evidence.
    """
    for path, nb in notebooks:
        if not _is_executed(nb):
            continue
        checks = [
            c for c in nb.cells if c.cell_type == "code" and c.source.lstrip().startswith("# Check")
        ]
        assert len(checks) >= 3, (
            f"{path.name} is executed but has only {len(checks)} check cells. The checks are "
            "what make a submitted row trustworthy -- do not delete one to get a clean run."
        )
        failed = [
            i
            for i, c in enumerate(nb.cells)
            if c.cell_type == "code"
            and any(o.get("output_type") == "error" for o in c.get("outputs", []))
        ]
        assert not failed, (
            f"{path.name} was submitted with errors still in cells {failed}. Re-run it to a "
            "clean state before opening a pull request."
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


def test_generator_refuses_to_overwrite_an_executed_notebook(tmp_path, monkeypatch):
    """Regeneration must not silently wipe a member's executed notebook.

    This is not hypothetical. During the training phase a `make notebooks-training` run,
    issued to pick up an unrelated one-line fix, replaced a merged member notebook (24 cells
    carrying 14 outputs) with a blank 13-cell scaffold. The dirty-tree check that guards the
    collection notebooks cannot catch it, because a notebook that arrived by merge is
    committed and the tree is therefore clean.
    """
    import importlib.util
    import json as _json

    root = _repo_root()
    spec = importlib.util.spec_from_file_location(
        "_mtn", root / "scripts" / "make_training_notebooks.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    monkeypatch.chdir(tmp_path)
    target = tmp_path / "pods" / "study-b" / "training" / "train_excursion_mili.ipynb"
    target.parent.mkdir(parents=True)
    executed = {
        "cells": [
            {"cell_type": "code", "source": ["answer = 42\n"], "outputs": [{"text": "42"}]},
        ],
        "metadata": {},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    target.write_text(_json.dumps(executed), encoding="utf-8")

    monkeypatch.setattr(mod.sys, "argv", ["make_training_notebooks.py"])
    mod.main()

    after = _json.loads(target.read_text(encoding="utf-8"))
    assert after == executed, (
        "the generator overwrote a notebook that had executed outputs -- that is a member's "
        "work destroyed, and it has happened before"
    )

    # --force is the documented escape hatch and must still work.
    monkeypatch.setattr(mod.sys, "argv", ["make_training_notebooks.py", "--force"])
    mod.main()
    forced = _json.loads(target.read_text(encoding="utf-8"))
    assert forced != executed, "--force should regenerate the scaffold"
