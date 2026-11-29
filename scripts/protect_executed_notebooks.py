"""Restore any collection notebook that regeneration stripped of a member's outputs.

`make notebooks` rewrites all six collection notebooks from
`scripts/make_collection_notebooks.py`. That is correct for a notebook still in its scaffold
state, and destructive for one a member has already run: their executed outputs, their
answers and the stall run they found are replaced by a blank scaffold.

The `make notebooks` dirty check does not catch this. It refuses when a notebook has
*uncommitted* changes, but a merged member notebook is *committed* -- so the tree is clean,
regeneration proceeds, and `git status` afterwards shows what looks like an ordinary
modification. A merged set was silently reverted twice this way before this script existed.

So after generating, compare each notebook against its committed version: if the committed
one had executed outputs and the freshly generated one does not, the generated file is a
regression and gets reverted. A notebook that never had outputs regenerates normally.

Exit code is always 0 -- restoring is the expected outcome once members start working, not
an error.
"""

from __future__ import annotations

import pathlib
import subprocess
import sys

import nbformat

PATTERN = "pods/*/collection/collect_set_*.ipynb"


def _executed_cells(nb) -> int:
    """How many code cells carry output. The signal that a human ran this notebook."""
    return sum(1 for c in nb.cells if c.cell_type == "code" and c.get("outputs"))


def _anchor(src: str) -> str | None:
    """A stable identifier for a code cell, independent of its position.

    Positional matching does not work here: a member's notebook legitimately has a different
    cell count from the freshly generated one, and the cell needing a fix is rarely at the
    same index in both. So match on a line of the cell's own code that regeneration keeps.

    Only the **collection loop** is anchored, deliberately. An earlier version also anchored
    on `def ` lines, which would have replaced a member's filled-in `choose_branch_points`
    and `assign_arms` with the blank `...` scaffold -- destroying exactly the work this
    script exists to protect. The loop is the one cell that is pure generated boilerplate: no
    member edits it, so taking the fresh version is always safe. Anything a member authors is
    left alone, and a fix that needs to reach their code goes through them.
    """
    for line in src.splitlines():
        if line.strip().startswith("for i, task_id in enumerate(remaining"):
            return "collection-loop"
    return None


def _carry_source_fixes(committed, current) -> int:
    """Copy source text from `current` onto `committed`, in place, where it differs.

    Cells are matched by a content anchor rather than by index, so this works even when the
    two notebooks have different cell counts.

    A cell whose source changes keeps the committed outputs, which are then stale for that one
    cell. That is the right trade: the outputs are evidence of a real run, and the source fix
    is what keeps the next run correct. Re-executing is the member's call, not this script's.
    """
    fresh: dict[str, str] = {}
    for cell in current.cells:
        if cell.cell_type != "code":
            continue
        key = _anchor(cell.source)
        if key is not None:
            fresh.setdefault(key, cell.source)

    carried = 0
    for cell in committed.cells:
        if cell.cell_type != "code":
            continue
        key = _anchor(cell.source)
        if key is None:
            continue
        new_source = fresh.get(key)
        if new_source is not None and new_source != cell.source:
            cell.source = new_source
            carried += 1
    return carried


def _committed_notebook(path: pathlib.Path):
    """The notebook as HEAD has it, or None when it is not tracked yet."""
    proc = subprocess.run(
        ["git", "show", f"HEAD:{path.as_posix()}"],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return None
    try:
        return nbformat.reads(proc.stdout, as_version=4)
    except Exception:
        return None


def main() -> int:
    repo = pathlib.Path(__file__).resolve().parent.parent
    restored: list[str] = []

    for path in sorted(repo.glob(PATTERN)):
        rel = path.relative_to(repo)
        committed = _committed_notebook(rel)
        if committed is None:
            continue  # new notebook, nothing to protect

        had = _executed_cells(committed)
        if had == 0:
            continue  # scaffold in git: regenerating it is the point

        try:
            now = _executed_cells(nbformat.read(path, as_version=4))
        except Exception:
            now = 0

        if now < had:
            # Restore the committed notebook, NOT by `git checkout` -- that would also throw
            # away any source fix applied since the last commit. A blanket revert cost a real
            # one: the per-task-seed fix was patched into a merged notebook, regeneration
            # stripped the outputs, and the guard then quietly reverted the fix along with
            # them. So keep the committed cells (outputs and all) and re-apply the source of
            # any cell whose text has legitimately changed.
            committed_nb = committed
            current = nbformat.read(path, as_version=4)
            carried = _carry_source_fixes(committed_nb, current)
            nbformat.write(committed_nb, path)
            note = f"{rel} ({had} executed cells preserved"
            note += f", {carried} source fix(es) carried over)" if carried else ")"
            restored.append(note)

    if restored:
        print("protected executed notebooks -- restored the committed outputs:")
        for r in restored:
            print(f"    {r}")
        print("  (regeneration would have replaced a member's run with a blank scaffold)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
