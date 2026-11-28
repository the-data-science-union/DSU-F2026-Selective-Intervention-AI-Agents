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
            subprocess.run(["git", "checkout", "HEAD", "--", rel.as_posix()], cwd=repo, check=True)
            restored.append(f"{rel} ({had} executed cells preserved)")

    if restored:
        print("protected executed notebooks -- reverted to the committed version:")
        for r in restored:
            print(f"    {r}")
        print("  (regeneration would have replaced a member's run with a blank scaffold)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
