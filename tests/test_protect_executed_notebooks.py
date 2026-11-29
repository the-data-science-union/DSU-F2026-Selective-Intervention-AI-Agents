"""The notebook guard must protect member work without freezing generated code.

`make notebooks` rewrites all six collection notebooks. For a notebook a member has already
run, that destroys their executed outputs and their filled-in functions, with no error --
it silently reverted a merged set three times.

`scripts/protect_executed_notebooks.py` restores such a notebook from git. The hard part is
that it must do so *without* also reverting a legitimate source fix: the per-task-seed fix was
patched into a merged notebook, regeneration stripped the outputs, and an early version of the
guard quietly reverted the fix along with them -- leaving the one notebook on main still
carrying the bug.

The opposite failure is worse. A version that carried source for every `def ` cell would have
replaced a member's working `choose_branch_points` with the blank `...` scaffold. So only the
collection loop -- pure generated boilerplate that no member edits -- is carried over.
"""

from __future__ import annotations

import importlib.util
import pathlib

import pytest

# A missing dependency must not take the whole suite down with it. Imported at module scope,
# an absent `nbformat` is a collection ERROR -- pytest never runs any test in the file, and CI
# reports a failure that looks nothing like "an extra is not installed". That is exactly what
# happened: `nbformat` arrives implicitly via `jupyter` in the `dev` extra, so this file passed
# locally and broke CI, which installs a hand-listed set. It is declared in the `notebooks`
# extra now; this skip keeps the failure legible if that ever regresses.
nbformat = pytest.importorskip("nbformat", reason="needs the `notebooks` extra (nbformat)")

REPO = pathlib.Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "protect_executed_notebooks.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("protect_nb", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mod = _load_module()


def _code(source: str, *, outputs: bool = False):
    cell = nbformat.v4.new_code_cell(source)
    if outputs:
        cell.outputs = [nbformat.v4.new_output("stream", name="stdout", text="ran\n")]
        cell.execution_count = 1
    return cell


MEMBER_IMPL = """def my_choose_branch_points(run_length, n_points, rng):
    eligible_steps = list(range(1, run_length - 1))
    return sorted(rng.sample(eligible_steps, min(n_points, len(eligible_steps))))
"""

SCAFFOLD_IMPL = """def my_choose_branch_points(run_length, n_points, rng):
    # TODO: implement this.
    ...
"""

LOOP_OLD = """import time

for i, task_id in enumerate(remaining, start=1):
    rows, outcomes = run_one_task(task_id)
"""

LOOP_NEW = """import time
import zlib

for i, task_id in enumerate(remaining, start=1):
    task_seed = zlib.crc32(task_id.encode()) % (2**31)
    rows, outcomes = run_one_task(task_id, seed=task_seed)
"""


def test_the_collection_loop_fix_is_carried_over():
    """The whole point: a generated-loop fix must survive restoring a member's outputs."""
    committed = nbformat.v4.new_notebook(cells=[_code(LOOP_OLD, outputs=True)])
    current = nbformat.v4.new_notebook(cells=[_code(LOOP_NEW)])

    carried = mod._carry_source_fixes(committed, current)

    assert carried == 1
    assert "seed=task_seed" in committed.cells[0].source
    assert "run_one_task(task_id)\n" not in committed.cells[0].source
    assert committed.cells[0].outputs, "the member's outputs must survive"


def test_a_members_own_implementation_is_never_replaced():
    """The regression that matters most: do not overwrite member code with the scaffold.

    An anchor on `def ` lines would match here and blank out a working function.
    """
    committed = nbformat.v4.new_notebook(cells=[_code(MEMBER_IMPL, outputs=True)])
    current = nbformat.v4.new_notebook(cells=[_code(SCAFFOLD_IMPL)])

    carried = mod._carry_source_fixes(committed, current)

    assert carried == 0, "a member's function must not be touched"
    assert "eligible_steps" in committed.cells[0].source
    assert "TODO" not in committed.cells[0].source


def test_cells_are_matched_by_content_not_position():
    """A member notebook has a different cell count; positional matching would miss the loop."""
    committed = nbformat.v4.new_notebook(
        cells=[
            _code("# a scratch cell the member added\nprint('hello')", outputs=True),
            _code(MEMBER_IMPL, outputs=True),
            _code(LOOP_OLD, outputs=True),
        ]
    )
    current = nbformat.v4.new_notebook(cells=[_code(SCAFFOLD_IMPL), _code(LOOP_NEW)])

    carried = mod._carry_source_fixes(committed, current)

    assert carried == 1
    assert "seed=task_seed" in committed.cells[2].source
    assert "eligible_steps" in committed.cells[1].source, "member code still intact"
    assert "hello" in committed.cells[0].source, "scratch cell untouched"


def test_an_unchanged_loop_carries_nothing():
    committed = nbformat.v4.new_notebook(cells=[_code(LOOP_NEW, outputs=True)])
    current = nbformat.v4.new_notebook(cells=[_code(LOOP_NEW)])
    assert mod._carry_source_fixes(committed, current) == 0


def test_executed_cells_counts_only_cells_with_output():
    nb = nbformat.v4.new_notebook(
        cells=[
            _code("print(1)", outputs=True),
            _code("print(2)"),
            nbformat.v4.new_markdown_cell("x"),
        ]
    )
    assert mod._executed_cells(nb) == 1


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (LOOP_OLD, "collection-loop"),
        (LOOP_NEW, "collection-loop"),
        (MEMBER_IMPL, None),
        ("print('nothing to anchor')", None),
    ],
)
def test_only_the_collection_loop_is_anchored(source, expected):
    assert mod._anchor(source) == expected
