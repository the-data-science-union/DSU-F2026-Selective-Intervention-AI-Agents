"""`si.todo.require_filled` stops an unfilled TODO cell before any of it runs.

The guard it replaces ran AFTER the member's code and scanned globals for `Ellipsis`, so it could
never catch a placeholder that raises first. Measured on the unstarted scaffolds: 2 of 9 TODO
cells gave a raw TypeError instead of the guard's sentence. Each shape below is one that
defeated a runtime guard.
"""

from __future__ import annotations

import pytest

from si.todo import placeholders, require_filled


@pytest.mark.parametrize(
    "src, line",
    [
        ("t0_rate = ...", 1),
        # inside a fold loop: assigning Ellipsis into a float array raises before any guard
        ("import numpy as np\noof = np.zeros(3)\nfor i in range(3):\n    oof[i] = ...", 4),
        # an argument: range(Ellipsis) raises immediately
        ("for epoch in range(...):\n    pass", 1),
        # a bare statement in a loop body
        ("for i in range(3):\n    ...", 2),
        # inside a function body, invisible to any scan of globals
        ("def ipw(df):\n    w = ...\n    return w", 2),
        ("def ipw(df):\n    return ...", 2),
        # a keyword argument in a multi-line call -- the shape that broke placement once
        ("entry = dict(\n    model=...,\n    notes='x',\n)", 2),
        # the string placeholder used for one-sentence answers
        ('verdict = "..."', 1),
    ],
)
def test_finds_the_placeholder_wherever_it_sits(src, line):
    assert [n for n, _ in placeholders(src)] == [line]


@pytest.mark.parametrize(
    "src",
    [
        "x = 1",
        "# TODO: replace each ... with your answer\nx = 1",  # comments are not code
        'print("...")',  # a string that is not an assignment's whole value
        'label = f"{x}..."',
        'note = "loading..."',
    ],
)
def test_ignores_filled_code(src):
    assert placeholders(src) == []


def test_unparseable_source_is_left_to_the_kernel():
    """The kernel's own SyntaxError is the better message for a broken cell."""
    assert placeholders("x = (") == []


def test_require_filled_raises_naming_every_line():
    src = "from si.todo import require_filled\nrequire_filled()\na = ...\nb = 2\nc = ..."
    with pytest.raises(NotImplementedError) as exc:
        require_filled(src)
    msg = str(exc.value)
    assert "2 placeholder(s)" in msg
    assert "line 3: a = ..." in msg and "line 5: c = ..." in msg
    assert "Nothing in this cell has run yet" in msg


def test_require_filled_passes_a_finished_cell():
    require_filled("from si.todo import require_filled\nrequire_filled()\na = 1")


def test_outside_a_kernel_it_is_a_no_op():
    """Importing a module that calls it, or running under plain python, must not raise."""
    require_filled()  # pytest is not an IPython kernel: no cell source to read


def test_runs_before_the_cell_body_in_a_real_kernel(tmp_path):
    """End to end: the guard line must stop the cell BEFORE a line that would raise first."""
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    from jupyter_client.kernelspec import KernelSpecManager, NoSuchKernel

    try:
        KernelSpecManager().get_kernel_spec("python3")
    except NoSuchKernel:
        pytest.skip("no python3 Jupyter kernel; install the `notebooks` extra (ipykernel)")
    nb = nbformat.v4.new_notebook()
    nb.cells = [
        nbformat.v4.new_code_cell(
            "from si.todo import require_filled\n"
            "require_filled()\n"
            "import numpy as np\n"
            "oof = np.zeros(3)\n"
            "for i in range(3):\n"
            "    oof[i] = ...\n"
        )
    ]
    client = nbclient.NotebookClient(nb, timeout=120, kernel_name="python3", allow_errors=True)
    client.execute()
    errors = [o for o in nb.cells[0].outputs if o.get("output_type") == "error"]
    assert errors, "the unfilled cell should have stopped"
    assert errors[0]["ename"] == "NotImplementedError", (
        f"got {errors[0]['ename']}: {errors[0]['evalue']} -- the cell's own code ran before "
        "the guard, which is the failure this module exists to prevent"
    )
