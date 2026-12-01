"""Stop a notebook TODO cell before it runs if it still contains `...` placeholders.

Every exercise cell in the training notebooks starts with::

    from si.todo import require_filled; require_filled()

which reads the cell's own source, finds any placeholder left in it, and raises one readable
error naming the lines -- before a single line of the member's code executes.

Why the source and not the variables: the previous guard ran AFTER the member's code and
scanned globals for `Ellipsis`. That can never catch a placeholder that raises first, and the
common scaffold shapes all do -- `oof_risk[te_idx] = ...` inside a fold loop (TypeError:
float() argument ... 'ellipsis'), `for epoch in range(...)`, or a `return ...` inside a
function whose result is formatted later (TypeError: unsupported format string passed to
ellipsis.__format__). Members hit exactly those raw errors, which name neither the variable
nor what to do. Parsing the source finds a placeholder wherever it sits.
"""

from __future__ import annotations

import ast

# A string placeholder like `verdict = "..."` is a TODO too, but only as the WHOLE value of an
# assignment -- `print("...")` or an f-string containing "..." is ordinary code.
_STRING_PLACEHOLDER = "..."


def placeholders(source: str) -> list[tuple[int, str]]:
    """`(line number, line text)` for every unfilled placeholder in `source`.

    A placeholder is an `Ellipsis` literal anywhere in the code (`x = ...`, `range(...)`, a bare
    `...` statement, `return ...`), or a string assignment whose value is exactly "...".
    Comments are ignored because the parser discards them. Source that does not parse is
    reported as no placeholders: the kernel will raise its own SyntaxError, which is the more
    useful message in that case.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    lines = source.splitlines()
    hits: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and node.value is Ellipsis:
            hits.add(node.lineno)
        elif (
            isinstance(node, (ast.Assign, ast.AnnAssign))
            and isinstance(node.value, ast.Constant)
            and node.value.value == _STRING_PLACEHOLDER
        ):
            hits.add(node.lineno)
    return [(n, lines[n - 1].strip()) for n in sorted(hits)]


def _current_cell_source() -> str | None:
    """The source of the cell being executed, or None outside an IPython kernel."""
    try:
        from IPython import get_ipython
    except ImportError:
        return None
    ip = get_ipython()
    if ip is None:
        return None
    hist = ip.user_ns.get("_ih") or []
    return hist[-1] if hist else None


def require_filled(source: str | None = None) -> None:
    """Raise a readable error if the running cell still has placeholders. No-op otherwise.

    `source` is for tests; in a notebook it is read from the kernel. Outside a kernel (a plain
    script, an import) there is no cell to check and this does nothing.
    """
    src = _current_cell_source() if source is None else source
    if not src:
        return
    left = placeholders(src)
    if not left:
        return
    shown = "\n".join(f"  line {n}: {text}" for n, text in left[:8])
    more = f"\n  ... and {len(left) - 8} more" if len(left) > 8 else ""
    raise NotImplementedError(
        f"This cell still has {len(left)} placeholder(s) to fill in:\n{shown}{more}\n"
        "Replace each `...` with your answer, then run the cell again. Nothing in this cell "
        "has run yet, so there is nothing to undo."
    )
