#!/usr/bin/env python3
"""Make `import si` work from any directory, even when the editable install is sabotaged.

    python scripts/install_sitecustomize.py     (run for you by `make install`)

Why this exists: an editable install works by dropping a `.pth` file into site-packages. On
macOS, iCloud Drive (and some other sync clients) set the `hidden` file flag on files it
manages, and Python's `site` module skips hidden `.pth` files *silently*. The result is
`ModuleNotFoundError: No module named 'si'` from a venv where `uv pip install -e .` clearly
succeeded, and clearing the flag doesn't stick because the sync daemon re-applies it.

`sitecustomize.py` is imported by Python at startup through a different mechanism that the flag
doesn't affect, so adding `src/` there fixes bare `python ...` commands for good.

Safe to re-run. It only writes the file when the contents would change.

Owner: the lead. Due: Week 2.
"""

import site
import sys
from pathlib import Path

MARKER = "# managed by scripts/install_sitecustomize.py"

TEMPLATE = """{marker}
# Adds this repo's src/ to sys.path so `import si` works from any directory.
# See scripts/install_sitecustomize.py for why this is needed (hidden .pth files on macOS).
import sys

_SRC = r"{src}"
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
"""


def target_dir() -> Path | None:
    """The site-packages directory of the active environment."""
    for candidate in site.getsitepackages():
        path = Path(candidate)
        if path.is_dir() and path.name == "site-packages":
            return path
    return None


def main() -> int:
    if sys.prefix == sys.base_prefix:
        print(
            "Not running inside a virtual environment, so nothing was changed.\n"
            "Activate it first:  source .venv/bin/activate"
        )
        return 1

    src = (Path(__file__).resolve().parents[1] / "src").resolve()
    if not src.is_dir():
        print(f"No src/ directory at {src}; nothing to do.")
        return 1

    directory = target_dir()
    if directory is None:
        print("Could not find site-packages for this environment; nothing was changed.")
        return 1

    path = directory / "sitecustomize.py"
    wanted = TEMPLATE.format(marker=MARKER, src=str(src))

    if path.exists():
        existing = path.read_text()
        if existing == wanted:
            print(f"already set up: {path}")
            return 0
        if MARKER not in existing:
            # Someone else's sitecustomize: don't clobber it.
            print(
                f"{path} exists and was not written by us, so it was left alone.\n"
                f"Add this line to it by hand if `import si` fails:\n"
                f'    import sys; sys.path.insert(0, r"{src}")'
            )
            return 1

    path.write_text(wanted)
    print(f"wrote {path}\n  -> `import si` now works from any directory")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
