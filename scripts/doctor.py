#!/usr/bin/env python3
"""Check that this environment can import `si`, and fix the usual cause if not.

    make doctor

Why this exists: on macOS, iCloud Drive (and some other sync clients) set the `hidden` file
flag on files they manage. Python's `site` module silently skips hidden `.pth` files, so an
editable install stops working and `import si` fails with "No module named 'si'" even though
`uv pip install -e .` succeeded.

Clearing the flag does not stick: the sync daemon re-applies it within seconds. The durable fix
is a `sitecustomize.py` in the environment, which Python loads through a different mechanism
that the flag does not affect. This script reports the situation and installs that.

Owner: the lead. Due: Week 2.
"""

import site
import stat
import subprocess
import sys
from pathlib import Path


def site_packages() -> list[Path]:
    """Every site-packages directory on this interpreter."""
    dirs = [Path(p) for p in site.getsitepackages()]
    return [d for d in dirs if d.is_dir()]


def hidden_pth_files() -> list[Path]:
    """`.pth` files carrying the macOS hidden flag, which Python ignores."""
    hidden = []
    for directory in site_packages():
        for path in directory.glob("*.pth"):
            flags = getattr(path.lstat(), "st_flags", 0)
            if flags & stat.UF_HIDDEN:
                hidden.append(path)
    return hidden


def main() -> int:
    print(f"python      : {sys.version.split()[0]}")
    print(f"executable  : {sys.executable}")
    print(f"in a venv   : {sys.prefix != sys.base_prefix}")

    hidden = hidden_pth_files()
    if hidden:
        print(f"\nFound {len(hidden)} hidden .pth file(s), which Python skips silently:")
        for path in hidden:
            print(f"  {path}")
        print(
            "This is usually iCloud Drive or another sync client. Clearing the flag does not\n"
            "stick, so the durable fix is a sitecustomize.py in this environment."
        )
        subprocess.run(
            [sys.executable, str(Path(__file__).with_name("install_sitecustomize.py"))],
            check=False,
        )

    try:
        result = subprocess.run(
            [sys.executable, "-c", "import si; print(si.__file__)"],
            capture_output=True,
            text=True,
        )
    except OSError as exc:
        print(f"\ncould not run a subprocess: {exc}")
        return 1

    if result.returncode == 0:
        print(f"\nimport si   : OK ({result.stdout.strip()})")
        print("\nEnvironment looks good.")
        return 0

    print("\nimport si   : FAILED")
    print(result.stderr.strip()[-400:])
    print(
        "\nTry, in order:\n"
        "  1. source .venv/bin/activate\n"
        "  2. make install\n"
        "  3. rm -rf .venv && uv venv --python 3.11 && source .venv/bin/activate && make install\n"
        "Note: `make test`, `make run` and the other make targets work regardless, because the\n"
        "Makefile sets PYTHONPATH=src. If it still fails, post the output above in #help."
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
