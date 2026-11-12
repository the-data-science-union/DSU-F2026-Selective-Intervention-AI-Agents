#!/usr/bin/env bash
# Checks that your setup can run the intro-week notebooks. Run inside the activated
# virtual environment, from the repo root:  make smoke
set -u
fails=0

if ! command -v python >/dev/null 2>&1; then
    echo "No \`python\` on your PATH. Activate the virtual environment first:"
    echo "    source .venv/bin/activate"
    echo "then run \`make smoke\` again."
    exit 1
fi

echo "1. Importing si"
python -c "import si; print('   si ok')" || fails=$((fails + 1))

echo "2. Libraries the notebooks use"
python - <<'PY' || fails=$((fails + 1))
import importlib.util

needed = ["pandas", "numpy", "matplotlib", "textworld", "wandb"]
missing = [name for name in needed if not importlib.util.find_spec(name)]
if missing:
    print(f"   missing: {', '.join(missing)}")
    print("   fix: make install")
    raise SystemExit(1)
print("   libraries ok")
PY

echo "3. TextWorld can build a game"
if command -v tw-make >/dev/null 2>&1; then
    tmp=$(mktemp -d)
    if tw-make custom --world-size 2 --nb-objects 3 --quest-length 2 --seed 1 \
         --output "$tmp/smoke.z8" >/dev/null 2>&1; then
        echo "   tw-make ok"
    else
        echo "   tw-make failed to build a game"
        fails=$((fails + 1))
    fi
    rm -rf "$tmp"
else
    echo "   tw-make is not on your PATH -- is the virtual environment activated?"
    fails=$((fails + 1))
fi

echo "4. Your games"
python - <<'PY'
from si.env import list_tasks

try:
    tasks = list_tasks("textworld")
except Exception as exc:
    print(f"   could not list games: {exc}")
else:
    if tasks:
        print(f"   {len(tasks)} game(s) ready")
    else:
        print("   no games yet. The notebooks generate the few they need, or run `make data`.")
PY

echo
if [ "$fails" -eq 0 ]; then
    echo "all checks passed."
    echo
    echo "Task Set 2 starts with the calibration gate:"
    echo "    notebooks/shared/P2_calibration.ipynb"
    echo "Then your pod's notebook:"
    echo "    notebooks/pod-a/A9_branch_points.ipynb    (Pod A, Study A)"
    echo "    notebooks/pod-b/B9_decision_points.ipynb  (Pod B, Study B)"
else
    echo "$fails check(s) failed. Check that the venv is active (source .venv/bin/activate), then ask in #help with the output above."
    exit 1
fi
