#!/usr/bin/env bash
# Smoke tests from SETUP.md. Run inside the activated virtual environment.
set -u
mkdir -p tw_games

echo "1. Libraries"
python -c "import pandas, sklearn, lightgbm, econml, torch, langgraph, wandb; print('libs ok')" || exit 1

echo "2. TextWorld"
tw-make custom --world-size 3 --nb-objects 5 --quest-length 3 --seed 1 --output tw_games/smoke.z8 \
  && echo "textworld ok" || exit 1

echo "3. ALFWorld game files"
alfworld-download && echo "alfworld ok" || exit 1

echo "4. W&B dataset pull: skipped until the lead publishes sim-cate (see SETUP.md)"
echo "5. Agent in replay mode: skipped until 'make toy' exists (Week 4)"
echo "all available smoke tests passed"
