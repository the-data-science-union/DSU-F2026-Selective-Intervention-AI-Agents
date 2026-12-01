# Common tasks. Run inside the activated virtual environment (see SETUP.md).
# `make help` lists everything.

# Default to mock so tests and a fresh clone never need a key or a network call.
#
# Only export LLM_MODE when it is already set in the environment. `export LLM_MODE ?= mock` would
# push `mock` into every child process, and os.environ beats .env -- so a real LLM_MODE in .env
# could never take effect and `make check-llm` always reported mock mode.
ifdef LLM_MODE
export LLM_MODE
endif

# Import the package from src/ without relying on the editable install's .pth file. On macOS a
# .pth file can acquire the `hidden` file flag, which Python's `site` module skips silently, so
# `import si` stops working even though the install succeeded. `make install` fixes this by
# that; this line means every target keeps working regardless.
export PYTHONPATH := src:$(PYTHONPATH)

# Always use the project venv's interpreter when one exists.
#
# A bare `python` resolves through PATH, and on macOS an Anaconda install commonly shadows the
# venv. That interpreter can still import `si` (PYTHONPATH above) while missing the project's
# pinned dependencies, so targets fail with confusing errors -- e.g. a `wandb` with no `login`
# attribute. Falling back to plain `python` keeps this working inside an activated environment.
PY := $(if $(wildcard .venv/bin/python),.venv/bin/python,python)

# Put the venv's bin/ first on PATH for every target.
#
# $(PY) fixes the interpreter, but not the console scripts the project shells out to. TextWorld
# generation runs `tw-make` through subprocess, which searches PATH and knows nothing about which
# Python called it -- so without this, `make test` fails with `No such file or directory:
# 'tw-make'` on any machine where the venv is not already activated.
ifneq ($(wildcard .venv/bin),)
export PATH := $(CURDIR)/.venv/bin:$(PATH)
endif

.PHONY: help install hooks test lint format notebooks smoke data data-alfworld run new-exp

help:
	@echo "Setup"
	@echo "  make install           install the project and dev tools"
	@echo "  make hooks             install the pre-commit hooks (once, after install)"
	@echo "  make data              generate the 200 TextWorld tasks -- run once, skips existing"
	@echo "  make data-alfworld     ...plus the ALFWorld fallback/comparison data (~2.2 GB)"
	@echo "                         not part of normal setup; both studies run on TextWorld"
	@echo ""
	@echo ""
	@echo "Checks"
	@echo "  make test              run the test suite (offline)"
	@echo "  make lint              check formatting and lint"
	@echo "  make format            fix formatting and lint"
	@echo "  make smoke             check your setup end to end"
	@echo "  make paths             show where every file lives"
	@echo "  make settings          show your settings, secrets masked"
	@echo "  make check-llm         check the model endpoint end to end"
	@echo ""
	@echo "Experiments"
	@echo "  make run EXP=lead/env_smoke               run an experiment"
	@echo "  make run EXP=study-a/foo ARGS='seed=2'    ...with overrides"
	@echo "  make new-exp TEAM=study-a PERSON=yourname NAME=branch_points"
	@echo "                                            scaffold a new experiment"

install:
	uv pip install -e ".[dev]"
	@${PY} scripts/install_sitecustomize.py

hooks:
	pre-commit install
	@echo "pre-commit installed: it now runs on every commit."

test:
	LLM_MODE=mock WANDB_MODE=disabled ${PY} -m pytest

lint:
	ruff check .
	ruff format --check .

format:
	ruff check --fix .
	ruff format .

# Regenerate the six per-member collection notebooks from scripts/make_collection_notebooks.py.
# They are generated, not hand-written, so the three sets in a pod cannot drift apart. Edit the
# script, run this, commit the result.
#
# CAUTION: this overwrites ALL SIX notebooks. Once a member has worked in theirs -- their
# answers, their A7/A8 code, the stall run they found -- regenerating destroys that with no
# warning and no error. It silently reverted a merged set once. The guard below refuses to run
# while any collection notebook has uncommitted changes, so the damage is at worst recoverable
# with `git checkout -- pods/<study>/collection/collect_set_<n>.ipynb`.
notebooks:
	@git diff --quiet -- 'pods/*/collection/*.ipynb' || { \
	  echo "refusing: a collection notebook has uncommitted changes."; \
	  echo "regenerating would overwrite them. Commit or stash first."; \
	  exit 1; }
	@${PY} scripts/make_collection_notebooks.py
	@# A committed notebook that carries a member's executed outputs is NOT protected by the
	@# dirty check above -- regenerating replaces it with a blank scaffold and `git status`
	@# then shows a legitimate-looking modification. This happened twice to a merged set.
	@# So: after generating, restore any notebook that HAD outputs in git but now has none.
	@${PY} scripts/protect_executed_notebooks.py

smoke:
	bash scripts/smoke.sh

data:
	${PY} scripts/make_data.py

# Opt-in: the ALFWorld fallback/comparison data (~2.2 GB). Not part of normal setup.
data-alfworld:
	${PY} scripts/make_data.py --with-alfworld

# Run an experiment:  make run EXP=lead/env_smoke ARGS='seed=2'
run:
ifndef EXP
	@echo "Usage: make run EXP=<pod>/<name>   e.g. make run EXP=lead/env_smoke"
	@echo "Available:"; ls configs/experiment/*/*.yaml 2>/dev/null | sed 's|configs/experiment/|  |; s|\.yaml$$||'
	@exit 1
endif
	${PY} -m si.run experiment=$(EXP) $(ARGS)

# Scaffold a new experiment:  make new-exp TEAM=study-a PERSON=yourname NAME=branch_points
# POD= still works as a deprecated alias for TEAM=.
new-exp:
ifdef POD
	@echo "note: POD= is deprecated; use TEAM=<study-a|study-b|lead>."
	${PY} scripts/new_experiment.py --team $(POD) --person $(PERSON) --name $(NAME)
else
ifndef TEAM
	@echo "Usage: make new-exp TEAM=<study-a|study-b|lead> PERSON=<name> NAME=<experiment_name>"
	@exit 1
endif
	${PY} scripts/new_experiment.py --team $(TEAM) --person $(PERSON) --name $(NAME)
endif





# Diagnose an environment that can't `import si`.
.PHONY: paths settings

# `make paths` / `make settings` always work, even if a bare `python -m si.paths` does not
# (see scripts/install_sitecustomize.py).
paths:
	@${PY} -m si.paths

settings:
	@${PY} -m si.settings

# Verify the model endpoint before spending GPU hours inside a collection run.
.PHONY: check-llm
check-llm:
	@${PY} scripts/check_llm.py

# Prove a collection run can collect, before leaving it alone for hours. `check-llm` tests the
# endpoint only; this tests every layer a run depends on together -- the notebook's per-task
# seed, seed distinctness and stability, the endpoint and its 429 handling, the games on disk,
# and the driver/member-function contract.
#
# Six separate failures this session each came from trusting a layer nobody had executed:
# fixing one surfaced the next. The worst cost 2.5 h of idle time on a run that died two
# seconds after launch while a PID sat there looking healthy. Run this first, every time.
#
#   make preflight STUDY=study-a NB=pods/study-a/collection/collect_set_3.ipynb
.PHONY: preflight
preflight:
	@${PY} scripts/preflight.py $(or ${STUDY},study-b) ${NB} ${ARGS}

# Render the members' leaderboard submissions into results/RESULTS.md -- the single artifact
# for the report. Reads only what the training notebooks appended, so every number traces to
# a member, a model and a commit.
.PHONY: results
results:
	@${PY} scripts/validate_leaderboard.py
	@${PY} scripts/render_results.py

# What CI runs on a pull request that touches results/leaderboard/: validate every submitted
# row, then assert RESULTS.md matches them. `make results` is the fix for a failure here.
.PHONY: results-check
results-check:
	@${PY} scripts/validate_leaderboard.py
	@${PY} scripts/render_results.py --check

# Regenerate the six training notebooks. Edit the generator, never the .ipynb files: six
# hand-maintained copies drift, and the pod's comparison depends on them being identical
# apart from the model section.
.PHONY: notebooks-training
notebooks-training:
	@${PY} scripts/make_training_notebooks.py

# Build data/pooled/<study>/ from the committed per-set files under results/. `data/` is
# gitignored, so a fresh clone needs this once before the training notebooks can load
# anything. The training notebooks also do it automatically on first run.
.PHONY: pool
pool:
	@${PY} scripts/pool_collections.py
