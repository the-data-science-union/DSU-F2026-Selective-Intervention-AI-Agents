# Common tasks. Run inside the activated virtual environment (see SETUP.md).
# `make help` lists everything.

export LLM_MODE ?= mock

# Import the package from src/ without relying on the editable install's .pth file. On macOS a
# .pth file can acquire the `hidden` file flag, which Python's `site` module skips silently, so
# `import si` stops working even though the install succeeded. `make install` fixes this by
# that; this line means every target keeps working regardless.
export PYTHONPATH := src:$(PYTHONPATH)

.PHONY: help install hooks test lint format smoke data data-alfworld run new-exp

help:
	@echo "Setup"
	@echo "  make install           install the project and dev tools"
	@echo "  make hooks             install the pre-commit hooks (once, after install)"
	@echo "  make data              generate the TextWorld tasks (all 60, seconds) -- all you need"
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
	@echo "  make new-exp TEAM=study-a PERSON=maya NAME=branch_points"
	@echo "                                            scaffold a new experiment"

install:
	uv pip install -e ".[dev]"
	@python scripts/install_sitecustomize.py

hooks:
	pre-commit install
	@echo "pre-commit installed: it now runs on every commit."

test:
	LLM_MODE=mock WANDB_MODE=disabled python -m pytest

lint:
	ruff check .
	ruff format --check .

format:
	ruff check --fix .
	ruff format .

smoke:
	bash scripts/smoke.sh

data:
	python scripts/make_data.py

# Opt-in: the ALFWorld fallback/comparison data (~2.2 GB). Not part of normal setup.
data-alfworld:
	python scripts/make_data.py --with-alfworld

# Run an experiment:  make run EXP=lead/env_smoke ARGS='seed=2'
run:
ifndef EXP
	@echo "Usage: make run EXP=<pod>/<name>   e.g. make run EXP=lead/env_smoke"
	@echo "Available:"; ls configs/experiment/*/*.yaml 2>/dev/null | sed 's|configs/experiment/|  |; s|\.yaml$$||'
	@exit 1
endif
	python -m si.run experiment=$(EXP) $(ARGS)

# Scaffold a new experiment:  make new-exp TEAM=study-a PERSON=maya NAME=branch_points
# POD= still works as a deprecated alias for TEAM=.
new-exp:
ifdef POD
	@echo "note: POD= is deprecated; use TEAM=<study-a|study-b|lead>."
	python scripts/new_experiment.py --team $(POD) --person $(PERSON) --name $(NAME)
else
ifndef TEAM
	@echo "Usage: make new-exp TEAM=<study-a|study-b|lead> PERSON=<name> NAME=<experiment_name>"
	@exit 1
endif
	python scripts/new_experiment.py --team $(TEAM) --person $(PERSON) --name $(NAME)
endif





# Diagnose an environment that can't `import si`.
.PHONY: paths settings

# `make paths` / `make settings` always work, even if a bare `python -m si.paths` does not
# (see scripts/install_sitecustomize.py).
paths:
	@python -m si.paths

settings:
	@python -m si.settings

# Verify the model endpoint before spending GPU hours inside a collection run.
.PHONY: check-llm
check-llm:
	@python scripts/check_llm.py
