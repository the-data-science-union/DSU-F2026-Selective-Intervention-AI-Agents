# Common tasks. Run inside the activated virtual environment (see SETUP.md).
# `make help` lists everything.

export LLM_MODE ?= mock

# Import the package from src/ without relying on the editable install's .pth file. On macOS a
# .pth file can acquire the `hidden` file flag, which Python's `site` module skips silently, so
# `import si` stops working even though the install succeeded. `make doctor` explains and fixes
# that; this line means every target keeps working regardless.
export PYTHONPATH := src:$(PYTHONPATH)

# $(call todo,<owner>,<week>)
define todo
	@echo "not implemented yet — owned by $(1), due Week $(2)"
endef

.PHONY: help install hooks test lint format smoke data run new-exp toy eval-estimator eval-policy reproduce

help:
	@echo "Setup"
	@echo "  make install           install the project and dev tools"
	@echo "  make hooks             install the pre-commit hooks (once, after install)"
	@echo "  make data              download ALFWorld data and generate the TextWorld tasks"
	@echo ""
	@echo "  make doctor            diagnose an environment that cannot import si"
	@echo ""
	@echo "Checks"
	@echo "  make test              run the test suite (offline)"
	@echo "  make lint              check formatting and lint"
	@echo "  make format            fix formatting and lint"
	@echo "  make smoke             check your setup end to end"
	@echo "  make paths             show where every file lives"
	@echo "  make settings          show your settings, secrets masked"
	@echo ""
	@echo "Experiments"
	@echo "  make run EXP=lead/env_smoke               run an experiment"
	@echo "  make run EXP=study-a/foo ARGS='seed=2'    ...with overrides"
	@echo "  make new-exp TEAM=study-a PERSON=maya NAME=branch_points"
	@echo "                                            scaffold a new experiment"
	@echo ""
	@echo "Not built yet"
	@echo "  make toy / eval-estimator / eval-policy / reproduce"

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

toy:
	$(call todo,P1 with the lead,4)

eval-estimator:
	$(call todo,P4,3)

eval-policy:
	$(call todo,P4,3)

reproduce:
	$(call todo,the lead,9)

# Diagnose an environment that can't `import si`.
.PHONY: doctor paths settings
doctor:
	@python scripts/doctor.py

# `make paths` / `make settings` always work, even if a bare `python -m si.paths` does not
# (see scripts/install_sitecustomize.py).
paths:
	@python -m si.paths

settings:
	@python -m si.settings
