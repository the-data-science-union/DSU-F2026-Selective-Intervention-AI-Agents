# Common tasks. Run inside the activated virtual environment (see SETUP.md).
# `make help` lists everything.

export LLM_MODE ?= mock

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
	@echo "Checks"
	@echo "  make test              run the test suite (offline)"
	@echo "  make lint              check formatting and lint"
	@echo "  make format            fix formatting and lint"
	@echo "  make smoke             check your setup end to end"
	@echo ""
	@echo "Experiments"
	@echo "  make run EXP=lead/env_smoke          run an experiment"
	@echo "  make run EXP=p3/foo ARGS='seed=2'    ...with overrides"
	@echo "  make new-exp POD=p3 PERSON=maya NAME=xlearner_v1   scaffold a new experiment"
	@echo ""
	@echo "Not built yet"
	@echo "  make toy / eval-estimator / eval-policy / reproduce"

install:
	uv pip install -e ".[dev]"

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

# Scaffold a new experiment:  make new-exp POD=p3 PERSON=maya NAME=xlearner_v1
new-exp:
ifndef POD
	@echo "Usage: make new-exp POD=<p1..p5|lead> PERSON=<name> NAME=<experiment_name>"
	@exit 1
endif
	python scripts/new_experiment.py --pod $(POD) --person $(PERSON) --name $(NAME)

toy:
	$(call todo,P1 with the lead,4)

eval-estimator:
	$(call todo,P4,3)

eval-policy:
	$(call todo,P4,3)

reproduce:
	$(call todo,the lead,9)
