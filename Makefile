# Common tasks. Run inside the activated virtual environment (see SETUP.md).
# Targets whose code does not exist yet print a message and exit 0.

export LLM_MODE ?= mock

# $(call todo,<owner>,<week>)
define todo
	@echo "not implemented yet — owned by $(1), due Week $(2)"
endef

.PHONY: install test lint format smoke toy eval-estimator eval-policy reproduce

install:
	uv pip install -e ".[dev]"

test:
	LLM_MODE=mock python -m pytest

lint:
	ruff check .
	ruff format --check .

format:
	ruff check --fix .
	ruff format .

smoke:
	bash scripts/smoke.sh

toy:
	$(call todo,P1 with the lead,4)

eval-estimator:
	$(call todo,P4,3)

eval-policy:
	$(call todo,P4,3)

reproduce:
	$(call todo,the lead,9)
