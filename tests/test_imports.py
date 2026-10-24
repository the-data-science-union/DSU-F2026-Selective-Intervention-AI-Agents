import importlib

import pytest

SUBPACKAGES = [
    "env",
    "agent",
    "studies",
    "data",
    "models",
    "policy",
    "eval",
    "integrations",
    "analysis",
]


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackage_imports(name):
    module = importlib.import_module(f"si.{name}")
    assert module.__doc__
