"""Built-in experiments, and loading an experiment from a pod folder.

An experiment config names an `entrypoint`, which is either:
- a built-in name registered here (e.g. `env_smoke`), or
- a file path and function, e.g. `pods/p3-modeling/experiments/xlearner_v1.py:main`.

Pod folder names contain hyphens, so they can't be imported as packages; pod entrypoints are
loaded from the file path with importlib instead.

Every entrypoint has the signature `main(cfg, ctx) -> dict`, where the returned dict holds the
summary metrics for the run.

Owner: P1 Infrastructure. Due: Week 2.
"""

import importlib.util
from collections.abc import Callable
from pathlib import Path

from si.paths import repo_root

# Short pod codes -> the folder each pod works in. Defined once, used by the runner and by
# `make new-exp`.
POD_FOLDERS = {
    "p1": "pods/p1-infrastructure",
    "p2": "pods/p2-data-design",
    "p3": "pods/p3-modeling",
    "p4": "pods/p4-causal-eval",
    "p5": "pods/p5-analysis-critic",
    "lead": "pods/lead",
}

_BUILTINS: dict[str, Callable] = {}


def builtin(name: str) -> Callable:
    """Register a built-in experiment under `name`."""

    def decorator(func: Callable) -> Callable:
        _BUILTINS[name] = func
        return func

    return decorator


def list_builtins() -> list[str]:
    """Names of the built-in experiments."""
    _load_builtin_module()
    return sorted(_BUILTINS)


def _load_builtin_module() -> None:
    """Import the module that registers the built-ins."""
    from si.runner import experiments  # noqa: F401


def resolve_entrypoint(entrypoint: str) -> Callable:
    """Turn an `entrypoint` string from a config into a callable.

    Args:
        entrypoint: a built-in name, or `path/to/file.py:function`.

    Returns:
        The `main(cfg, ctx) -> dict` callable.
    """
    _load_builtin_module()
    if entrypoint in _BUILTINS:
        return _BUILTINS[entrypoint]

    if ":" not in entrypoint:
        raise ValueError(
            f"Unknown entrypoint {entrypoint!r}.\n"
            f"Use a built-in ({', '.join(sorted(_BUILTINS))}) or "
            f"'path/to/file.py:function', e.g. "
            f"'pods/p3-modeling/experiments/xlearner_v1.py:main'."
        )

    path_part, func_name = entrypoint.rsplit(":", 1)
    path = Path(path_part)
    if not path.is_absolute():
        path = repo_root() / path
    if not path.is_file():
        raise FileNotFoundError(
            f"Experiment script not found at {path}.\n"
            f"Create it with `make new-exp POD=<pod> PERSON=<name> NAME=<name>`, "
            f"or fix `entrypoint` in your experiment config."
        )

    spec = importlib.util.spec_from_file_location(f"si_experiment_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {path} as a Python module.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    if not hasattr(module, func_name):
        raise AttributeError(
            f"{path} has no function named {func_name!r}. "
            f"An experiment script needs `def {func_name}(cfg, ctx) -> dict`."
        )
    return getattr(module, func_name)
