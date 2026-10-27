"""Built-in experiments, and loading an experiment from a pod folder.

An experiment config names an `entrypoint`, which is either:
- a built-in name registered here (e.g. `env_smoke`), or
- a file path and function, e.g. `pods/study-a/experiments/branch_points.py:main`.

Team folder names contain hyphens, so they can't be imported as packages; team entrypoints are
loaded from the file path with importlib instead.

Every entrypoint has the signature `main(cfg, ctx) -> dict`, where the returned dict holds the
summary metrics for the run.

Owner: P1 Infrastructure. Due: Week 2.
"""

import importlib.util
import warnings
from collections.abc import Callable
from pathlib import Path

from si.paths import repo_root

# Team codes -> the folder each team works in. Defined once, used by the runner and by
# `make new-exp`.
TEAM_FOLDERS = {
    "study-a": "pods/study-a",
    "study-b": "pods/study-b",
    "lead": "pods/lead",
}

# The old five-pod structure, kept so existing configs and commands keep working. See
# guide/decisions/0003-study-teams.md.
DEPRECATED_POD_CODES = {
    "p1": "lead",
    "p2": "study-a",
    "p3": "study-a",
    "p4": "study-a",
    "p5": "study-b",
}


def resolve_team(code: str) -> str:
    """Map a team code (or a deprecated pod code) to a team code.

    Raises:
        ValueError: if the code is neither a team nor a known old pod code.
    """
    if code in TEAM_FOLDERS:
        return code
    if code in DEPRECATED_POD_CODES:
        team = DEPRECATED_POD_CODES[code]
        warnings.warn(
            f"Pod code {code!r} is deprecated: the project now has two study teams. "
            f"Using team {team!r} instead. Update your config to `team: {team}`. "
            f"See guide/decisions/0003-study-teams.md.",
            DeprecationWarning,
            stacklevel=3,
        )
        return team
    raise ValueError(f"Unknown team {code!r}. Expected one of {sorted(TEAM_FOLDERS)}.")


def team_folder(code: str) -> str:
    """The folder a team works in, accepting deprecated pod codes."""
    return TEAM_FOLDERS[resolve_team(code)]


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
            f"'pods/study-a/experiments/branch_points.py:main'."
        )

    path_part, func_name = entrypoint.rsplit(":", 1)
    path = Path(path_part)
    if not path.is_absolute():
        path = repo_root() / path
    if not path.is_file():
        raise FileNotFoundError(
            f"Experiment script not found at {path}.\n"
            f"Create it with `make new-exp TEAM=<team> PERSON=<name> NAME=<name>`, "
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
