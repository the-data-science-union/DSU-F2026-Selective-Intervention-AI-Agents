"""Replayable agent environments: TextWorld (primary) and ALFWorld (fallback).

Everything in the project loads an environment through `make_env`, so switching environments is
a one-line config change. See `si.env.base` for the interface and why replay is exact.

Try one by hand:
    python -m si.env --list
    python -m si.env --env textworld --task easy/task_1000 --steps 10 --seed 0

Owner: the lead (with P1 Infrastructure). Due: before Week 2 (lead pre-work), with a passing
replay test.
"""

from si.env.base import Observation, TextEnv

__all__ = ["Observation", "TextEnv", "make_env", "list_tasks", "ENV_NAMES"]

ENV_NAMES = ("textworld", "alfworld")


def make_env(name: str, task_id: str, **kwargs) -> TextEnv:
    """Open one task in the named environment.

    Args:
        name: `"textworld"` or `"alfworld"`.
        task_id: TextWorld `level/task_<seed>` (e.g. `easy/task_1000`), or an ALFWorld task
            path as listed by `list_tasks("alfworld")`.
        **kwargs: passed to the environment (e.g. `games_dir`, `data_dir`).

    Returns:
        A `TextEnv`. Use it as a context manager, or call `close()` when done.
    """
    if name == "textworld":
        from si.env.textworld_env import TextWorldEnv

        return TextWorldEnv(task_id, **kwargs)
    if name == "alfworld":
        from si.env.alfworld_env import ALFWorldEnv

        return ALFWorldEnv(task_id, **kwargs)
    raise ValueError(f"unknown environment {name!r}; expected one of {ENV_NAMES}")


def list_tasks(name: str, split: str | None = None, **kwargs) -> list[str]:
    """List the task IDs available on disk.

    Args:
        name: `"textworld"` or `"alfworld"`.
        split: TextWorld difficulty level (`easy`/`medium`/`hard`) or ALFWorld split.
        **kwargs: passed through (e.g. `games_dir`, `data_dir`, `limit`).

    Returns:
        Sorted task IDs. Empty if nothing has been generated or downloaded yet
        (run `make data`).
    """
    if name == "textworld":
        from si.env.textworld_gen import list_games

        found = list_games(level=split, **kwargs)
        if split is not None and not found:
            # A mistyped level would otherwise return an empty list and fail several steps
            # later with no hint about the typo. Report what does exist on disk, which also
            # covers levels generated into a custom games_dir.
            available = sorted({task.split("/")[0] for task in list_games(**kwargs)})
            raise ValueError(
                f"no TextWorld games found for level {split!r}. "
                f"Levels present on disk: {available or 'none — run `make data`'}."
            )
        return found
    if name == "alfworld":
        from si.env.alfworld_env import list_alfworld_tasks

        return list_alfworld_tasks(split=split, **kwargs)
    raise ValueError(f"unknown environment {name!r}; expected one of {ENV_NAMES}")
