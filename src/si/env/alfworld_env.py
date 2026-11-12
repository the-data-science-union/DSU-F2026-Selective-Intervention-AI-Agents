"""ALFWorld wrapper (text-only): the fallback environment and comparison slice.

ALFWorld is the standard benchmark in prior agent work, including the Intervention Paradox
study, so an ALFWorld slice makes our numbers comparable. It is also the fallback if the Week 3
pilot finds TextWorld unsuitable.

**Current limitation (to resolve in Week 3).** ALFWorld's own API loads a *set* of games and
iterates them, rather than opening one game by ID. This wrapper therefore resolves a task ID to
a specific game file and opens it with `textworld.start`, which is possible because ALFWorld
games are TextWorld games underneath. That keeps single-task loading and replay simple and
identical to `TextWorldEnv`.

What this means in practice:
- Task IDs are paths relative to the ALFWorld data directory, as listed by `list_alfworld_tasks`.
- ALFWorld's own observation post-processing (its `AlfredTWEnv` wrappers) is NOT applied, so the
  raw text differs slightly from what ALFWorld-based papers show. For measuring intervention
  effects this is fine, because every arm sees the same text. Before publishing an
  ALFWorld-comparable number, check this against ALFWorld's own wrapper.

Requires the game files, which are NOT downloaded by default because both studies run on
TextWorld: run `make data-alfworld` (or `alfworld-download`) to fetch them (~2.2 GB). Install
the environment extras with `uv pip install -e '.[env]'`.

Owner: P1 Infrastructure (with the lead). Due: Week 3 (fallback decision).
"""

from pathlib import Path

from si.env.base import Observation, TextEnv
from si.paths import get_paths

# ALFWorld ships TextWorld game files; these are the playable ones.
GAME_GLOB = "**/*.tw-pddl"
_REQUESTED_INFOS = dict(
    admissible_commands=True,
    objective=True,
    won=True,
    lost=True,
    score=True,
    max_score=True,
    moves=True,
    description=True,
    inventory=True,
)


def alfworld_root(data_dir: Path | None = None) -> Path:
    """Where the ALFWorld game files live (ALFWORLD_DATA, default ~/.cache/alfworld)."""
    return data_dir or get_paths().alfworld_data


def list_alfworld_tasks(
    split: str | None = None, data_dir: Path | None = None, limit: int | None = None
) -> list[str]:
    """Task IDs available on disk, as paths relative to the ALFWorld data directory.

    Args:
        split: restrict to a split directory, e.g. `eval_out_of_distribution`.
        data_dir: override the ALFWorld data directory.
        limit: return at most this many task IDs.

    Returns:
        Sorted task IDs. Empty if the data hasn't been downloaded.
    """
    root = alfworld_root(data_dir)
    if not root.exists():
        return []
    search_root = root / split if split else root
    if not search_root.exists():
        return []
    tasks = sorted(str(path.parent.relative_to(root)) for path in search_root.glob(GAME_GLOB))
    # One game per task directory; de-duplicate while keeping order.
    unique = list(dict.fromkeys(tasks))
    return unique[:limit] if limit else unique


def _resolve_game(task_id: str, data_dir: Path | None = None) -> Path:
    """Find the playable game file for a task ID."""
    root = alfworld_root(data_dir)
    directory = root / task_id
    if not directory.exists():
        raise FileNotFoundError(
            f"ALFWorld task not found at {directory}.\n"
            f"Run `make data-alfworld` (or `alfworld-download`) to fetch the game files "
            f"(~2.2 GB; not downloaded by default, since both studies run on TextWorld).\n"
            f"To list the tasks available, run: python -m si.env --list --env alfworld\n"
            f"To see where the project looks, run: python -m si.paths"
        )
    games = sorted(directory.glob("*.tw-pddl"))
    if not games:
        raise FileNotFoundError(f"No ALFWorld game file (*.tw-pddl) inside {directory}.")
    return games[0]


class ALFWorldEnv(TextEnv):
    """One ALFWorld (text-only) task, opened directly as a TextWorld game.

    See the module docstring for the current limitation.
    """

    name = "alfworld"

    def __init__(self, task_id: str, data_dir: Path | None = None):
        """Open an ALFWorld task by ID (see `list_alfworld_tasks`)."""
        import textworld

        self.task_id = task_id
        self._path = _resolve_game(task_id, data_dir)
        self._env = textworld.start(
            str(self._path), request_infos=textworld.EnvInfos(**_REQUESTED_INFOS)
        )
        self._history: list[str] = []
        self._step_count = 0
        self._done = False

    def _observation(self, state) -> Observation:
        return Observation(
            text=state.get("feedback") or "",
            admissible_commands=list(state.get("admissible_commands") or []),
            objective=(state.get("objective") or "").strip(),
            score=float(state.get("score") or 0.0),
            won=bool(state.get("won")),
            lost=bool(state.get("lost")),
            done=self._done,
            step=self._step_count,
            info={
                "max_score": state.get("max_score"),
                "moves": state.get("moves"),
                "description": state.get("description"),
                "inventory": state.get("inventory"),
                "task_id": self.task_id,
                "game_file": str(self._path),
            },
        )

    def reset(self) -> Observation:
        """Start the task over."""
        self._history = []
        self._step_count = 0
        self._done = False
        return self._observation(self._env.reset())

    def step(self, action: str) -> Observation:
        """Apply one action."""
        if self._done:
            raise RuntimeError(
                f"{self.task_id} has finished; call reset() (or replay()) before stepping again."
            )
        state, _reward, done = self._env.step(action)
        self._history.append(action)
        self._step_count += 1
        self._done = bool(done)
        return self._observation(state)

    @property
    def history(self) -> list[str]:
        """The actions taken since the last reset."""
        return list(self._history)

    def close(self) -> None:
        """Release the game."""
        self._env.close()
