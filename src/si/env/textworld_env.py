"""TextWorld wrapper: the project's primary environment.

Loads a generated game by task ID (e.g. `medium/task_2003`) from `GAMES_DIR`. Generate the
games with `make data` first; this module never generates them, so the task set always comes
from the config (see `si.env.textworld_gen`).

Owner: the lead (with P1 Infrastructure). Due: before Week 2.
"""

from pathlib import Path

from si.env.base import Observation, TextEnv
from si.env.textworld_gen import game_path, parse_task_id

# Cheap and useful: everything the agent or a feature needs, nothing expensive.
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


class TextWorldEnv(TextEnv):
    """One generated TextWorld task.

    Deterministic given the game file, which is what makes `replay()` exact.
    """

    name = "textworld"

    def __init__(self, task_id: str, games_dir: Path | None = None):
        """Open a task.

        Args:
            task_id: e.g. `medium/task_2003` (see `si.env.textworld_gen.task_id`).
            games_dir: override where games are read from; defaults to `GAMES_DIR`.
        """
        import textworld

        self.task_id = task_id
        level, seed = parse_task_id(task_id)
        self._path = game_path(level, seed, games_dir)
        if not self._path.exists():
            raise FileNotFoundError(
                f"TextWorld game not found at {self._path}.\n"
                f"Run `make data` to generate the task set, then try again.\n"
                f"To see where the project looks for games, run: python -m si.paths"
            )
        self._env = textworld.start(
            str(self._path), request_infos=textworld.EnvInfos(**_REQUESTED_INFOS)
        )
        self._history: list[str] = []
        self._step_count = 0
        self._done = False

    def _observation(self, state, text: str | None = None) -> Observation:
        """Convert a TextWorld GameState into our Observation."""
        return Observation(
            text=(text if text is not None else state.get("feedback")) or "",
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
            },
        )

    def reset(self) -> Observation:
        """Start the task over. Clears the action history."""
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
