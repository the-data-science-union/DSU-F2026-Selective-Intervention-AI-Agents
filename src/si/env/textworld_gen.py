"""Generate the TextWorld task set from `configs/env/textworld.yaml`.

Games are written to `GAMES_DIR/<level>/task_<seed>.z8`. Generation is skipped for games that
already exist, so `make data` is safe to re-run.

The task set is defined by the config (difficulty knobs plus a seed range), not by the game
files, so anyone can regenerate the identical set from the repo. That's why game files are
never committed.

Owner: P1 Infrastructure (with the lead). Due: Week 2.
"""

import subprocess
from dataclasses import dataclass
from pathlib import Path

import yaml

from si.paths import get_paths

GAME_SUFFIX = ".z8"


@dataclass(frozen=True)
class Level:
    """One difficulty level from the config."""

    name: str
    world_size: int
    nb_objects: int
    quest_length: int
    seed_start: int
    n_tasks: int

    def seeds(self) -> list[int]:
        """The seeds for this level, one per task."""
        return [self.seed_start + i for i in range(self.n_tasks)]


def load_levels(config_path: Path | None = None) -> dict[str, Level]:
    """Read the difficulty levels from the TextWorld config."""
    path = config_path or get_paths().config_dir / "env" / "textworld.yaml"
    config = yaml.safe_load(path.read_text())
    return {name: Level(name=name, **spec) for name, spec in config["levels"].items()}


def game_path(level: str, seed: int, games_dir: Path | None = None) -> Path:
    """Where the game for (level, seed) lives."""
    root = games_dir or get_paths().games_dir
    return root / level / f"task_{seed}{GAME_SUFFIX}"


def task_id(level: str, seed: int) -> str:
    """The task ID used in configs, data and W&B: e.g. `medium/task_2003`."""
    return f"{level}/task_{seed}"


def parse_task_id(task: str) -> tuple[str, int]:
    """Split a task ID back into (level, seed)."""
    try:
        level, name = task.split("/")
        return level, int(name.removeprefix("task_"))
    except (ValueError, AttributeError) as exc:
        raise ValueError(f"task_id must look like 'medium/task_2003', got {task!r}") from exc


def generate_level(level: Level, games_dir: Path | None = None, quiet: bool = True) -> list[Path]:
    """Generate every game for one level, skipping any that already exist."""
    created = []
    for seed in level.seeds():
        target = game_path(level.name, seed, games_dir)
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        command = [
            "tw-make", "custom",
            "--world-size", str(level.world_size),
            "--nb-objects", str(level.nb_objects),
            "--quest-length", str(level.quest_length),
            "--seed", str(seed),
            "--output", str(target),
        ]  # fmt: skip
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0 or not target.exists():
            raise RuntimeError(
                f"tw-make failed for {task_id(level.name, seed)}.\n"
                f"Is TextWorld installed? Try: uv pip install -e '.[env]'\n"
                f"{result.stderr.strip()[-400:]}"
            )
        created.append(target)
        if not quiet:
            print(f"  generated {target.relative_to(target.parent.parent)}")
    return created


def generate_all(
    config_path: Path | None = None,
    games_dir: Path | None = None,
    levels: list[str] | None = None,
    quiet: bool = True,
) -> dict[str, int]:
    """Generate every level in the config. Returns how many games each level now has."""
    all_levels = load_levels(config_path)
    wanted = levels or list(all_levels)
    counts = {}
    for name in wanted:
        if name not in all_levels:
            raise ValueError(f"unknown level {name!r}; config has {sorted(all_levels)}")
        level = all_levels[name]
        created = generate_level(level, games_dir, quiet=quiet)
        total = sum(1 for seed in level.seeds() if game_path(name, seed, games_dir).exists())
        counts[name] = total
        if not quiet:
            print(f"{name}: {total} games ({len(created)} new)")
    return counts


def list_games(level: str | None = None, games_dir: Path | None = None) -> list[str]:
    """Task IDs of the games that exist on disk, sorted."""
    root = games_dir or get_paths().games_dir
    levels = [level] if level else [p.name for p in sorted(root.iterdir()) if p.is_dir()]
    tasks = []
    for name in levels:
        directory = root / name
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob(f"*{GAME_SUFFIX}")):
            tasks.append(f"{name}/{path.stem}")
    return tasks


def inspect_game(level: str, seed: int, games_dir: Path | None = None) -> dict:
    """Load one game, reset it, and report its objective and admissible commands.

    A quick sanity check that a generated game is playable, used by `make data` and the tests.
    """
    import textworld

    path = game_path(level, seed, games_dir)
    if not path.exists():
        raise FileNotFoundError(f"TextWorld game not found at {path}. Run `make data` first.")
    infos = textworld.EnvInfos(
        admissible_commands=True, objective=True, won=True, lost=True, score=True, max_score=True
    )
    env = textworld.start(str(path), request_infos=infos)
    try:
        state = env.reset()
        return {
            "task_id": task_id(level, seed),
            "objective": (state.get("objective") or "").strip(),
            "admissible_commands": list(state.get("admissible_commands") or []),
            "max_score": state.get("max_score"),
        }
    finally:
        env.close()


if __name__ == "__main__":
    counts = generate_all(quiet=False)
    print("\ntotals:", ", ".join(f"{k}={v}" for k, v in counts.items()))
