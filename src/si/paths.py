"""Where everything lives. One place, so no other module hard-codes a path.

Every directory can be overridden with an environment variable, which is how the same code
runs on a laptop, in Colab, and on the GPU box. Variables are read at call time, so tests and
notebooks can change them after import.

Run `python -m si.paths` to print every path and whether it exists. That is the first thing to
try when something reports "file not found".

Owner: P1 Infrastructure (with the lead). Due: Week 2.
"""

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

# Env var name -> the attribute it overrides. Kept here so describe() can report the source.
ENV_OVERRIDES = {
    "data_dir": "SI_DATA_DIR",
    "games_dir": "SI_GAMES_DIR",
    "alfworld_data": "ALFWORLD_DATA",
    "llm_cache_dir": "SI_LLM_CACHE_DIR",
    "outputs_dir": "SI_OUTPUTS_DIR",
}


@lru_cache(maxsize=1)
def repo_root() -> Path:
    """The repo root: the nearest parent directory containing pyproject.toml."""
    for parent in [Path(__file__).resolve(), *Path(__file__).resolve().parents]:
        if (parent / "pyproject.toml").is_file():
            return parent
    # Installed as a plain package (no repo checkout): fall back to the current directory.
    return Path.cwd()


@dataclass(frozen=True)
class Paths:
    """Every directory the project uses."""

    repo_root: Path
    config_dir: Path
    data_dir: Path
    raw_dir: Path
    sim_dir: Path
    artifact_dir: Path
    games_dir: Path
    alfworld_data: Path
    llm_cache_dir: Path
    outputs_dir: Path

    # Directories we create on demand. ALFWorld manages its own cache, and config_dir is
    # committed, so neither is listed here.
    WRITABLE = (
        "data_dir", "raw_dir", "sim_dir", "artifact_dir",
        "games_dir", "llm_cache_dir", "outputs_dir",
    )  # fmt: skip

    def ensure_dirs(self) -> "Paths":
        """Create the writable directories if they don't exist yet."""
        for name in self.WRITABLE:
            getattr(self, name).mkdir(parents=True, exist_ok=True)
        return self


def _env_path(var: str, default: Path) -> Path:
    """Read a path from the environment, falling back to `default`."""
    value = os.environ.get(var)
    return Path(value).expanduser().resolve() if value else default


def get_paths() -> Paths:
    """Build the current set of paths, honouring environment overrides."""
    root = repo_root()
    data_dir = _env_path("SI_DATA_DIR", root / "data")
    return Paths(
        repo_root=root,
        config_dir=root / "configs",
        data_dir=data_dir,
        raw_dir=data_dir / "raw",
        sim_dir=data_dir / "sim",
        artifact_dir=data_dir / "artifacts",
        games_dir=_env_path("SI_GAMES_DIR", root / "tw_games"),
        alfworld_data=_env_path("ALFWORLD_DATA", Path("~/.cache/alfworld").expanduser()),
        llm_cache_dir=_env_path("SI_LLM_CACHE_DIR", root / "llm_cache"),
        outputs_dir=_env_path("SI_OUTPUTS_DIR", root / "outputs"),
    )


def ensure_dirs() -> Paths:
    """Create the writable directories and return the paths."""
    return get_paths().ensure_dirs()


def is_colab() -> bool:
    """Whether we're running in Google Colab."""
    return "google.colab" in str(os.environ.get("PYTHONPATH", "")) or _colab_import()


def _colab_import() -> bool:
    try:
        import google.colab  # noqa: F401
    except ImportError:
        return False
    return True


def describe() -> str:
    """A readable table of every path, whether it exists, and what set it."""
    paths = get_paths()
    rows = [
        (name, getattr(paths, name), ENV_OVERRIDES.get(name, ""))
        for name in (
            "repo_root",
            "config_dir",
            "data_dir",
            "raw_dir",
            "sim_dir",
            "artifact_dir",
            "games_dir",
            "alfworld_data",
            "llm_cache_dir",
            "outputs_dir",
        )  # fmt: skip
    ]
    width = max(len(n) for n, _, _ in rows)
    lines = [f"Colab: {is_colab()}", ""]
    lines.append(f"{'name'.ljust(width)}  exists  set by            path")
    lines.append(f"{'-' * width}  ------  ----------------  ----")
    for name, path, var in rows:
        exists = "yes" if path.exists() else "no"
        source = var if var and os.environ.get(var) else ("default" if var else "-")
        lines.append(f"{name.ljust(width)}  {exists.ljust(6)}  {source.ljust(16)}  {path}")
    lines.append("")
    lines.append("Override any path marked with an env var, e.g. SI_DATA_DIR=/content/si-data.")
    return "\n".join(lines)


if __name__ == "__main__":
    print(describe())
