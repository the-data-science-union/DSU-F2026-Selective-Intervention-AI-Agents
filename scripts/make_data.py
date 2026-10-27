#!/usr/bin/env python3
"""Get the environment data ready: ALFWorld game files and the TextWorld task set.

    make data

Safe to re-run: the ALFWorld download is skipped when the data is already there, and TextWorld
games that already exist are left alone.

Game files are never committed. The task set is defined by `configs/env/textworld.yaml`, so
anyone can regenerate exactly the same tasks from the repo.

Owner: P1 Infrastructure. Due: Week 2.
"""

import argparse
import shutil
import subprocess
import sys

from si.env.textworld_gen import generate_all, inspect_game, load_levels
from si.paths import ensure_dirs, get_paths


def download_alfworld(skip: bool = False) -> str:
    """Download the ALFWorld game files unless they're already present."""
    data_dir = get_paths().alfworld_data
    if skip:
        return f"skipped (--no-alfworld); would go to {data_dir}"
    if data_dir.exists() and any(data_dir.iterdir()):
        return f"already present at {data_dir}"
    if shutil.which("alfworld-download") is None:
        return (
            "alfworld-download not found. Install the environment extras with "
            "`uv pip install -e '.[env]'`, then re-run `make data`."
        )
    print("downloading ALFWorld game files (this takes a few minutes)...")
    result = subprocess.run(["alfworld-download"], text=True)
    if result.returncode != 0:
        return "download FAILED; see the output above"
    return f"downloaded to {data_dir}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--no-alfworld", action="store_true", help="skip the ALFWorld download")
    parser.add_argument("--levels", nargs="*", help="only these TextWorld levels")
    parser.add_argument("--inspect", type=int, default=2, help="how many games to sanity-check")
    args = parser.parse_args(argv)

    ensure_dirs()
    paths = get_paths()

    alfworld_status = download_alfworld(skip=args.no_alfworld)

    print("\ngenerating TextWorld tasks...")
    try:
        counts = generate_all(levels=args.levels, quiet=False)
    except RuntimeError as exc:
        print(f"\nTextWorld generation failed:\n{exc}", file=sys.stderr)
        return 1

    # Sanity-check a couple of generated games: can we load them and get commands back?
    levels = load_levels()
    checked = []
    for name in list(counts):
        for seed in levels[name].seeds()[: args.inspect]:
            try:
                info = inspect_game(name, seed)
                checked.append((info["task_id"], len(info["admissible_commands"])))
            except Exception as exc:  # noqa: BLE001
                print(f"  WARNING: could not load {name}/task_{seed}: {exc}", file=sys.stderr)

    print("\n--- summary ---")
    for name, total in counts.items():
        level = levels[name]
        print(
            f"textworld {name:<7} {total:>3} games  "
            f"(world_size={level.world_size}, nb_objects={level.nb_objects}, "
            f"quest_length={level.quest_length})"
        )
    print(f"games dir       : {paths.games_dir}")
    print(f"alfworld data   : {alfworld_status}")
    if checked:
        print("playable check  : " + ", ".join(f"{t} ({n} commands)" for t, n in checked[:4]))
    print("\nNext: make run EXP=lead/env_smoke")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
