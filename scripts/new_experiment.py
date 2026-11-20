#!/usr/bin/env python3
"""Scaffold a new experiment: one config and one script, both ready to run.

    make new-exp TEAM=study-a PERSON=yourname NAME=branch_points

Creates:
    configs/experiment/study-a/branch_points.yaml   (from configs/experiment/_template.yaml)
    pods/study-a/experiments/branch_points.py       (from pods/_experiment_template.py)

It never overwrites an existing file.

Owner: P1 Infrastructure. Due: Week 2.
"""

import argparse
import re
import sys

from si.paths import repo_root
from si.runner.registry import TEAM_FOLDERS, resolve_team

NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_]*$")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--team",
        required=True,
        help="study-a, study-b or lead (old pod codes p1-p5 still work)",
    )
    parser.add_argument("--person", required=True, help="your first name, lowercase")
    parser.add_argument("--name", required=True, help="experiment name, e.g. branch_points")
    args = parser.parse_args(argv)

    try:
        team = resolve_team(args.team)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1

    for label, value in (("person", args.person), ("name", args.name)):
        if not NAME_PATTERN.match(value):
            print(
                f"{label} must be lowercase letters, digits and underscores (got {value!r}).",
                file=sys.stderr,
            )
            return 1

    root = repo_root()
    config_path = root / "configs" / "experiment" / team / f"{args.name}.yaml"
    script_path = root / TEAM_FOLDERS[team] / "experiments" / f"{args.name}.py"

    existing = [p for p in (config_path, script_path) if p.exists()]
    if existing:
        print("Refusing to overwrite:", file=sys.stderr)
        for path in existing:
            print(f"  {path.relative_to(root)}", file=sys.stderr)
        print("Pick a different NAME, or delete those files first.", file=sys.stderr)
        return 1

    entrypoint = f"{TEAM_FOLDERS[team]}/experiments/{args.name}.py:main"

    config = (root / "configs" / "experiment" / "_template.yaml").read_text()
    # Drop the template's own "how to use this template" header from the generated file.
    config = config.replace(
        "# Template for a new experiment. `make new-exp TEAM=study-a PERSON=yourname "
        "NAME=branch_points`\n"
        "# copies this to configs/experiment/study-a/branch_points.yaml and fills in the "
        "FILL_ME fields.\n",
        "",
    )
    config = config.replace("name: FILL_ME", f"name: {args.name}")
    config = config.replace("entrypoint: FILL_ME", f"entrypoint: {entrypoint}")
    config = config.replace("team: FILL_ME # study-a | study-b | lead", f"team: {team}")
    config = config.replace(
        "person: FILL_ME # your first name, lowercase", f"person: {args.person}"
    )

    # Read the template before creating anything, so a missing template cannot leave a
    # config file behind with no script next to it.
    template = root / "pods" / "_experiment_template.py"
    if not template.is_file():
        print(f"Missing the experiment template: {template.relative_to(root)}", file=sys.stderr)
        print("Restore it with `git checkout pods/_experiment_template.py`.", file=sys.stderr)
        return 1
    script_body = template.read_text()

    config_path.parent.mkdir(parents=True, exist_ok=True)
    script_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(config)
    script_path.write_text(script_body)

    print("created:")
    print(f"  {config_path.relative_to(root)}")
    print(f"  {script_path.relative_to(root)}")
    print()
    print("Edit both, then run:")
    print(f"  make run EXP={team}/{args.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
