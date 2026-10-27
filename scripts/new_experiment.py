#!/usr/bin/env python3
"""Scaffold a new experiment: one config and one script, both ready to run.

    make new-exp POD=p3 PERSON=maya NAME=xlearner_v1

Creates:
    configs/experiment/p3/xlearner_v1.yaml      (from configs/experiment/_template.yaml)
    pods/p3-modeling/experiments/xlearner_v1.py (from pods/_experiment_template.py)

It never overwrites an existing file.

Owner: P1 Infrastructure. Due: Week 2.
"""

import argparse
import re
import sys

from si.paths import repo_root
from si.runner.registry import POD_FOLDERS

NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_]*$")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pod", required=True, choices=sorted(POD_FOLDERS))
    parser.add_argument("--person", required=True, help="your first name, lowercase")
    parser.add_argument("--name", required=True, help="experiment name, e.g. xlearner_v1")
    args = parser.parse_args(argv)

    for label, value in (("person", args.person), ("name", args.name)):
        if not NAME_PATTERN.match(value):
            print(
                f"{label} must be lowercase letters, digits and underscores (got {value!r}).",
                file=sys.stderr,
            )
            return 1

    root = repo_root()
    config_path = root / "configs" / "experiment" / args.pod / f"{args.name}.yaml"
    script_path = root / POD_FOLDERS[args.pod] / "experiments" / f"{args.name}.py"

    existing = [p for p in (config_path, script_path) if p.exists()]
    if existing:
        print("Refusing to overwrite:", file=sys.stderr)
        for path in existing:
            print(f"  {path.relative_to(root)}", file=sys.stderr)
        print("Pick a different NAME, or delete those files first.", file=sys.stderr)
        return 1

    entrypoint = f"{POD_FOLDERS[args.pod]}/experiments/{args.name}.py:main"

    config = (root / "configs" / "experiment" / "_template.yaml").read_text()
    config = config.replace("name: FILL_ME", f"name: {args.name}")
    config = config.replace("entrypoint: FILL_ME", f"entrypoint: {entrypoint}")
    config = config.replace("pod: FILL_ME # p1 | p2 | p3 | p4 | p5 | lead", f"pod: {args.pod}")
    config = config.replace(
        "person: FILL_ME # your first name, lowercase", f"person: {args.person}"
    )

    config_path.parent.mkdir(parents=True, exist_ok=True)
    script_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(config)
    script_path.write_text((root / "pods" / "_experiment_template.py").read_text())

    print("created:")
    print(f"  {config_path.relative_to(root)}")
    print(f"  {script_path.relative_to(root)}")
    print()
    print("Edit both, then run:")
    print(f"  make run EXP={args.pod}/{args.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
