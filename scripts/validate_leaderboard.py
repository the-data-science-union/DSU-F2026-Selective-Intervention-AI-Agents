"""Refuse a leaderboard row that would quietly corrupt the project's results.

Run by `.github/workflows/results.yml` on every PR that touches `results/leaderboard/`, and
again on merge, so a bad row is caught while its author is still looking at it:

    python scripts/validate_leaderboard.py          # exit 1 on any problem

`si.eval.leaderboard._validate` already runs at submit time, inside the member's notebook. This
re-runs those rules over the committed file and adds the ones that only make sense across rows
(duplicates, unknown people, a hand-edited line). A row is written by an append-only JSONL
write from a notebook, so by the time it reaches a PR it can also have been edited by hand --
which is exactly how a value with no provenance, or a percentage where a share belongs, gets in.

Deliberately NOT checked: whether a number is scientifically good. A negative Qini, a null
H4 result and a wide interval are all legitimate findings, and the preregistration names
several of them as falsification conditions. This checks that a row is well formed and
traceable, never that it is favourable.
"""

from __future__ import annotations

import json
import sys
from dataclasses import MISSING, fields
from pathlib import Path

sys.path.insert(0, "src")

from si.eval.leaderboard import (  # noqa: E402
    EstimatorEntry,
    PolicyEntry,
    _validate,
    leaderboard_dir,
)

# Mirrors scripts/make_training_notebooks.py ASSIGNMENTS. A row from someone with no notebook is
# a typo in `person=` -- which would silently split one member's results into two leaderboard
# identities.
MEMBERS = {"ved", "sahil", "om", "mili", "shravani"}

# A stand-in row: the lead ran someone's notebook so a deadline is not missed, and the row says
# so in the identity rather than in a note nobody reads. `om-for-ved` is NOT ved's result -- if
# ved later submits, both rows appear and can be compared, which is the point. The roster shows
# the slot as provisional, never as done by that member.
STAND_IN_PREFIX = "om-for-"
KNOWN_PEOPLE = MEMBERS | {STAND_IN_PREFIX + m for m in MEMBERS}

FILES = {"estimators.jsonl": EstimatorEntry, "policies.jsonl": PolicyEntry}


def _check_file(path: Path, cls: type) -> list[str]:
    if not path.exists():
        return []
    problems: list[str] = []
    known = {f.name for f in fields(cls)}
    seen: dict[tuple[str, str, str], int] = {}
    key_field = "model" if cls is EstimatorEntry else "policy"

    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        where = f"{path.name}:{lineno}"
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            problems.append(f"{where}: not valid JSON ({exc.msg}). Hand-edited?")
            continue
        if not isinstance(row, dict):
            problems.append(f"{where}: expected a JSON object, got {type(row).__name__}")
            continue

        unknown = set(row) - known
        if unknown:
            problems.append(
                f"{where}: unknown field(s) {sorted(unknown)} -- the schema is "
                f"{cls.__name__}; add a field there rather than inventing one in a row"
            )
        # A field with no default holds dataclasses.MISSING, never None -- comparing against
        # None matched nothing, so a row missing `n_train` fell through to a raw
        # `TypeError: __init__() missing 1 required positional argument` instead of this
        # message. Caught by a test that asserted the readable text, not just the exit code.
        required = {
            f.name for f in fields(cls) if f.default is MISSING and f.default_factory is MISSING
        }
        missing = required - set(row)
        if missing:
            problems.append(f"{where}: missing required field(s) {sorted(missing)}")

        # Re-run the submit-time rules. Build the dataclass from the row so the same code path
        # that guards a notebook also guards the committed file.
        try:
            _validate(cls(**{k: v for k, v in row.items() if k in known}))
        except (ValueError, TypeError) as exc:
            problems.append(f"{where}: {exc}")

        person = row.get("person")
        if person and person not in KNOWN_PEOPLE:
            problems.append(
                f"{where}: person={person!r} has no training notebook. Known: "
                f"{sorted(KNOWN_PEOPLE)}. A typo here splits one member into two identities."
            )

        prov = row.get("provenance") or {}
        if not prov.get("git_commit"):
            problems.append(
                f"{where}: no provenance.git_commit -- every number in RESULTS.md has to be "
                "traceable to the code that produced it. Re-run the notebook cell instead of "
                "editing the row."
            )

        key = (row.get("person", ""), row.get("study", ""), row.get(key_field, ""))
        if key in seen:
            # Not fatal: read_entries keeps the newest, which is the documented re-run
            # behaviour. Worth saying out loud so a member knows which row counts.
            print(
                f"note: {where} repeats {key} from line {seen[key]}; the later row wins "
                "at render time (that is the re-run behaviour, not an error)"
            )
        seen[key] = lineno

    return problems


def main() -> int:
    base = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    d = leaderboard_dir(base)
    problems: list[str] = []
    counts = {}
    for name, cls in FILES.items():
        path = d / name
        problems += _check_file(path, cls)
        counts[name] = (
            sum(1 for line in path.read_text().splitlines() if line.strip()) if path.exists() else 0
        )

    if problems:
        print(f"\n{len(problems)} problem(s) in the leaderboard:\n", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        print(
            "\nFix the row in the notebook and re-run its submit cell. Do not hand-edit the "
            "JSONL: the provenance block is what makes a number auditable.",
            file=sys.stderr,
        )
        return 1

    total = sum(counts.values())
    detail = ", ".join(f"{n.split('.')[0]} {c}" for n, c in counts.items())
    print(f"leaderboard OK: {total} row(s) ({detail})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
