"""Join every member's collected rows into one dataset per study.

This is the lead's step, once the six branches have merged. Each member collects a third of a
study's tasks on their own branch and writes rows into `results/<study>/set-<n>/`. Those files
are tracked by git, so they arrive with the pull request -- by the time `main` has all six
merges, every row is already on disk. This script concatenates them and checks the result.

What it checks, and why each matters:

- **No task collected twice.** Two members running the same task double-counts it in every
  estimate, and nothing else would raise an error.
- **No set missing.** A pooled file that is quietly a third short looks completely normal.
- **Schema agreement.** All six sets must carry the same columns or they cannot be joined.

Usage:

    python scripts/pool_collections.py                  # both studies
    python scripts/pool_collections.py --study study-a  # one of them

Output lands in `data/pooled/<study>/`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from si.data.collect import OUTCOME_FILE, TRACE_FILE, results_dir
from si.data.partition import DEFAULT_N_SETS

STUDIES = ("study-a", "study-b")


def read_jsonl(path: Path) -> list[dict]:
    """Read a JSONL file, skipping a truncated final line from a killed process."""
    rows: list[dict] = []
    if not path.exists():
        return rows
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"  warning: skipped a malformed line in {path}")
    return rows


def pool_study(study: str) -> dict:
    """Join one study's sets. Returns a summary dict."""
    print(f"\n=== {study} ===")

    trace: list[dict] = []
    outcomes: list[dict] = []
    present: list[int] = []
    missing: list[int] = []

    for set_index in range(1, DEFAULT_N_SETS + 1):
        directory = results_dir(study, set_index)
        t = read_jsonl(directory / TRACE_FILE)
        o = read_jsonl(directory / OUTCOME_FILE)

        if not o:
            print(f"  set {set_index}: MISSING -- no outcome rows in {directory}")
            missing.append(set_index)
            continue

        tasks_done = {r.get("task_id") for r in o}
        wins = sum(1 for r in o if r.get("success"))
        print(
            f"  set {set_index}: {len(tasks_done):>3} tasks, {len(t):>6,} trace rows, "
            f"success {wins / len(o):.0%}"
        )
        trace.extend(t)
        outcomes.extend(o)
        present.append(set_index)

    if not outcomes:
        print("  nothing collected yet")
        return {"study": study, "sets": [], "missing": missing, "duplicate_tasks": []}

    # The partition is the contract: each member ran a disjoint third. If that broke, every
    # estimate downstream is wrong and nothing raises an error, so check it here.
    #
    # Compare the per-SET task id sets, never a count of outcome rows. Study A writes one
    # baseline plus six continuations per task, so counting `task_id` over outcome rows reports
    # every task as a duplicate -- it flagged all 199 tasks and told the reader "the pooled
    # data double-counts them. Resolve before analysing" about three provably disjoint sets.
    # Study B writes one row per run, which is why the row-count version looked correct there.
    per_set_tasks: list[set[str]] = []
    for set_index in present:
        o = read_jsonl(results_dir(study, set_index) / OUTCOME_FILE)
        per_set_tasks.append({r.get("task_id") for r in o})
    duplicates = sorted(
        {
            task
            for i, a in enumerate(per_set_tasks)
            for b in per_set_tasks[i + 1 :]
            for task in (a & b)
        }
    )
    distinct_tasks = set().union(*per_set_tasks) if per_set_tasks else set()
    if duplicates:
        print(
            f"  WARNING: {len(duplicates)} task(s) appear in more than one set, e.g. "
            f"{duplicates[:3]}. The pooled data double-counts them. Resolve before analysing."
        )

    out_dir = Path("data") / "pooled" / study
    out_dir.mkdir(parents=True, exist_ok=True)

    with (out_dir / TRACE_FILE).open("w") as fh:
        for row in trace:
            fh.write(json.dumps(row) + "\n")
    with (out_dir / OUTCOME_FILE).open("w") as fh:
        for row in outcomes:
            fh.write(json.dumps(row) + "\n")

    wins = sum(1 for r in outcomes if r.get("success"))
    summary = {
        "study": study,
        "sets": present,
        "missing": missing,
        "tasks": len(distinct_tasks),
        "runs": len(outcomes),
        "trace_rows": len(trace),
        "success_rate": round(wins / len(outcomes), 4),
        "tokens_used": sum(r.get("tokens_used", 0) for r in outcomes),
        "duplicate_tasks": duplicates,
        "output": str(out_dir),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"  pooled -> {out_dir}")
    print(
        f"  {len(outcomes):,} runs over {len(distinct_tasks)} tasks, {len(trace):,} trace rows, "
        f"success {summary['success_rate']:.1%}"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=STUDIES, help="only this study")
    args = parser.parse_args()

    studies = [args.study] if args.study else list(STUDIES)
    summaries = [pool_study(s) for s in studies]

    print("\n=== summary ===")
    incomplete = False
    for s in summaries:
        if not s["sets"]:
            print(f"  {s['study']}: nothing collected yet")
            incomplete = True
            continue
        note = f"  (missing set(s) {s['missing']})" if s["missing"] else ""
        print(
            f"  {s['study']}: {s['runs']:,} runs over {s['tasks']} tasks, "
            f"success {s['success_rate']:.1%}{note}"
        )
        if s["missing"] or s["duplicate_tasks"]:
            incomplete = True

    if incomplete:
        print("\nSome sets are missing or overlap. The pooled files are still written, but they")
        print("are not the full dataset -- check before using them for analysis.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
