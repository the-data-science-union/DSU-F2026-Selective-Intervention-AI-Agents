"""Validate a collected set before opening a pull request: structure AND design integrity.

Usage:
    python scripts/validate_set.py study-b results/study-b/set-3
    python scripts/validate_set.py study-a results/study-a/set-1 67

The third argument is how many tasks the set should hold (default 66).

Run this on your own set before you open the PR. Exits 0 when the set is analysable and 1
with a list of failures when it is not.

Why the design half exists: on 2026-11-28 a full Study B set passed every structural check --
schema exact on all 12,091 rows, 66 distinct tasks, no duplicates, no bad token counts,
`rand_prob` correctly marginal at 0.075/0.85/1.0, both treatment arms present, a plausible
9.3% invalid-action rate -- and was still unusable. The collection loop had reused `seed=0`
for all 66 tasks, so every run drew the same random sequence and intervened at steps 78 and
99 and nowhere else: 2 distinct intervention steps instead of ~42. The untreated group was
then just the runs that finished before step 78, i.e. the fast wins, at 100% success against
27.9% treated. Nothing raised an error. Structural checks ask whether the rows are well
formed; a randomized design also needs to know whether the randomization varied.
"""

from __future__ import annotations

import collections
import json
import pathlib
import sys

sys.path.insert(0, "src")

from si.data.schema import OUTCOME_COLUMNS, TRACE_COLUMNS  # noqa: E402

FAILS: list[str] = []
WARNS: list[str] = []


def chk(cond: bool, msg: str) -> None:
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


def warn(cond: bool, msg: str) -> None:
    print(("  ok   " if cond else "  WARN ") + msg)
    if not cond:
        WARNS.append(msg)


def load(d: pathlib.Path):
    tr = [json.loads(line) for line in (d / "trace.jsonl").open()]
    out = [json.loads(line) for line in (d / "outcomes.jsonl").open()]
    return tr, out


def structural(tr, out, n_tasks: int) -> None:
    print("=== structure ===")
    bad_t = [i for i, r in enumerate(tr) if tuple(r) != TRACE_COLUMNS]
    bad_o = [i for i, r in enumerate(out) if tuple(r) != OUTCOME_COLUMNS]
    chk(not bad_t, f"all {len(tr)} trace rows match TRACE_COLUMNS (bad: {bad_t[:3]})")
    chk(not bad_o, f"all {len(out)} outcome rows match OUTCOME_COLUMNS (bad: {bad_o[:3]})")

    tids = [r["task_id"] for r in out]
    chk(len(set(tids)) == n_tasks, f"{n_tasks} distinct task_ids (got {len(set(tids))})")
    dups = [k for k, v in collections.Counter(tids).items() if v > 1]
    chk(not dups or len(set(tids)) == n_tasks, f"no unexpected duplicate task (dups: {dups[:3]})")
    chk(
        {r["task_id"] for r in tr} == {r["task_id"] for r in out},
        "trace and outcome task sets identical",
    )

    neg = [r for r in tr if (r.get("tokens_in") or 0) < 0 or (r.get("tokens_out") or 0) < 0]
    zero = [r for r in tr if (r.get("tokens_in") or 0) <= 0]
    chk(not neg, f"no negative token rows ({len(neg)})")
    chk(not zero, f"no zero/missing tokens_in rows ({len(zero)})")
    ti = sum(r["tokens_in"] for r in tr)
    to = sum(r["tokens_out"] for r in tr)
    print(f"         tokens in {ti:,} out {to:,} | cost ${(ti * 0.05 + to * 0.08) / 1e6:.4f}")

    nulls = [r for r in tr if r.get("proposed_action") is None]
    chk(
        all(not r["proposed_valid"] for r in nulls),
        "null proposed_action always has proposed_valid=False (unparseable-reply tier)",
    )
    chk(len(nulls) / len(tr) < 0.02, f"unparseable-reply rate {len(nulls) / len(tr):.2%} under 2%")
    rate = sum(1 for r in tr if not r["proposed_valid"]) / len(tr)
    chk(0.03 <= rate <= 0.30, f"invalid-action rate {rate:.1%} in 3-30%")
    chk(
        len({r["proposed_valid"] for r in tr}) == 2,
        "proposed_valid varies (always-True was the member-reported bug)",
    )

    steps = [r["steps_used"] for r in out]
    chk(all(s > 0 for s in steps), "every steps_used > 0")
    chk(max(steps) <= 300, f"no steps_used over 300 (max {max(steps)})")


def design_study_b(tr, out) -> None:
    print()
    print("=== design integrity (Study B) ===")
    probs = sorted({r["rand_prob"] for r in tr if r["rand_prob"] is not None})
    print(f"         distinct rand_prob: {probs}")
    chk(0.5 not in probs, "0.5 absent (0.5 = the conditional 1/len(arms) bug)")
    chk(
        any(abs(p - 0.05) < 1e-9 or abs(p - 0.075) < 1e-9 for p in probs),
        "a marginal p/len(arms) value present",
    )

    treated = [r for r in tr if r["arm"] != 0]
    chk(bool(treated), "at least one intervention happened")
    if not treated:
        return

    steps = collections.Counter(r["step"] for r in treated)
    distinct = len(steps)
    print(f"         treated rows {len(treated)} across {distinct} distinct steps")
    # THE CHECK THAT CAUGHT THE SEED COLLAPSE. 2 distinct steps = one shared RNG sequence.
    chk(
        distinct >= 20,
        f"intervention timing varies: {distinct} distinct steps (>=20; 2 = collapse)",
    )
    share = max(steps.values()) / sum(steps.values())
    chk(share < 0.25, f"no single step dominates (max share {share:.1%})")
    chk(any(s <= 40 for s in steps), "early interventions (step<=40) occur — H3 needs them")
    chk(any(s > 40 for s in steps), "late interventions (step>40) occur")

    arms = collections.Counter(r["arm"] for r in treated)
    print(f"         treated arm counts: {dict(arms)}")
    chk(len([a for a in arms if a != 0]) >= 2, "both treatment arms present")

    # --- the randomization itself, checked where a coin was ACTUALLY flipped ---------------
    # `rand_prob == 1.0` is not a coin toss. Once a run reaches the intervention `cap`,
    # `sample_intervention` must return `(T0_CONTINUE, 1.0)` by contract (study_b.py:77):
    # continuing is then certain. Those rows are correct data and must be EXCLUDED before
    # measuring the treatment rate -- including them diluted the observed rate to 2.9% on a
    # set whose real rate was 15.02%, and made correct data look broken.
    coin = [r for r in tr if r.get("decision_point") and (r["rand_prob"] or 0) < 1.0]
    if coin:
        n = len(coin)
        a = collections.Counter(r["arm"] for r in coin)
        treat_rate = sum(v for k, v in a.items() if k != 0) / n
        # Binomial SE around the preregistered p=0.15. A |z| over 3 means the coin is not the
        # coin the design specifies -- a real randomization fault, not sampling noise.
        se = (0.15 * 0.85 / n) ** 0.5
        z = (treat_rate - 0.15) / se if se else 0.0
        print(f"         genuine coin flips {n} | treated {treat_rate:.2%} | z={z:+.2f}")
        chk(abs(z) < 3.0, f"treatment rate {treat_rate:.2%} consistent with p=0.15 (z={z:+.2f})")

    # Every row must carry the probability of the arm it actually drew -- that is the IPW
    # weight. 0.85/0.075 when a coin was flipped, exactly 1.0 when the cap made T0 certain.
    wrong = [
        (r["arm"], r["rand_prob"])
        for r in tr
        if r.get("decision_point")
        and not (
            (r["arm"] == 0 and r["rand_prob"] in (0.85, 1.0))
            or (r["arm"] != 0 and abs(r["rand_prob"] - 0.075) < 1e-9)
        )
    ]
    chk(not wrong, f"every decision row carries its arm's marginal probability ({len(wrong)} bad)")

    # The schema invariant the analysis depends on, both directions.
    nulls = sum(1 for r in tr if r.get("decision_point") and r["rand_prob"] is None)
    extras = sum(1 for r in tr if not r.get("decision_point") and r["rand_prob"] is not None)
    chk(
        nulls == 0 and extras == 0,
        f"rand_prob set iff decision_point ({nulls} null, {extras} extra)",
    )

    # NOT CHECKED, deliberately: "untreated runs should not win 100%".
    # An earlier version of this script FAILED a valid set on that. It is the wrong contrast
    # for an MRT. With ~55 decision points per run at p=0.15, P(never treated) = 0.85**55
    # ~ 1e-4, so the only runs that escape treatment are ones that FINISH in a few steps --
    # measured on set 3: untreated median run length 10 steps and 100% success, versus treated
    # median 271. "Ever-treated vs never-treated" is length-biased by construction and no
    # sample size repairs it. An MRT is identified WITHIN a run at the decision point,
    # comparing arms drawn under known probabilities, which is what the checks above verify.
    # Flagging the between-run split as a defect tells a member to re-collect good data.


def design_study_a(tr, out) -> None:
    print()
    print("=== design integrity (Study A) ===")
    import re

    conts = [r for r in out if r.get("branch_id")]
    base = [r for r in out if not r.get("branch_id")]
    print(f"         baselines {len(base)} | continuations {len(conts)}")
    chk(bool(conts), "continuations present (not baseline-only data)")
    if not conts:
        return

    pts: collections.Counter = collections.Counter()
    for r in conts:
        m = re.search(r"-s(\d+)-", r["branch_id"])
        if m:
            pts[int(m.group(1))] += 1
    print(f"         distinct branch steps: {len(pts)}")
    chk(len(pts) >= 20, f"branch points vary: {len(pts)} distinct steps (>=20)")
    share = max(pts.values()) / sum(pts.values())
    warn(share < 0.25, f"no branch step dominates (max share {share:.1%})")

    arms = collections.Counter(r["arm"] for r in conts)
    print(f"         continuation arm counts: {dict(arms)}")
    chk(len(arms) == 3, f"all three arms present in continuations (got {sorted(arms)})")
    spread = max(arms.values()) - min(arms.values())
    chk(
        spread <= max(arms.values()) * 0.15,
        f"arms balanced within 15% (spread {spread} on max {max(arms.values())}) — "
        "a big imbalance means baselines leaked into arm 0",
    )

    # steps_used must be absolute (max step of the run), not per-branch length.
    by_run: dict[str, int] = {}
    for r in tr:
        by_run[r["run_id"]] = max(by_run.get(r["run_id"], 0), r["step"])
    mism = [
        r["run_id"] for r in out if r["run_id"] in by_run and r["steps_used"] != by_run[r["run_id"]]
    ]
    warn(
        len(mism) < len(out) * 0.05,
        f"steps_used matches max(step) per run for ~all rows ({len(mism)} mismatched)",
    )


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    study, d = sys.argv[1], pathlib.Path(sys.argv[2])
    n_tasks = int(sys.argv[3]) if len(sys.argv) > 3 else 66

    tr, out = load(d)
    print(f"validating {study} at {d}: {len(tr)} trace rows, {len(out)} outcome rows")
    print()
    structural(tr, out, n_tasks)
    if study == "study-b":
        design_study_b(tr, out)
    else:
        design_study_a(tr, out)

    print()
    print(f"FAILURES: {len(FAILS)}   WARNINGS: {len(WARNS)}")
    for f in FAILS:
        print("  FAIL", f)
    for w in WARNS:
        print("  WARN", w)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
