"""Check a member's implementation against the reference, and say what is wrong.

The notebook calls these after a member writes one of the four pod functions. Each one runs
their version and the reference side by side over many seeds and reports the first real
difference in plain language.

Why compare behaviour rather than just assert properties: a property check ("returns a list of
length 2") passes plenty of wrong answers. The failures that matter here are statistical and
silent -- a branch rule that never picks late steps, a probability that does not match the draw
rate. Those produce a dataset in which the thing you wanted to measure is unmeasurable, and
nothing errors.

Each function returns a `Report`. `report.ok` is the pass/fail; printing the report gives the
member something they can act on.

Owner: the lead.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field

from si.agent.interventions import Intervention
from si.studies import _reference as ref

__all__ = [
    "Report",
    "check_assign_arms",
    "check_choose_branch_points",
    "check_is_decision_point",
    "check_sample_intervention",
]


@dataclass
class Report:
    """The result of checking one function."""

    name: str
    passed: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.failed

    def _check(self, condition: bool, passed: str, failed: str) -> None:
        (self.passed if condition else self.failed).append(passed if condition else failed)

    def __str__(self) -> str:
        head = f"{self.name}: {'PASS' if self.ok else 'NOT YET'}"
        lines = [head, "=" * len(head)]
        for p in self.passed:
            lines.append(f"  ok    {p}")
        for f in self.failed:
            lines.append(f"  FIX   {f}")
        for n in self.notes:
            lines.append(f"        {n}")
        if self.ok:
            lines.append("")
            lines.append("  Everything checks out. Move on to the next cell.")
        return "\n".join(lines)

    def __repr__(self) -> str:  # so a bare `report` in a cell prints usefully
        return str(self)


# --- A7 --------------------------------------------------------------------------------------


def check_choose_branch_points(fn, n_seeds: int = 200) -> Report:
    """Check a `choose_branch_points` implementation."""
    r = Report("choose_branch_points (A7)")

    try:
        probe = fn(40, 2, random.Random(0))
    except NotImplementedError:
        r.failed.append("not implemented yet -- write the function body first")
        return r
    except Exception as exc:  # noqa: BLE001 - surfacing the member's error is the point
        r.failed.append(f"raised {type(exc).__name__}: {exc}")
        return r

    # A body left as `...` or with no `return` yields None rather than raising, which is the
    # state the scaffold ships in. Without this the first check below does len(None) and the
    # member gets a TypeError from inside this file instead of being told what to do.
    if probe is None:
        r.failed.append(
            "returned None -- the body is still the `...` placeholder, or it is missing a "
            "`return`. It should return a list of step numbers."
        )
        return r

    runs = [(40, 2), (20, 2), (80, 2), (300, 2)]
    bad_count = bad_sorted = bad_dupes = bad_bounds = bad_split = 0

    for run_length, n in runs:
        for seed in range(n_seeds):
            pts = fn(run_length, n, random.Random(seed))
            if len(pts) != n:
                bad_count += 1
            if list(pts) != sorted(pts):
                bad_sorted += 1
            if len(set(pts)) != len(pts):
                bad_dupes += 1
            if any(not 0 < s < run_length - 1 for s in pts):
                bad_bounds += 1
            if len(pts) == 2:
                mid = run_length // 2
                if not (pts[0] < mid <= pts[1]):
                    bad_split += 1

    total = len(runs) * n_seeds
    r._check(
        bad_count == 0,
        f"returns the requested number of points ({total} cases)",
        f"returned the wrong number of points in {bad_count}/{total} cases",
    )
    r._check(bad_sorted == 0, "points come back sorted", "points are not sorted ascending")
    r._check(bad_dupes == 0, "points are distinct", "the same step was returned twice")
    r._check(
        bad_bounds == 0,
        "never picks step 0 or the final step",
        f"picked step 0 or the last step in {bad_bounds}/{total} cases -- nothing has "
        "happened at step 0, and there is no future left to change at the end",
    )
    r._check(
        bad_split == 0,
        "one point lands in each half of the run",
        f"the early/late split failed in {bad_split}/{total} cases. The design needs one "
        "point before the midpoint and one at or after it, or 'intervening late' is "
        "unmeasurable and no amount of collection fixes it",
    )

    # determinism and actual randomness
    same = fn(40, 2, random.Random(7)) == fn(40, 2, random.Random(7))
    r._check(
        same,
        "the same seed gives the same points",
        "the same seed gave different answers -- are you using the `rng` passed in, rather "
        "than `random.choice` or a fresh Random()?",
    )
    distinct = {tuple(fn(40, 2, random.Random(s))) for s in range(30)}
    r._check(
        len(distinct) > 1,
        "different seeds give different points",
        "every seed gave the same answer -- the choice is not actually random",
    )

    # short runs and refusals
    try:
        short = fn(3, 2, random.Random(0))
        r._check(
            len(short) <= 2 and all(0 < s < 2 for s in short),
            "a too-short run returns what it can, without inventing steps",
            f"a 3-step run returned {short}, which contains an ineligible step",
        )
    except Exception as exc:  # noqa: BLE001
        r.failed.append(f"a 3-step run raised {type(exc).__name__} instead of returning fewer")

    try:
        fn(40, -1, random.Random(0))
        r.failed.append("a negative n_points should raise ValueError, but returned normally")
    except ValueError:
        r.passed.append("refuses a negative n_points")
    except Exception as exc:  # noqa: BLE001
        r.failed.append(f"a negative n_points raised {type(exc).__name__}, expected ValueError")

    # distribution sanity, against the reference
    yours = Counter()
    theirs = Counter()
    for seed in range(n_seeds):
        yours.update(fn(40, 2, random.Random(seed)))
        theirs.update(ref.ref_choose_branch_points(40, 2, random.Random(seed)))
    r.notes.append(
        f"your points span steps {min(yours)}-{max(yours)}; "
        f"the reference spans {min(theirs)}-{max(theirs)}"
    )
    return r


# --- A8 --------------------------------------------------------------------------------------


def check_assign_arms(fn) -> Report:
    """Check an `assign_arms` implementation."""
    from si.studies.study_a import DEFAULT_ARMS

    r = Report("assign_arms (A8)")

    try:
        pairs = fn()
    except NotImplementedError:
        r.failed.append("not implemented yet -- write the function body first")
        return r
    except Exception as exc:  # noqa: BLE001
        r.failed.append(f"raised {type(exc).__name__}: {exc}")
        return r

    r._check(
        len(pairs) == len(DEFAULT_ARMS),
        f"one continuation per arm by default ({len(DEFAULT_ARMS)})",
        f"expected {len(DEFAULT_ARMS)} pairs by default, got {len(pairs)}",
    )
    r._check(
        {a for a, _ in pairs} == set(DEFAULT_ARMS),
        "every arm appears",
        f"missing arm(s): {set(DEFAULT_ARMS) - {a for a, _ in pairs}}",
    )

    many = fn(DEFAULT_ARMS, 8)
    r._check(
        len(many) == len(DEFAULT_ARMS) * 8,
        "n_seeds multiplies the continuations",
        f"expected {len(DEFAULT_ARMS) * 8} pairs with n_seeds=8, got {len(many)}",
    )
    per_arm = Counter(a for a, _ in many)
    r._check(
        set(per_arm.values()) == {8},
        "every arm gets the same number of seeds",
        f"arms got uneven seed counts: {dict(per_arm)}",
    )
    t0_seeds = [s for a, s in many if a == Intervention.T0_CONTINUE]
    r._check(
        len(set(t0_seeds)) == 8,
        "seeds differ within an arm",
        f"only {len(set(t0_seeds))} distinct seeds in 8 continuations -- identical seeds "
        "would be identical runs, which measures nothing",
    )

    # the pairing property, which is easy to miss
    by_arm = {}
    for a, s in many:
        by_arm.setdefault(a, []).append(s)
    paired = len({tuple(sorted(v)) for v in by_arm.values()}) == 1
    if paired:
        r.passed.append("the same seeds are used across arms (paired, which cuts variance)")
    else:
        r.notes.append(
            "your arms use different seeds from each other. That still works, but using the "
            "SAME seeds across arms pairs the comparison: seed k of T0 and seed k of T1 share "
            "the model's sampling noise, so a difference between them is the intervention "
            "rather than a different dice roll."
        )
    return r


# --- B7 --------------------------------------------------------------------------------------


def check_is_decision_point(fn) -> Report:
    """Check an `is_decision_point` implementation."""
    r = Report("is_decision_point (B7)")

    try:
        fn(3)
    except NotImplementedError:
        r.failed.append("not implemented yet -- write the function body first")
        return r
    except Exception as exc:  # noqa: BLE001
        r.failed.append(f"raised {type(exc).__name__}: {exc}")
        return r

    r._check(
        not any(fn(s, every=3, start=3) for s in range(3)),
        "nothing before the start step",
        "a step before `start` was reported as a decision point -- a run needs some history "
        "before 'is this going wrong?' is a meaningful question",
    )
    r._check(
        fn(3, every=3, start=3),
        "the start step itself is a decision point",
        "step == start should be a decision point; an off-by-one here shifts every "
        "intervention in the study by one step",
    )

    for every, start, expected in (
        (3, 3, [3, 6, 9, 12, 15, 18, 21, 24, 27, 30]),
        (5, 5, [5, 10, 15, 20]),
        (1, 1, list(range(1, 11))),
    ):
        hits = [s for s in range(max(expected) + 1) if fn(s, every=every, start=start)]
        r._check(
            hits == expected,
            f"spacing every={every} start={start} is correct",
            f"with every={every} start={start} expected {expected[:6]}..., got {hits[:6]}...",
        )

    mismatches = [
        s
        for s in range(200)
        if fn(s, every=3, start=3) != ref.ref_is_decision_point(s, every=3, start=3)
    ]
    r._check(
        not mismatches,
        "matches the reference over 200 steps",
        f"differs from the reference at steps {mismatches[:8]}",
    )
    return r


# --- B8 --------------------------------------------------------------------------------------


def check_sample_intervention(fn, n: int = 40_000) -> Report:
    """Check a `sample_intervention` implementation.

    This is the strict one. Study B's estimator reweights every row by the probability its arm
    was drawn with, so a probability that is merely close makes every effect estimate biased --
    with nothing downstream raising an error.
    """
    from si.studies.study_b import DEFAULT_ARMS, DEFAULT_CAP, DEFAULT_P

    r = Report("sample_intervention (B8)")

    try:
        arm, prob = fn(random.Random(0))
    except NotImplementedError:
        r.failed.append("not implemented yet -- write the function body first")
        return r
    except Exception as exc:  # noqa: BLE001
        r.failed.append(f"raised {type(exc).__name__}: {exc}")
        return r

    r._check(
        isinstance(prob, float) and 0.0 <= prob <= 1.0,
        "returns an arm and a probability in [0, 1]",
        f"the probability was {prob!r}, which is not a float in [0, 1]",
    )

    # the rate of intervening
    rng = random.Random(0)
    draws = [fn(rng, p=DEFAULT_P, n_so_far=0) for _ in range(n)]
    rate = sum(1 for a, _ in draws if a != Intervention.T0_CONTINUE) / n
    r._check(
        abs(rate - DEFAULT_P) < 0.01,
        f"intervenes at about p ({rate:.3f} vs {DEFAULT_P})",
        f"intervened {rate:.3f} of the time but p={DEFAULT_P}. The study's intervention rate "
        "would not be what the config says it is.",
    )

    # arm balance
    chosen = Counter(a for a, _ in draws if a != Intervention.T0_CONTINUE)
    if chosen:
        lo, hi = min(chosen.values()), max(chosen.values())
        r._check(
            set(chosen) == set(DEFAULT_ARMS) and hi / lo < 1.15,
            "arms are balanced when intervening",
            f"arms are not balanced: {dict(chosen)}",
        )

    # THE property: logged probability == observed rate, per arm
    seen: Counter = Counter()
    reported: dict = {}
    for a, pr in draws:
        seen[a] += 1
        reported[a] = pr

    worst = None
    for a, count in seen.items():
        observed = count / n
        gap = abs(observed - reported[a])
        if worst is None or gap > worst[1]:
            worst = (a, gap, reported[a], observed)
    if worst and worst[1] >= 0.01:
        a, gap, logged, observed = worst
        r.failed.append(
            f"{a.name}: you logged {logged:.4f} but it actually came up {observed:.4f} of "
            f"the time. The logged probability must be the MARGINAL probability of the arm "
            f"returned, not its probability given that an intervention happened. With p=0.15 "
            f"over two arms that is 0.85 / 0.075 / 0.075, not 0.85 / 0.5 / 0.5. This is the "
            f"single thing that makes Study B causal."
        )
    else:
        r.passed.append("the logged probability matches how often each arm is actually drawn")

    # the cap
    capped = [fn(random.Random(s), p=DEFAULT_P, n_so_far=DEFAULT_CAP) for s in range(200)]
    r._check(
        all(a == Intervention.T0_CONTINUE for a, _ in capped),
        "respects the cap",
        "intervened after the cap was reached",
    )
    r._check(
        all(pr == 1.0 for _, pr in capped),
        "at the cap, continuing is certain (probability 1.0)",
        "at the cap the probability should be exactly 1.0 -- continuing is no longer a coin "
        "toss, and a row where no other arm was possible must say so",
    )

    # degenerate p
    r._check(
        all(fn(random.Random(s), p=0.0)[0] == Intervention.T0_CONTINUE for s in range(100)),
        "p=0 never intervenes",
        "p=0 intervened at least once",
    )
    r._check(
        all(fn(random.Random(s), p=1.0)[0] != Intervention.T0_CONTINUE for s in range(100)),
        "p=1 always intervenes",
        "p=1 failed to intervene at least once",
    )

    # determinism and refusals
    r._check(
        [fn(random.Random(11), p=DEFAULT_P) for _ in range(5)]
        == [fn(random.Random(11), p=DEFAULT_P) for _ in range(5)],
        "the same seed gives the same sequence",
        "the same seed gave different answers -- use the `rng` passed in",
    )
    for bad in (-0.1, 1.1):
        try:
            fn(random.Random(0), p=bad)
            r.failed.append(f"p={bad} should raise ValueError, but returned normally")
        except ValueError:
            pass
        except Exception as exc:  # noqa: BLE001
            r.failed.append(f"p={bad} raised {type(exc).__name__}, expected ValueError")
    else:
        if not any("should raise ValueError" in f for f in r.failed):
            r.passed.append("refuses an impossible p")

    try:
        fn(random.Random(0), arms=())
        r.failed.append("an empty `arms` should raise ValueError")
    except ValueError:
        r.passed.append("refuses an empty arms tuple")
    except Exception as exc:  # noqa: BLE001
        r.failed.append(f"empty arms raised {type(exc).__name__}, expected ValueError")

    return r
