"""The validators have to accept a correct implementation and reject a wrong one.

A checker that passes regardless is worse than none: the member believes they are done and the
error reaches the dataset. So each test below hands the checker a deliberately broken function
and asserts it is caught, then hands it the reference and asserts it passes.

The wrong implementations here are the realistic mistakes, not absurd ones -- uniform sampling
instead of one-per-half, an off-by-one on the start step, and the conditional-probability error
in `sample_intervention` that would silently bias every Study B estimate.
"""

from __future__ import annotations

import random

from si.agent.interventions import Intervention
from si.studies import _reference as ref
from si.studies.validate import (
    check_assign_arms,
    check_choose_branch_points,
    check_is_decision_point,
    check_sample_intervention,
)

# --- the reference must pass everything ----------------------------------------------------


def test_reference_branch_points_passes():
    assert check_choose_branch_points(ref.ref_choose_branch_points, n_seeds=40).ok


def test_reference_assign_arms_passes():
    assert check_assign_arms(ref.ref_assign_arms).ok


def test_reference_decision_point_passes():
    assert check_is_decision_point(ref.ref_is_decision_point).ok


def test_reference_sample_intervention_passes():
    assert check_sample_intervention(ref.ref_sample_intervention, n=8000).ok


# --- realistic wrong implementations must be caught ----------------------------------------


def test_unimplemented_is_reported_not_crashed():
    """A member runs the checker before writing anything. It should say so, not traceback."""

    def not_written(*a, **k):
        raise NotImplementedError("A7: owned by Pod A.")

    report = check_choose_branch_points(not_written)
    assert not report.ok
    assert any("not implemented" in f for f in report.failed)


def test_uniform_sampling_fails_the_early_late_split():
    """The natural mistake: sample anywhere in the run, losing the one-per-half guarantee."""

    def uniform(run_length, n_points, rng):
        if n_points < 0:
            raise ValueError("negative")
        pool = range(1, max(run_length - 1, 1))
        return sorted(rng.sample(list(pool), min(n_points, len(pool))))

    report = check_choose_branch_points(uniform, n_seeds=40)
    assert not report.ok
    assert any("early/late split" in f for f in report.failed)


def test_picking_the_last_step_is_caught():
    def off_by_one(run_length, n_points, rng):
        if n_points < 0:
            raise ValueError("negative")
        return sorted(rng.sample(range(1, run_length), min(n_points, run_length - 1)))

    report = check_choose_branch_points(off_by_one, n_seeds=20)
    assert not report.ok


def test_a_non_random_rule_is_caught():
    """Always returning the same points would silently collapse the design's coverage."""

    def fixed(run_length, n_points, rng):
        if n_points < 0:
            raise ValueError("negative")
        return [run_length // 4, 3 * run_length // 4][:n_points]

    report = check_choose_branch_points(fixed, n_seeds=20)
    assert not report.ok
    assert any("not actually random" in f for f in report.failed)


def test_decision_point_off_by_one_is_caught():
    """`step > start` instead of `step >= start` shifts every intervention by one step."""

    def off_by_one(step, every=3, start=3):
        return step > start and (step - start) % every == 0

    report = check_is_decision_point(off_by_one)
    assert not report.ok
    assert any("start" in f for f in report.failed)


def test_conditional_probability_is_caught():
    """THE error. 0.5 is T1's share of interventions, not its probability at a decision point.

    Every treated row would be reweighted by the wrong factor, biasing every estimate, and
    nothing downstream would raise.
    """
    from si.studies.study_b import DEFAULT_ARMS

    def conditional(rng, p=0.15, arms=None, n_so_far=0, cap=2):
        arms = DEFAULT_ARMS if arms is None else arms
        if not 0.0 <= p <= 1.0:
            raise ValueError("p")
        if not arms:
            raise ValueError("arms")
        if n_so_far >= cap:
            return Intervention.T0_CONTINUE, 1.0
        if rng.random() >= p:
            return Intervention.T0_CONTINUE, 1.0 - p
        return rng.choice(list(arms)), 1.0 / len(arms)  # conditional, not marginal

    report = check_sample_intervention(conditional, n=8000)
    assert not report.ok
    assert any("MARGINAL" in f for f in report.failed)


def test_ignoring_the_cap_is_caught():
    from si.studies.study_b import DEFAULT_ARMS

    def no_cap(rng, p=0.15, arms=None, n_so_far=0, cap=2):
        arms = DEFAULT_ARMS if arms is None else arms
        if not 0.0 <= p <= 1.0:
            raise ValueError("p")
        if not arms:
            raise ValueError("arms")
        if rng.random() >= p:
            return Intervention.T0_CONTINUE, 1.0 - p
        return rng.choice(list(arms)), p / len(arms)

    report = check_sample_intervention(no_cap, n=4000)
    assert not report.ok
    assert any("cap" in f for f in report.failed)


def test_wrong_intervention_rate_is_caught():
    from si.studies.study_b import DEFAULT_ARMS

    def too_often(rng, p=0.15, arms=None, n_so_far=0, cap=2):
        arms = DEFAULT_ARMS if arms is None else arms
        if not 0.0 <= p <= 1.0:
            raise ValueError("p")
        if not arms:
            raise ValueError("arms")
        if n_so_far >= cap:
            return Intervention.T0_CONTINUE, 1.0
        if rng.random() >= p * 2:  # intervenes twice as often as asked
            return Intervention.T0_CONTINUE, 1.0 - p
        return rng.choice(list(arms)), p / len(arms)

    report = check_sample_intervention(too_often, n=8000)
    assert not report.ok


def test_unpaired_seeds_are_noted_not_failed():
    """Independent seeds per arm still works; it just wastes variance reduction."""

    def unpaired(arms=None, n_seeds=1):
        from si.studies.study_a import DEFAULT_ARMS

        arms = DEFAULT_ARMS if arms is None else arms
        out = []
        for i, arm in enumerate(arms):
            out.extend((arm, 1000 * i + s) for s in range(n_seeds))
        return out

    report = check_assign_arms(unpaired)
    assert report.ok, "unpaired seeds are suboptimal, not wrong"
    assert any("SAME seeds" in n for n in report.notes)


# --- the report itself ----------------------------------------------------------------------


def test_report_prints_something_actionable():
    def broken(run_length, n_points, rng):
        return [1, 2]

    text = str(check_choose_branch_points(broken, n_seeds=10))
    assert "NOT YET" in text
    assert "FIX" in text


def test_a_passing_report_says_so():
    text = str(check_is_decision_point(ref.ref_is_decision_point))
    assert "PASS" in text
    assert "Move on" in text


def test_checker_survives_a_function_that_raises():
    def explodes(*a, **k):
        raise RuntimeError("boom")

    report = check_choose_branch_points(explodes)
    assert not report.ok
    assert any("RuntimeError" in f for f in report.failed)


def test_reference_rng_is_respected():
    """Same seed, same answer -- or podmates cannot reproduce each other's runs."""
    a = ref.ref_choose_branch_points(40, 2, random.Random(3))
    b = ref.ref_choose_branch_points(40, 2, random.Random(3))
    assert a == b
