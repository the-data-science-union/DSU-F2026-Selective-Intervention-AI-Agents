"""Study A's pure functions.

These are the tests the pod fills in as it implements A7 and A8. Each one below is the property
that matters, written as a test that currently fails because the function raises
`NotImplementedError`. Delete the `xfail` marker as you implement each function.

Why test these so heavily when they are only a few lines: these functions decide *where* the
data comes from. A branch-point rule that quietly never picks late steps would produce a
dataset in which "intervening late" is unmeasurable, and nothing downstream would complain.
"""

import random

import pytest

from si.agent.interventions import Intervention
from si.studies.study_a import (
    DEFAULT_ARMS,
    assign_arms,
    choose_branch_points,
    token_budget,
)

pytestmark = pytest.mark.xfail(reason="A7/A8 not implemented yet", strict=False)


# --- A7: choose_branch_points -------------------------------------------------------------


def test_returns_the_requested_number_of_points():
    points = choose_branch_points(40, 2, random.Random(0))
    assert len(points) == 2


def test_points_are_distinct_and_sorted():
    points = choose_branch_points(40, 2, random.Random(0))
    assert len(set(points)) == len(points)
    assert points == sorted(points)


def test_never_picks_step_zero_or_the_last_step():
    for seed in range(50):
        for step in choose_branch_points(20, 2, random.Random(seed)):
            assert 0 < step < 19


def test_one_point_lands_early_and_one_late():
    """The design asks for an early and a late branch point, not two arbitrary ones."""
    run_length = 40
    midpoint = run_length // 2
    for seed in range(50):
        early, late = choose_branch_points(run_length, 2, random.Random(seed))
        assert early < midpoint <= late


def test_the_same_seed_gives_the_same_points():
    assert choose_branch_points(40, 2, random.Random(7)) == choose_branch_points(
        40, 2, random.Random(7)
    )


def test_different_seeds_eventually_give_different_points():
    seen = {tuple(choose_branch_points(40, 2, random.Random(s))) for s in range(30)}
    assert len(seen) > 1, "the choice is not actually random"


def test_a_run_too_short_for_the_request_returns_what_it_can():
    """A 3-step run cannot supply 2 branch points that are neither first nor last."""
    points = choose_branch_points(3, 2, random.Random(0))
    assert len(points) <= 2
    for step in points:
        assert 0 < step < 2


def test_a_negative_request_is_refused():
    with pytest.raises(ValueError):
        choose_branch_points(40, -1, random.Random(0))


# --- A8: assign_arms ----------------------------------------------------------------------


def test_one_continuation_per_arm_by_default():
    assert len(assign_arms()) == len(DEFAULT_ARMS)


def test_every_arm_appears():
    arms = {arm for arm, _ in assign_arms()}
    assert arms == set(DEFAULT_ARMS)


def test_several_seeds_give_several_continuations_per_arm():
    """The ground-truth subset runs 8 seeds per arm; that is what pins down the true effect."""
    pairs = assign_arms(DEFAULT_ARMS, n_seeds=8)
    assert len(pairs) == len(DEFAULT_ARMS) * 8
    for arm in DEFAULT_ARMS:
        assert sum(1 for a, _ in pairs if a == arm) == 8


def test_seeds_differ_within_an_arm():
    seeds = [s for a, s in assign_arms(DEFAULT_ARMS, n_seeds=8) if a == Intervention.T0_CONTINUE]
    assert len(set(seeds)) == 8, "8 identical seeds would be 8 identical runs"


# --- A8: token_budget ---------------------------------------------------------------------


def test_every_arm_gets_the_same_budget():
    """The fairness property: a measured effect must not be explained by extra tokens."""
    budget = token_budget(1000, DEFAULT_ARMS)
    assert isinstance(budget, int)
    assert budget > 0


def test_budget_scales_with_the_baseline():
    assert token_budget(2000, DEFAULT_ARMS) > token_budget(1000, DEFAULT_ARMS)
