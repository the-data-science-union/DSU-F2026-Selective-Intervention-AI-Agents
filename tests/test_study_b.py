"""Study B's pure functions.

These are the tests the pod fills in as it implements B7 and B8. Each one below is the property
that matters, written as a test that currently fails because the function raises
`NotImplementedError`. Delete the `xfail` marker as you implement each function.

The `sample_intervention` tests are deliberately strict. Study B's analysis reweights every row
by the probability its arm was drawn with, so a probability that is merely *close* makes the
whole study non-causal — and nothing downstream would raise an error, the numbers would just be
wrong. Hence `test_logged_probability_matches_the_actual_draw_rate`, which is the one that
matters most.
"""

import random
from collections import Counter

import pytest

from si.agent.interventions import Intervention
from si.studies.study_b import (
    DEFAULT_ARMS,
    DEFAULT_CAP,
    DEFAULT_P,
    is_decision_point,
    sample_intervention,
)

pytestmark = pytest.mark.xfail(reason="B7/B8 not implemented yet", strict=False)


# --- B7: is_decision_point ----------------------------------------------------------------


def test_nothing_before_the_start_step():
    for step in range(3):
        assert not is_decision_point(step, every=3, start=3)


def test_the_start_step_itself_is_a_decision_point():
    assert is_decision_point(3, every=3, start=3)


def test_spacing_is_respected():
    hits = [s for s in range(31) if is_decision_point(s, every=3, start=3)]
    assert hits == [3, 6, 9, 12, 15, 18, 21, 24, 27, 30]


def test_spacing_is_configurable():
    hits = [s for s in range(21) if is_decision_point(s, every=5, start=5)]
    assert hits == [5, 10, 15, 20]


# --- B8: sample_intervention --------------------------------------------------------------


def test_returns_an_arm_and_a_probability():
    arm, prob = sample_intervention(random.Random(0))
    assert isinstance(prob, float)
    assert 0.0 <= prob <= 1.0


def test_intervention_rate_is_close_to_p():
    rng = random.Random(0)
    draws = [sample_intervention(rng, p=DEFAULT_P, n_so_far=0)[0] for _ in range(20_000)]
    rate = sum(1 for a in draws if a != Intervention.T0_CONTINUE) / len(draws)
    assert abs(rate - DEFAULT_P) < 0.01


def test_arms_are_roughly_equally_likely_when_intervening():
    rng = random.Random(0)
    chosen = [
        a
        for a, _ in (sample_intervention(rng, p=DEFAULT_P, n_so_far=0) for _ in range(20_000))
        if a != Intervention.T0_CONTINUE
    ]
    counts = Counter(chosen)
    assert set(counts) == set(DEFAULT_ARMS)
    lo, hi = min(counts.values()), max(counts.values())
    assert hi / lo < 1.15, f"arms are not balanced: {counts}"


def test_logged_probability_matches_the_actual_draw_rate():
    """The property the whole analysis rests on.

    Group many draws by the arm returned, and check that the probability reported alongside
    each arm equals how often that arm actually came up. If these disagree, the reweighting is
    wrong and every Study B effect estimate is biased.
    """
    rng = random.Random(0)
    n = 40_000
    seen: Counter[Intervention] = Counter()
    reported: dict[Intervention, float] = {}
    for _ in range(n):
        arm, prob = sample_intervention(rng, p=DEFAULT_P, n_so_far=0)
        seen[arm] += 1
        reported[arm] = prob

    for arm, count in seen.items():
        observed = count / n
        assert abs(observed - reported[arm]) < 0.01, (
            f"{arm.name}: logged {reported[arm]}, actually drawn {observed:.4f}"
        )


def test_the_cap_is_respected():
    rng = random.Random(0)
    for _ in range(500):
        arm, _ = sample_intervention(rng, p=DEFAULT_P, n_so_far=DEFAULT_CAP)
        assert arm == Intervention.T0_CONTINUE


def test_at_the_cap_continuing_is_certain():
    """Once the cap is reached, continuing is not a coin toss, so the probability must be 1.0."""
    arm, prob = sample_intervention(random.Random(0), n_so_far=DEFAULT_CAP)
    assert arm == Intervention.T0_CONTINUE
    assert prob == 1.0


def test_p_of_zero_never_intervenes():
    rng = random.Random(0)
    for _ in range(200):
        arm, prob = sample_intervention(rng, p=0.0)
        assert arm == Intervention.T0_CONTINUE
        assert prob == 1.0


def test_p_of_one_always_intervenes():
    rng = random.Random(0)
    for _ in range(200):
        arm, _ = sample_intervention(rng, p=1.0)
        assert arm != Intervention.T0_CONTINUE


def test_the_same_seed_gives_the_same_sequence():
    a = [sample_intervention(random.Random(11), p=DEFAULT_P) for _ in range(5)]
    b = [sample_intervention(random.Random(11), p=DEFAULT_P) for _ in range(5)]
    assert a == b


@pytest.mark.parametrize("bad_p", [-0.1, 1.1])
def test_an_impossible_probability_is_refused(bad_p):
    with pytest.raises(ValueError):
        sample_intervention(random.Random(0), p=bad_p)


def test_no_arms_is_refused():
    with pytest.raises(ValueError):
        sample_intervention(random.Random(0), arms=())
