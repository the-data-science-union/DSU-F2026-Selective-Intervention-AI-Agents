"""Specification for the stall detector (task S4).

Every test here is `xfail` because S4 is not implemented. They are the acceptance criteria,
written down before the code so the target cannot move afterwards.

The measurement these are built around comes from intro notebook 03: the score-only detector
fired on 93% of moves because the score moved in only 1 of 20 episodes. The replacement has to
be demonstrably more selective than that, and `test_fires_far_less_than_the_score_only_rule`
is the test that decides whether S4 is done.
"""

import pytest

from si.studies.stalls import (
    DEFAULT_WINDOW,
    compute_signals,
    firing_rate,
    is_stuck,
)

needs_s4 = pytest.mark.xfail(reason="S4: stall detector not implemented yet", strict=True)

# What notebook 03 measured, for comparison.
SCORE_ONLY_FIRING_RATE_K3 = 0.929
SCORE_MOVED_IN_EPISODES = 1
TOTAL_EPISODES = 20

# The acceptance band for the replacement.
MIN_ACCEPTABLE = 0.05
MAX_ACCEPTABLE = 0.40


def _steps(actions, scores=None, rooms=None):
    """Build a step history of the shape the runner produces."""
    scores = scores or [0.0] * len(actions)
    rooms = rooms or ["start"] * len(actions)
    return [
        {
            "step": i + 1,
            "action": a,
            "score": s,
            "room": r,
            "invalid": False,
            "admissible_commands": ["look", "go east", "inventory"],
        }
        for i, (a, s, r) in enumerate(zip(actions, scores, rooms, strict=True))
    ]


# --------------------------------------------------------------------------------------
# The headline acceptance test
# --------------------------------------------------------------------------------------


@needs_s4
def test_fires_far_less_than_the_score_only_rule():
    """The detector must be selective where the score-only rule was not.

    20 episodes of 30 steps with a flat score: the old rule fired on ~93% of these moves. The
    new one must fire on under 40%, or it carries no more information than the old one.
    """
    episodes = [
        _steps([f"action_{i % 7}" for i in range(30)], rooms=[f"room_{i % 3}" for i in range(30)])
        for _ in range(TOTAL_EPISODES)
    ]
    rate = firing_rate(episodes)

    assert rate < MAX_ACCEPTABLE, (
        f"fired on {rate:.1%} of moves; the score-only rule managed "
        f"{SCORE_ONLY_FIRING_RATE_K3:.1%} and was rejected for being unselective"
    )
    assert rate > MIN_ACCEPTABLE, (
        f"fired on {rate:.1%} of moves, too rarely to supply Study B with decision points"
    )


@needs_s4
def test_a_flat_score_alone_does_not_mean_stuck():
    """The central lesson of notebook 03.

    An agent exploring productively -- new rooms, varied actions -- has a flat score for most
    of a TextWorld run. If a flat score alone fires the detector, it fires on nearly everything.
    """
    exploring = _steps(
        ["look", "go east", "take key", "open box", "go north", "examine shelf"],
        rooms=["a", "b", "b", "b", "c", "c"],
    )
    assert is_stuck(exploring) is False


# --------------------------------------------------------------------------------------
# What should fire
# --------------------------------------------------------------------------------------


@needs_s4
def test_the_same_action_over_and_over_is_stuck():
    assert is_stuck(_steps(["look"] * 8)) is True


@needs_s4
def test_pacing_between_two_rooms_is_stuck():
    """Alternating movement with no other progress: the classic loop."""
    history = _steps(
        ["go east", "go west"] * 5,
        rooms=["a", "b", "a", "b", "a", "b", "a", "b", "a", "b"],
    )
    assert is_stuck(history) is True


@needs_s4
def test_a_short_history_is_never_stuck():
    """Below one window there is not enough evidence to call it."""
    assert is_stuck(_steps(["look"])) is False
    assert is_stuck(_steps(["look", "go east"])) is False


@needs_s4
def test_recent_progress_clears_the_flag():
    """A score that just rose means the agent is getting somewhere, whatever came before."""
    history = _steps(
        ["look"] * 6 + ["unlock box"],
        scores=[0.0] * 6 + [1.0],
    )
    assert is_stuck(history) is False


# --------------------------------------------------------------------------------------
# The signals
# --------------------------------------------------------------------------------------


@needs_s4
def test_signals_count_repeats_inside_the_window():
    signals = compute_signals(_steps(["look"] * 5 + ["go east"]), window=DEFAULT_WINDOW)
    assert signals.repeated_actions >= 4
    assert signals.unique_actions_in_window <= 2


@needs_s4
def test_signals_count_room_revisits():
    history = _steps(["go east", "go west"] * 3, rooms=["a", "b", "a", "b", "a", "b"])
    assert compute_signals(history).revisit_count >= 2


@needs_s4
def test_signals_track_steps_since_progress():
    history = _steps(["look"] * 5, scores=[1.0, 1.0, 1.0, 1.0, 1.0])
    assert compute_signals(history).steps_since_progress == 4


@needs_s4
def test_signals_are_all_available_without_a_model_call():
    """Every signal must be computable from the history alone.

    If a signal needed a model call it could not be evaluated at every step within budget,
    and Study B evaluates one at every decision point.
    """
    signals = compute_signals(_steps(["look", "go east", "look", "go west", "look"]))
    for name in (
        "steps_since_progress",
        "repeated_actions",
        "unique_actions_in_window",
        "revisit_count",
        "invalid_action_rate",
        "admissible_overlap",
    ):
        assert getattr(signals, name) is not None


# --------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------


@needs_s4
def test_an_empty_history_raises():
    with pytest.raises(ValueError):
        compute_signals([])


@needs_s4
def test_a_window_below_one_raises():
    with pytest.raises(ValueError):
        compute_signals(_steps(["look"] * 3), window=0)


@needs_s4
def test_firing_rate_rejects_an_empty_set():
    with pytest.raises(ValueError):
        firing_rate([])
