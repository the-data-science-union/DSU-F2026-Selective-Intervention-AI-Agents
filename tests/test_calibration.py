"""Tests for the pre-flight calibration gate.

`summarize` and `recommend` are implemented, so they are tested for real. `calibrate` and the
stall detector are task contracts, so their tests are `xfail` and serve as the specification:
they describe what the finished code must do, and they start passing when it does.

The test that matters most is `test_the_intro_week_result_is_rejected`. Intro week measured a
0.0 success rate across every episode and every seed, and nothing in the codebase objected.
This is the tripwire that makes that impossible to repeat silently.
"""

import pytest

from si.studies.calibration import (
    RANDOM_AGENT_FLOOR,
    RECOMMENDED_BUDGET,
    RECOMMENDED_TIER,
    TARGET_HIGH,
    TARGET_LOW,
    calibrate,
    recommend,
    summarize,
)

needs_p2 = pytest.mark.xfail(reason="P2: calibrate() not implemented yet", strict=True)


# --------------------------------------------------------------------------------------
# The zero-variance tripwire. This is the whole point of the module.
# --------------------------------------------------------------------------------------


def test_the_intro_week_result_is_rejected():
    """30 episodes, all lost -- exactly what intro week measured -- must be unusable.

    If this ever passes as usable, a full collection can return a table of zeros without
    raising an error.
    """
    result = summarize("easy", 30, [False] * 30)

    assert result.success_rate == 0.0
    assert result.outcome_variance == 0.0
    assert not result.has_variance
    assert not result.usable
    assert "UNUSABLE" in result.verdict()


def test_an_all_wins_cell_is_also_rejected():
    """The ceiling is as unusable as the floor: nothing left to rescue."""
    result = summarize("easy", 400, [True] * 30)

    assert result.success_rate == 1.0
    assert not result.has_variance
    assert not result.usable


def test_zero_variance_is_checked_separately_from_the_success_rate():
    """A cell can be inside the window only if it varies; the two checks are independent.

    Guards against a future refactor that infers variance from the rate, or vice versa.
    """
    floor = summarize("easy", 30, [False] * 20)
    assert not floor.in_target_window
    assert not floor.has_variance

    middle = summarize("medium", 300, [True] * 10 + [False] * 10)
    assert middle.in_target_window
    assert middle.has_variance


# --------------------------------------------------------------------------------------
# The target window
# --------------------------------------------------------------------------------------


def test_the_window_matches_the_env_config():
    """The window must be the one preregistered in configs/env/textworld.yaml."""
    assert (TARGET_LOW, TARGET_HIGH) == (0.40, 0.70)


@pytest.mark.parametrize(
    "n_wins,n_total,expected",
    [
        (0, 20, False),  # floor
        (4, 20, False),  # 0.20, too hard
        (8, 20, True),  # 0.40, lower edge
        (11, 20, True),  # 0.55, centre
        (14, 20, True),  # 0.70, upper edge
        (16, 20, False),  # 0.80, too easy
        (20, 20, False),  # ceiling
    ],
)
def test_window_boundaries_are_inclusive(n_wins, n_total, expected):
    """0.40 and 0.70 are inside the window, not just near it."""
    outcomes = [True] * n_wins + [False] * (n_total - n_wins)
    assert summarize("medium", 300, outcomes).usable is expected


def test_verdict_says_which_direction_to_move():
    """A verdict a member cannot act on is not worth printing."""
    assert "TOO HARD" in summarize("medium", 200, [True] * 2 + [False] * 18).verdict()
    assert "TOO EASY" in summarize("easy", 400, [True] * 18 + [False] * 2).verdict()
    assert "USABLE" in summarize("medium", 300, [True] * 10 + [False] * 10).verdict()


# --------------------------------------------------------------------------------------
# Comparison against the random-agent floor
# --------------------------------------------------------------------------------------


def test_an_agent_at_the_random_floor_is_flagged():
    """Matching the random agent usually means the agent was never wired in.

    This catches a mis-set `agent=` long before the numbers get interpreted.
    """
    # The floor at medium@300 is 0.15; this agent scored the same.
    result = summarize("medium", 300, [True] * 3 + [False] * 17)
    assert any("no better than the random agent" in n for n in result.notes)


def test_the_floor_table_records_the_measured_zeros():
    """The cells intro week actually measured at zero are on record."""
    assert RANDOM_AGENT_FLOOR[("easy", 30)] == 0.00
    assert RANDOM_AGENT_FLOOR[("hard", 300)] == 0.00
    # And the recommended starting point is low but non-zero: room above, not a floor.
    floor = RANDOM_AGENT_FLOOR[(RECOMMENDED_TIER, RECOMMENDED_BUDGET)]
    assert 0.0 < floor < TARGET_LOW


def test_the_recommended_cell_is_not_easy():
    """easy@300 already wins 65% with a random agent, so a real agent saturates."""
    assert RECOMMENDED_TIER == "medium"
    assert RANDOM_AGENT_FLOOR[("easy", 300)] > TARGET_HIGH * 0.9


# --------------------------------------------------------------------------------------
# Choosing a cell
# --------------------------------------------------------------------------------------


def test_recommend_picks_the_cell_nearest_the_middle():
    """The middle of the window leaves the most headroom in both directions."""
    edge = summarize("medium", 300, [True] * 8 + [False] * 12)  # 0.40
    centre = summarize("medium", 400, [True] * 11 + [False] * 9)  # 0.55
    assert recommend([edge, centre]).budget == 400


def test_recommend_returns_none_when_nothing_is_usable():
    """None is a real answer: the environment has to change before a study can run."""
    assert recommend([summarize("easy", 30, [False] * 20)]) is None
    assert recommend([]) is None


def test_recommend_ignores_unusable_cells():
    """A zero-variance cell must never be recommended, whatever else is present."""
    dead = summarize("hard", 300, [False] * 20)
    good = summarize("medium", 400, [True] * 10 + [False] * 10)
    assert recommend([dead, good]) is good


# --------------------------------------------------------------------------------------
# Input validation
# --------------------------------------------------------------------------------------


def test_an_empty_pilot_is_an_error_not_a_zero():
    """A rate over zero episodes must raise, not quietly report 0.0 and look like a floor."""
    with pytest.raises(ValueError, match="empty"):
        summarize("medium", 300, [])


def test_mean_steps_to_win_is_none_when_nothing_won():
    result = summarize("easy", 30, [False] * 10)
    assert result.mean_steps_to_win is None


def test_mean_steps_to_win_averages_the_winners():
    result = summarize("medium", 300, [True, True, False], steps_to_win=[100, 200])
    assert result.mean_steps_to_win == 150.0


# --------------------------------------------------------------------------------------
# The P2 contract
# --------------------------------------------------------------------------------------


@needs_p2
def test_calibrate_returns_one_result_per_cell():
    results = calibrate(tiers=["medium"], budgets=[300, 400], n_episodes=5)
    assert len(results) == 2
    assert {r.budget for r in results} == {300, 400}


@needs_p2
def test_calibrate_reports_variance_for_every_cell():
    """Every cell must carry the variance check, not only the ones that look fine."""
    for r in calibrate(tiers=["medium"], budgets=[300], n_episodes=5):
        assert r.outcome_variance >= 0.0
        assert r.n_episodes == 5


# --------------------------------------------------------------------------------------
# The `pilot` entrypoint, which wires the gate into `make run`
# --------------------------------------------------------------------------------------


def test_the_pilot_entrypoint_is_registered():
    """configs/experiment/lead/pilot.yaml names `pilot`, so it must resolve.

    Regression test: the config was written before the entrypoint existed, which would have
    made `make run EXP=lead/pilot` fail at the point someone needed it most.
    """
    from si.runner.registry import list_builtins, resolve_entrypoint

    assert "pilot" in list_builtins()
    assert callable(resolve_entrypoint("pilot"))


def test_the_pilot_config_points_at_the_recommended_cell():
    """The shipped config must not default to the operating point intro week proved unusable."""
    import yaml

    from si.paths import repo_root

    cfg = yaml.safe_load((repo_root() / "configs/experiment/lead/pilot.yaml").read_text())
    assert cfg["max_steps"] > 30, "the intro-week budget floors at 0.0; do not ship it"
    assert cfg["env"]["level"] == RECOMMENDED_TIER
    assert cfg["max_steps"] == RECOMMENDED_BUDGET
