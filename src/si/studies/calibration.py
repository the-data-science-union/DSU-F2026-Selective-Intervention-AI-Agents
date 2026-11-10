"""Pick the task tier and step budget before either study collects data.

Why this module exists
----------------------
Intro week measured the random agent on `easy` tasks at `max_steps=30` and found a win rate of
**0.0 across every episode and every seed**. Notebook 03 found the same thing from the other
direction: the score moved in 1 of 20 episodes, so a "no progress for k steps" detector fired on
93% of all moves.

That is not a bug, it is an operating point we cannot use. If every run fails, then every arm's
success rate is 0, every treatment effect is exactly 0 by construction, and the study produces a
table of zeros without raising a single error. The same is true at the other extreme: if every
run succeeds, nothing can be rescued and effects are 0 again.

So a study is only measurable in a *window*. `configs/env/textworld.yaml` names it:

    target_baseline_success: [0.40, 0.70]

This module measures where the agent actually lands and says whether that window has been hit.
Run it before committing GPU hours, not after.

Measured on the random agent, 20 tasks per cell (2026-11-10, this machine)
--------------------------------------------------------------------------
    tier    budget   win_rate   usable?
    easy        30       0.00   no  - floor, zero variance
    easy       100       0.10   no  - too low
    easy       250       0.50   yes - but a real agent would saturate
    easy       300       0.65   marginal
    easy       400       0.70   no  - at the ceiling
    medium      30       0.00   no  - floor
    medium     200       0.05   no
    medium     300       0.15   yes for an LLM agent (see below)
    medium     400       0.20   yes for an LLM agent
    hard      any        0.00   no  - floor at every budget tried

Reading those numbers
---------------------
The random agent is the *floor*, not the subject. An LLM agent scores above it, so the tier to
pick is the one where the random agent is low but non-zero and the headroom above it is largest.
That is `medium` at 300-400 steps: the random floor is 0.15-0.20, which leaves room for an LLM
agent to land inside the 0.40-0.70 window.

`easy` is the trap. The random agent already wins 65% of the time at 300 steps, so a competent
agent saturates near 1.0 and no intervention can improve anything.

This is a prediction about the LLM agent, not a measurement of it. `calibrate` is what turns it
into a measurement, and it must be run on the real agent before either study starts.

Owner: the lead, with P2. Gate: Week 3 pilot.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# The window from `configs/env/textworld.yaml`. Outside it, a study cannot measure an effect.
TARGET_LOW = 0.40
TARGET_HIGH = 0.70

# What intro week measured on the random agent. Kept here so a pilot result can be compared
# against the floor rather than against nothing. (tier, budget) -> random-agent win rate.
RANDOM_AGENT_FLOOR: dict[tuple[str, int], float] = {
    ("easy", 30): 0.00,
    ("easy", 100): 0.10,
    ("easy", 150): 0.30,
    ("easy", 200): 0.40,
    ("easy", 250): 0.50,
    ("easy", 300): 0.65,
    ("easy", 400): 0.70,
    ("medium", 30): 0.00,
    ("medium", 100): 0.05,
    ("medium", 200): 0.05,
    ("medium", 250): 0.10,
    ("medium", 300): 0.15,
    ("medium", 400): 0.20,
    ("hard", 30): 0.00,
    ("hard", 100): 0.00,
    ("hard", 300): 0.00,
}

# Where to start the pilot, given the table above.
RECOMMENDED_TIER = "medium"
RECOMMENDED_BUDGET = 300


@dataclass(frozen=True)
class CalibrationResult:
    """What one (tier, budget) cell looked like when it was measured.

    Attributes:
        tier: the task tier, e.g. `"medium"`.
        budget: the `max_steps` cap used.
        n_episodes: how many episodes were run.
        success_rate: share of episodes with `won=True`.
        outcome_variance: variance of the success indicator. Zero means every episode
            agreed, which is the failure this module exists to catch.
        mean_steps_to_win: average steps for the episodes that won, or `None` if none did.
    """

    tier: str
    budget: int
    n_episodes: int
    success_rate: float
    outcome_variance: float
    mean_steps_to_win: float | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def in_target_window(self) -> bool:
        """True when the success rate sits inside the preregistered window."""
        return TARGET_LOW <= self.success_rate <= TARGET_HIGH

    @property
    def has_variance(self) -> bool:
        """True when the outcome is not constant.

        This is the check that the intro-week result would have failed. A study whose outcome
        never varies reports every effect as exactly zero and raises no error, so this is
        tested separately from the success rate rather than assumed to follow from it.
        """
        return self.outcome_variance > 0.0

    @property
    def usable(self) -> bool:
        """True when this cell can support a study: inside the window *and* varying."""
        return self.in_target_window and self.has_variance

    def verdict(self) -> str:
        """One line a human can act on."""
        if not self.has_variance:
            return (
                f"UNUSABLE: {self.tier}@{self.budget} has zero outcome variance "
                f"(every episode returned the same result). Every treatment effect would be "
                f"exactly 0 by construction. Change the tier or the budget."
            )
        if self.success_rate < TARGET_LOW:
            return (
                f"TOO HARD: {self.tier}@{self.budget} succeeds {self.success_rate:.0%} of the "
                f"time, below the {TARGET_LOW:.0%} floor. An intervention has almost nothing "
                f"to rescue. Raise the budget or drop a tier."
            )
        if self.success_rate > TARGET_HIGH:
            return (
                f"TOO EASY: {self.tier}@{self.budget} succeeds {self.success_rate:.0%} of the "
                f"time, above the {TARGET_HIGH:.0%} ceiling. An intervention has almost no "
                f"headroom to help. Lower the budget or raise a tier."
            )
        return (
            f"USABLE: {self.tier}@{self.budget} succeeds {self.success_rate:.0%} of the time, "
            f"inside the {TARGET_LOW:.0%}-{TARGET_HIGH:.0%} window, and the outcome varies. "
            f"Record this in the preregistration and freeze it."
        )


def summarize(
    tier: str,
    budget: int,
    outcomes: list[bool],
    steps_to_win: list[int] | None = None,
) -> CalibrationResult:
    """Turn a list of episode outcomes into a `CalibrationResult`.

    Args:
        tier: the tier the episodes were run on.
        budget: the `max_steps` cap used.
        outcomes: one `won` flag per episode.
        steps_to_win: steps used by the winning episodes, if known.

    Returns:
        The summary, with `usable` already computed.

    Raises:
        ValueError: if `outcomes` is empty, since a rate over zero episodes is meaningless.

    Example:
        >>> r = summarize("medium", 300, [True] * 5 + [False] * 5)
        >>> r.success_rate
        0.5
        >>> r.usable
        True
    """
    n = len(outcomes)
    if n == 0:
        raise ValueError("outcomes is empty: cannot compute a success rate over zero episodes")

    rate = sum(1 for o in outcomes if o) / n
    # Variance of a Bernoulli sample. Zero exactly when every episode agreed.
    variance = rate * (1.0 - rate)
    mean_win = (sum(steps_to_win) / len(steps_to_win)) if steps_to_win else None

    notes: list[str] = []
    floor = RANDOM_AGENT_FLOOR.get((tier, budget))
    if floor is not None:
        notes.append(f"random-agent floor at this cell: {floor:.0%}")
        if rate <= floor:
            notes.append(
                "WARNING: this agent did no better than the random agent. Check that the "
                "agent is actually being used before reading anything into the numbers."
            )

    return CalibrationResult(
        tier=tier,
        budget=budget,
        n_episodes=n,
        success_rate=rate,
        outcome_variance=variance,
        mean_steps_to_win=mean_win,
        notes=notes,
    )


def calibrate(
    tiers: list[str] | None = None,
    budgets: list[int] | None = None,
    n_episodes: int = 30,
    agent: str = "random",
    seed_start: int = 0,
) -> list[CalibrationResult]:
    """Measure the success rate for each (tier, budget) and say which cells are usable.

    This is the Week 3 pilot. Run it on the real agent before either study collects data; a
    30-episode pilot costs minutes, while a mis-set budget costs the whole collection.

    Args:
        tiers: tiers to try. Defaults to `["easy", "medium"]` (`hard` floors at 0 everywhere
            tried, so it is not worth the time until something else changes).
        budgets: `max_steps` values to try. Defaults to `[200, 300, 400]`.
        n_episodes: episodes per cell. 30 is enough to tell 0.15 from 0.50; it is not enough
            to pin a rate to within a few points, and it is not meant to.
        agent: which agent to measure, from `si.agent.registry`.
        seed_start: first seed, so a pilot can be repeated on fresh seeds.

    Returns:
        One `CalibrationResult` per cell, in the order measured.

    Raises:
        NotImplementedError: this is task P2. The contract above is fixed; the body is not
            written yet. See `guide/studies/calibration.md`.

    Owner: task P2 (the lead, with Pod A's and Pod B's infra members).
    """
    raise NotImplementedError(
        "P2: owned by the lead with P2. See guide/studies/calibration.md for the procedure. "
        "`summarize` is implemented and tested: build on it."
    )


def recommend(results: list[CalibrationResult]) -> CalibrationResult | None:
    """Pick the best usable cell from a pilot, or `None` if none worked.

    "Best" is the usable cell closest to the middle of the window, because the middle leaves
    the most room for an intervention to move the outcome in either direction.

    Args:
        results: what `calibrate` returned.

    Returns:
        The cell to preregister, or `None` when no cell was usable. `None` is a real answer:
        it means the environment needs changing before either study can run.

    Example:
        >>> a = summarize("medium", 300, [True] * 2 + [False] * 8)   # 0.20, too hard
        >>> b = summarize("medium", 400, [True] * 5 + [False] * 5)   # 0.50, dead centre
        >>> recommend([a, b]).budget
        400
    """
    usable = [r for r in results if r.usable]
    if not usable:
        return None
    midpoint = (TARGET_LOW + TARGET_HIGH) / 2
    return min(usable, key=lambda r: abs(r.success_rate - midpoint))
