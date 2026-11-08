"""Study A: branching.

One task is run once as a baseline, two branch points are chosen (one early, one late), and
each branch point is continued under every intervention arm from the *exact* same state. Replay
makes the restore exact, so the only thing that differs between the arms is the intervention.

    task --> baseline run
              +- branch point (early) --> T0, T1, T2
              +- branch point (late)  --> T0, T1, T2

Owner: Pod A. The signatures below are the pod's API contract, agreed in the design doc
(`guide/studies/study-a.md` section 7) before the bodies were written; A8's caller can rely on
A7's signature even before A7 merges.

Everything here is pure: no environment, no model, no I/O. That is deliberate, so it can be
tested exhaustively with a seeded RNG and no GPU. The collection loop that *uses* these lives in
an experiment script under `pods/study-a/experiments/`.
"""

from __future__ import annotations

import random

from si.agent.interventions import Intervention

# The arms Study A compares. T3_RESTART is excluded until the Week 4 decision.
DEFAULT_ARMS: tuple[Intervention, ...] = (
    Intervention.T0_CONTINUE,
    Intervention.T1_REFLECT,
    Intervention.T2_ROLLBACK,
)


def choose_branch_points(run_length: int, n_points: int, rng: random.Random) -> list[int]:
    """Pick the steps of a baseline run to branch from.

    One point comes from the early half of the run and one from the late half, so the data
    covers both "intervened early" and "intervened late". Step 0 is excluded (nothing has
    happened yet) and so is the final step (there is no future left to change).

    Args:
        run_length: how many steps the baseline run lasted.
        n_points: how many branch points to return.
        rng: a seeded `random.Random`, so a given seed always gives the same points.

    Returns:
        `n_points` distinct step indices, sorted ascending. Returns fewer than `n_points` only
        when the run is too short to supply that many eligible steps.

    Raises:
        ValueError: if `n_points` is negative.

    Owner: task A7.
    """
    raise NotImplementedError("A7: owned by Pod A. See guide/studies/study-a.md section 7.")


def assign_arms(
    arms: tuple[Intervention, ...] = DEFAULT_ARMS, n_seeds: int = 1
) -> list[tuple[Intervention, int]]:
    """List the continuations to run from one branch point.

    Study A uses one seed per arm; the ground-truth subset uses several (8), which is what pins
    down each state's true effect closely enough to score an estimator against it.

    Args:
        arms: the intervention arms to compare.
        n_seeds: how many seeds per arm.

    Returns:
        One `(arm, seed)` pair per continuation, so `len(arms) * n_seeds` pairs.

    Owner: task A8.
    """
    raise NotImplementedError("A8: owned by Pod A. See guide/studies/study-a.md section 7.")


def token_budget(baseline_tokens: int, arms: tuple[Intervention, ...] = DEFAULT_ARMS) -> int:
    """The per-arm token budget, equal across arms.

    This is a fairness requirement, not an optimisation. T1 spends tokens on a reflect message
    and T2 spends them re-running steps after a rollback, so without an equal budget a measured
    "effect" could just be the extra tokens one arm was handed. Keeping the budget equal means a
    difference in success is attributable to the intervention.

    Args:
        baseline_tokens: tokens the baseline run used from the branch point onward.
        arms: the arms being compared.

    Returns:
        The token budget each arm gets.

    Owner: task A8.
    """
    raise NotImplementedError("A8: owned by Pod A. See guide/studies/study-a.md section 7.")
