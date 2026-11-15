"""Reference implementations of the four pod functions. **This is the answer key.**

If you are a member working through your collection notebook: the exercise is to write these
yourself. Reading this first replaces about an hour of the most useful thinking in the project,
and the notebook's checks compare your version against this one anyway, so you lose the
feedback without gaining anything.

Try first. If you are genuinely stuck after a real attempt, ask in the pod channel — and if
that does not unblock you, the lead will point you here. Copying it after a real attempt is
fine; copying it instead of one is not.

**Why this file exists at all.** The notebook needs something to validate against. A check that
only tests "did you return a list of the right length" passes plenty of wrong answers. Checking
your function's *behaviour* against a known-correct one, over many seeds, catches the mistakes
that matter: a rule that never picks late steps, a probability that does not match the draw
rate. Neither of those raises an error on its own, and both quietly ruin a study.

The leading underscore means this is private: nothing in `src/` imports it except the
validation helper, and nothing in a collection run depends on it.

Owner: the lead.
"""

from __future__ import annotations

import random

from si.agent.interventions import Intervention

__all__ = [
    "ref_assign_arms",
    "ref_choose_branch_points",
    "ref_is_decision_point",
    "ref_sample_intervention",
    "ref_token_budget",
]

HEADROOM = 0.30


# --- A7 --------------------------------------------------------------------------------------


def ref_choose_branch_points(run_length: int, n_points: int, rng: random.Random) -> list[int]:
    """Pick the steps to branch from: one early, one late, uniform within each half.

    Three alternatives were weighed. Placing the late point at a detected stall is circular --
    it selects branch points using the very signal H3 exists to test, and it would inherit any
    bug in the stall detector. Fixed fractions (25% / 75%) give no positional variation, so
    "does intervening later help more?" could only ever be answered at two points. Uniform
    within each half covers both regions evenly and leaves the step position in the data, so H3
    can be tested against a measured step rather than a label.
    """
    if n_points < 0:
        raise ValueError(f"n_points cannot be negative, got {n_points}")
    if n_points == 0:
        return []

    # Step 0 is excluded (nothing has happened yet) and so is the last step (no future left
    # to change). Both would produce a branch that cannot differ from its baseline.
    eligible = [s for s in range(1, max(run_length - 1, 1))]
    if not eligible:
        return []

    midpoint = run_length // 2
    halves = [
        [s for s in eligible if s < midpoint],
        [s for s in eligible if s >= midpoint],
    ]

    picks: list[int] = []
    for i in range(n_points):
        preferred, other = halves[i % 2], halves[(i + 1) % 2]
        pool = [s for s in preferred if s not in picks] or [s for s in other if s not in picks]
        if not pool:
            break  # run too short to supply this many distinct eligible steps
        picks.append(rng.choice(pool))

    return sorted(picks)


# --- A8 --------------------------------------------------------------------------------------


def ref_assign_arms(
    arms: tuple[Intervention, ...] | None = None, n_seeds: int = 1
) -> list[tuple[Intervention, int]]:
    """One `(arm, seed)` pair per continuation.

    Seeds run 0..n_seeds-1 and are **the same across arms** on purpose. Seed k of T0 and seed k
    of T1 then share the model's sampling randomness, so a difference between them is the
    intervention rather than a different dice roll. Independent seeds per arm would throw that
    variance reduction away for nothing.
    """
    from si.studies.study_a import DEFAULT_ARMS

    arms = DEFAULT_ARMS if arms is None else arms
    if not arms:
        raise ValueError("arms cannot be empty: there would be nothing to compare")
    if n_seeds < 1:
        raise ValueError(f"n_seeds must be at least 1, got {n_seeds}")

    return [(arm, seed) for arm in arms for seed in range(n_seeds)]


def ref_token_budget(baseline_tokens: int, arms: tuple[Intervention, ...] | None = None) -> int:
    """The same budget for every arm, baseline plus a fixed allowance.

    The allowance exists because the costly arms need it -- T1 adds the reflect message, T2
    re-runs the rolled-back steps. Granting it only to those arms would make a measured effect
    indistinguishable from the extra tokens they were handed, which is exactly what H4 ("beats
    the baselines at a matched token budget") forbids. So every arm gets it, including T0,
    which simply will not use it.
    """
    from si.studies.study_a import DEFAULT_ARMS

    arms = DEFAULT_ARMS if arms is None else arms
    if baseline_tokens < 0:
        raise ValueError(f"baseline_tokens cannot be negative, got {baseline_tokens}")
    if not arms:
        raise ValueError("arms cannot be empty")

    return max(int(baseline_tokens * (1.0 + HEADROOM)), 1)


# --- B7 --------------------------------------------------------------------------------------


def ref_is_decision_point(step: int, every: int = 3, start: int = 3) -> bool:
    """Whether the supervisor may act at this step.

    Spaced rather than every step for two reasons: an intervention needs a few steps to show
    an effect, and back-to-back interventions make it impossible to attribute a change to
    either one.
    """
    if every < 1:
        raise ValueError(f"every must be at least 1, got {every}")
    if step < start:
        return False
    return (step - start) % every == 0


# --- B8 --------------------------------------------------------------------------------------


def ref_sample_intervention(
    rng: random.Random,
    p: float = 0.15,
    arms: tuple[Intervention, ...] | None = None,
    n_so_far: int = 0,
    cap: int = 2,
) -> tuple[Intervention, float]:
    """Draw an arm, and return it with **the probability it was drawn with**.

    The probability is the whole study. Study B never rewinds, so it cannot compare arms from
    an identical state the way Study A does; what makes it causal is that the estimator can
    reweight each row by how likely its arm was. A probability that is merely close makes every
    estimate biased, and nothing downstream raises an error.

    The subtlety worth stating: it is the **marginal** probability of the arm returned, not a
    conditional one. With p=0.15 over two arms:

        T0  ->  0.85          (did not intervene)
        T1  ->  0.075         (intervened AND picked T1)
        T2  ->  0.075

    Returning 0.5 for T1 -- its probability *given* that an intervention happened -- would be
    the natural mistake, and it would silently scale every treated row by the wrong factor.

    At the cap, continuing is certain rather than a coin toss, so the probability is 1.0. That
    matters for the estimator: a row where no other arm was possible carries no information
    about the treatment, and the weight has to say so.
    """
    from si.studies.study_b import DEFAULT_ARMS

    arms = DEFAULT_ARMS if arms is None else arms
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p must be between 0 and 1, got {p}")
    if not arms:
        raise ValueError("arms cannot be empty")

    # Once the cap is reached the supervisor has no choice left.
    if n_so_far >= cap:
        return Intervention.T0_CONTINUE, 1.0

    if rng.random() >= p:
        return Intervention.T0_CONTINUE, 1.0 - p

    arm = rng.choice(list(arms))
    return arm, p / len(arms)
