"""Study B: micro-randomized.

A run plays through once. Every few steps the supervisor reaches a decision point and tosses a
weighted coin: with probability `p` it intervenes (reflect or roll back, chosen at random),
otherwise it continues. At most `cap` interventions happen in one run.

    full run --> step 3, 6, 9, ... : with prob p intervene (T1 or T2), else continue
             --> log success, tokens, and the probability each arm was drawn with

Study B never rewinds, so it cannot compare arms from an identical state the way Study A does.
What makes it causal instead is that **every decision point records the probability the arm was
drawn with** (`rand_prob` in the trace schema). The analysis reweights by those probabilities.
If a probability is wrong or missing, the row is not analysable — so `sample_intervention` is
the most correctness-critical function in either study, and the lead reviews it.

Owner: Pod B. The signatures below are the pod's API contract, agreed in the design doc
(`src/si/studies/study_b.py` section 7) before the bodies were written.

Everything here is pure: no environment, no model, no I/O. That is deliberate, so it can be
tested exhaustively with a seeded RNG and no GPU.
"""

from __future__ import annotations

import random

from si.agent.interventions import Intervention

# The arms the supervisor can choose when it decides to intervene. T0 is "do not intervene",
# so it is not in this tuple: it is what happens when the coin says no.
DEFAULT_ARMS: tuple[Intervention, ...] = (
    Intervention.T1_REFLECT,
    Intervention.T2_ROLLBACK,
)

DEFAULT_P = 0.15  # probability of intervening at a decision point
DEFAULT_CAP = 2  # most interventions allowed in one run


def is_decision_point(step: int, every: int = 3, start: int = 3) -> bool:
    """Whether the supervisor is allowed to intervene at this step.

    Decision points are spaced out rather than every step, for two reasons: an intervention
    needs a few steps to show an effect, and back-to-back interventions would make it impossible
    to attribute a change to either one.

    Args:
        step: the step index to test.
        every: spacing between decision points.
        start: the first step that can be a decision point. Nothing before this, since a run
            needs some history before "is it going wrong?" is a meaningful question.

    Returns:
        True if `step` is a decision point.

    Owner: task B7.
    """
    return step >= start and (step - start) % every == 0


def sample_intervention(
    rng: random.Random,
    p: float = DEFAULT_P,
    arms: tuple[Intervention, ...] = DEFAULT_ARMS,
    n_so_far: int = 0,
    cap: int = DEFAULT_CAP,
) -> tuple[Intervention, float]:
    """Decide what the supervisor does at one decision point.

    Returns the chosen arm **and the probability that arm was chosen with**. The probability is
    not decoration: it is the quantity the causal analysis reweights by, so it has to describe
    the draw that actually happened.

    With `len(arms) == 2` and `p = 0.15`, a decision point gives `T0` with probability 0.85 and
    each of `T1`/`T2` with probability 0.075.

    Once `n_so_far` has reached `cap`, this must return `(T0_CONTINUE, 1.0)` — continuing is
    then certain, not a coin toss, and the logged probability has to say so.

    Args:
        rng: a seeded `random.Random`, so a run is reproducible.
        p: probability of intervening at all.
        arms: the arms to choose between when intervening.
        n_so_far: interventions already made in this run.
        cap: most interventions allowed per run.

    Returns:
        `(arm, rand_prob)` where `rand_prob` is the probability of drawing exactly that arm.

    Raises:
        ValueError: if `p` is outside [0, 1] or `arms` is empty.

    Owner: task B8. **Lead reviews this one** (it touches randomization).
    """
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p must be in [0, 1], got {p}")
    if not arms:
        raise ValueError("arms must not be empty")
    if n_so_far >= cap:
        return Intervention.T0_CONTINUE, 1.0
    if rng.random() >= p:
        return Intervention.T0_CONTINUE, 1.0 - p
    # Marginal probability of this exact arm: p * (1 / len(arms)), not the conditional 1/len(arms).
    return rng.choice(list(arms)), p / len(arms)
