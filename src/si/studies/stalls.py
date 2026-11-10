"""Decide whether an agent is stuck, using more than the score.

Why this module exists
----------------------
Intro notebook 03 built the obvious detector -- "the score has not risen for k steps" -- and
measured it. The result:

    k=2  fires on 96% of moves
    k=3  fires on 93% of moves
    k=5  fires on 86% of moves
    k=10 fires on 69% of moves

and the stuck stretches averaged 26.9 moves out of a 30-move episode. A detector that fires
almost always carries no information: it cannot tell a stuck run from a healthy one, so it
cannot select moments worth intervening at.

The cause is in the same notebook. The score moved in **1 of 20 episodes**. TextWorld pays out
at the very end of a multi-step quest, so for almost every step of almost every run the score is
flat whether the agent is doing well or not. A flat score is the normal case, not a symptom.

The member who ran it reached the right conclusion unprompted:

    "Raw score fails due to extreme reward sparsity -- 95% of episodes never scored, making
     flatlines ambiguous between valid exploration and stuck loops. Instead, score tracking
     should be augmented with state-based signals: action repetition, room trajectory history,
     and shifts in available commands."

This module is that conclusion turned into a contract. Each signal below is cheap, available at
every step without a model call, and -- unlike the score -- actually varies within a run.

Why this matters beyond the detector
------------------------------------
Study A picks branch points and Study B picks decision points. Both want moments where an
intervention could plausibly change the outcome. If "stuck" means "93% of all moves", then both
studies are sampling essentially at random, and the project's central claim -- that *when* you
intervene matters -- becomes untestable because the trigger carries no signal.

So this is on the critical path for both pods, which is why it is shared code rather than
either pod's.

Owner: task S4, one named member of Pod B, reviewed by Pod A.
"""

from __future__ import annotations

from dataclasses import dataclass

# Defaults are starting points, fixed by the S4 sweep and then frozen in the preregistration.
DEFAULT_WINDOW = 5
DEFAULT_REPEAT_THRESHOLD = 3
DEFAULT_LOOP_THRESHOLD = 2


@dataclass(frozen=True)
class StallSignals:
    """The cheap signals available at one step, with no model call.

    Every field is computable from the step history alone. They are kept separate rather than
    collapsed into one number so that the trace can log each one, and so an analysis can ask
    which signal actually predicted that intervening helped.

    Attributes:
        steps_since_progress: steps since the score last rose. The intro-week signal, kept
            because it is meaningful on the rare runs that do score.
        repeated_actions: how many times the most-repeated action appears in the window.
        unique_actions_in_window: distinct actions in the window. A collapsing value means the
            agent is narrowing onto a loop.
        revisit_count: how many times the current room has been entered before. High means
            pacing between rooms.
        invalid_action_rate: share of actions in the window the parser rejected.
        admissible_overlap: share of currently-legal commands also legal one step ago. Near
            1.0 for many steps means the world state is not changing.
    """

    steps_since_progress: int
    repeated_actions: int
    unique_actions_in_window: int
    revisit_count: int
    invalid_action_rate: float
    admissible_overlap: float


def compute_signals(history: list[dict], window: int = DEFAULT_WINDOW) -> StallSignals:
    """Compute the stall signals from a step history.

    Args:
        history: step records, oldest first. Each has at least `score` and `action`; richer
            records also carry `admissible_commands`, `room` and `invalid`.
        window: how many recent steps the windowed signals look at.

    Returns:
        The signals at the final step of `history`.

    Raises:
        ValueError: if `history` is empty, or `window` is below 1.
        NotImplementedError: task S4; the contract above is fixed, the body is not written.

    Owner: task S4. See `guide/studies/stall-detection.md`.
    """
    raise NotImplementedError(
        "S4: owned by Pod B's detector member. See guide/studies/stall-detection.md."
    )


def is_stuck(
    history: list[dict],
    window: int = DEFAULT_WINDOW,
    repeat_threshold: int = DEFAULT_REPEAT_THRESHOLD,
    loop_threshold: int = DEFAULT_LOOP_THRESHOLD,
) -> bool:
    """Say whether the agent is stuck at the last step of `history`.

    The rule must **not** reduce to "the score is flat", because intro week measured that at a
    93% firing rate. It should instead require positive evidence of unproductive behaviour:
    repetition, looping between rooms, or a world state that is not responding.

    The acceptance test is a firing rate, not a unit test. From the same 20 easy episodes
    notebook 03 used, this detector should fire on **10-30%** of moves. Above 40% it is not
    selective enough to be worth triggering on; below 5% it will not produce enough decision
    points for Study B to reach its target sample size.

    Args:
        history: step records, oldest first.
        window: how many recent steps to consider.
        repeat_threshold: repeats of one action within the window that count as stuck.
        loop_threshold: room revisits within the window that count as looping.

    Returns:
        True when the agent looks stuck.

    Raises:
        NotImplementedError: task S4.

    Owner: task S4.
    """
    raise NotImplementedError(
        "S4: owned by Pod B's detector member. See guide/studies/stall-detection.md."
    )


def firing_rate(episodes: list[list[dict]], **kwargs) -> float:
    """Share of all moves across `episodes` where `is_stuck` fires.

    This is how S4 is accepted or rejected. It is deliberately the same measurement intro
    notebook 03 made, so the new detector's number can be put straight beside the old 93%.

    Args:
        episodes: one step history per episode.
        **kwargs: passed through to `is_stuck`.

    Returns:
        The firing rate, between 0 and 1.

    Raises:
        ValueError: if `episodes` is empty or holds no steps.
        NotImplementedError: task S4.

    Owner: task S4.
    """
    raise NotImplementedError(
        "S4: owned by Pod B's detector member. See guide/studies/stall-detection.md."
    )
