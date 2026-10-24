"""The intervention arms the supervisor can choose.

Owner: P1 Infrastructure (with the lead). Due: arms T0-T2 working by Week 3; T3 is decided at
the Week 4 check-in. Templates contain no task-specific hints.
"""

from enum import IntEnum


class Intervention(IntEnum):
    """Intervention arm codes. The integer values are stored in the data (the `arm` column)."""

    T0_CONTINUE = 0
    T1_REFLECT = 1
    T2_ROLLBACK = 2
    T3_RESTART = 3  # optional: decided at the Week 4 check-in


DESCRIPTIONS: dict[Intervention, str] = {
    Intervention.T0_CONTINUE: "Continue: no change.",
    Intervention.T1_REFLECT: (
        "Reflect: a fixed self-check message (restate the goal, assess recent progress, continue)."
    ),
    Intervention.T2_ROLLBACK: "Roll back: restore the state 3 steps earlier and resample.",
    Intervention.T3_RESTART: (
        "Restart (optional, decided at Week 4): a fresh attempt with the remaining budget."
    ),
}

OPTIONAL_ARMS: frozenset[Intervention] = frozenset({Intervention.T3_RESTART})
