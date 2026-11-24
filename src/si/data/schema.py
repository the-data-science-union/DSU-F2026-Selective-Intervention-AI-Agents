"""Trace and outcome schemas shared by every pod.

Owner: P2 Data & design. Due: merged by Week 3. Change it only by PR: every dataset uses it.
Field names come from the project plan. The types are provisional until the Week 3 review.
"""

from dataclasses import dataclass, fields


@dataclass(frozen=True)
class TraceEvent:
    """One row per agent step."""

    task_id: str
    run_id: str
    branch_id: str | None  # Study A only; None for other studies
    study: str  # which study produced the row, e.g. "study-a"
    step: int
    decision_point: bool  # True if the supervisor could intervene at this step
    arm: int  # intervention code, see si.agent.interventions.Intervention
    rand_prob: float | None  # probability the arm was assigned with; None when not randomized
    seed: int
    action: str  # the command actually executed; a substitute when the proposal was rejected
    observation: str
    # Whether `action` was in the admissible list. NOTE: `action` is what the agent executed,
    # and the harness substitutes a random admissible command when the model's proposal is not
    # accepted -- so this is True on essentially every row and is NOT the invalid-action
    # signal. Use `proposed_valid` for that. Kept because it is still the right check for a
    # study whose actions are not substituted.
    valid_action: bool
    # What the model ASKED for, before any admissibility check, and whether the environment
    # would have taken it. These two carry the stall signal: the agent proposing `open coffer`
    # when the coffer is already open is the phenomenon this project studies (9-27% of steps),
    # and `action` alone erases it. `proposed_action` is None when the reply had no Action line.
    proposed_action: str | None = None
    proposed_valid: bool = True
    subgoal_progress: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0


@dataclass(frozen=True)
class Outcome:
    """One row per continuation (Study A) or full run (Study B)."""

    run_id: str | None
    branch_id: str | None  # Study A branches carry a branch_id; Study B runs carry a run_id
    task_id: str
    arm: int
    seed: int
    success: bool  # decided by the environment only, never by an LLM or a person
    tokens_used: int
    steps_used: int


TRACE_COLUMNS: tuple[str, ...] = tuple(f.name for f in fields(TraceEvent))
OUTCOME_COLUMNS: tuple[str, ...] = tuple(f.name for f in fields(Outcome))
