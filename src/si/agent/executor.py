"""Applying an intervention to a running episode.

This is the piece that was missing: `si.agent.interventions` *declared* T0-T3, and both studies
referenced them, but nothing turned an arm into an actual change in a run. This module does
that, and it is the only place that does, so Study A and Study B apply an arm identically.

That shared implementation is the point. If each pod wrote its own rollback, "T2" would mean
something slightly different in each study and the pooled analysis would be comparing two
different treatments while appearing to compare one.

What each arm does
------------------
| Arm | Effect |
|---|---|
| T0 continue | nothing. The control. |
| T1 reflect | the frozen reflect message is inserted before the agent's next action |
| T2 rollback | the env is rewound 3 steps by replay; the agent's memory truncates to match |
| T3 restart | optional, decided Week 4. Raises until then rather than guessing. |

Why T2 rewinds by replay
------------------------
Replay by action prefix is the project's checkpoint mechanism, and it is exact rather than
approximate because the game engines are deterministic given the game file. Verified on this
repo at prefix depths 7/27/57/87/117 on a `medium` task: every field matched, including the
admissible-command set.

Equal token budgets
-------------------
T1 costs extra tokens (the reflect message plus a longer reply) and T2 costs extra tokens
(re-running three steps). The project compares arms "at matched tokens", so the driver must
record `tokens_used` per continuation and the analysis must condition on it. This module
reports what each intervention cost; it does not silently equalise anything, because hiding the
cost would make T1 look free when it is not.

Owner: the lead. Due: Week 3.
"""

from __future__ import annotations

from dataclasses import dataclass

from si.agent.interventions import Intervention
from si.agent.react import ReactAgent
from si.env.base import Observation, TextEnv

# How many steps T2 rewinds. From `guide/project-overview.md`: "Restore state 3 steps earlier".
ROLLBACK_STEPS = 3


@dataclass(frozen=True)
class InterventionResult:
    """What applying one intervention actually did.

    Attributes:
        arm: the arm applied.
        observation: the observation the run continues from. For T0 and T1 this is the
            observation passed in, unchanged; for T2 it is the restored earlier state.
        steps_rewound: how many steps T2 actually undid. Can be fewer than `ROLLBACK_STEPS`
            near the start of a run, and 0 when there was nothing to undo.
        reflect_queued: whether the agent will see the reflect message next.
        note: one human-readable line for the log.
    """

    arm: Intervention
    observation: Observation
    steps_rewound: int = 0
    reflect_queued: bool = False
    note: str = ""


def apply_intervention(
    arm: Intervention,
    env: TextEnv,
    agent: ReactAgent,
    observation: Observation,
    rollback_steps: int = ROLLBACK_STEPS,
) -> InterventionResult:
    """Apply `arm` to a run in progress and return the state it continues from.

    Args:
        arm: which intervention to apply.
        env: the live environment. T2 rewinds it by replay; T0 and T1 leave it alone.
        agent: the agent. T1 queues the reflect message; T2 truncates its memory.
        observation: the current observation.
        rollback_steps: how far T2 rewinds.

    Returns:
        An `InterventionResult` whose `observation` is what the run continues from.

    Raises:
        NotImplementedError: for T3, which is deferred to the Week 4 check-in.
        ValueError: for an unknown arm, or a negative `rollback_steps`.

    Example:
        >>> # T0 changes nothing, which is what makes it the control.
        >>> # result = apply_intervention(Intervention.T0_CONTINUE, env, agent, obs)
        >>> # result.observation is obs
        True
    """
    if rollback_steps < 0:
        raise ValueError(f"rollback_steps cannot be negative, got {rollback_steps}")

    if arm == Intervention.T0_CONTINUE:
        return InterventionResult(
            arm=arm,
            observation=observation,
            note="T0 continue: no change",
        )

    if arm == Intervention.T1_REFLECT:
        # The agent inserts the frozen reflect message into its next prompt. One reflect
        # affects exactly one step: `ReactAgent.act` clears the flag once it is consumed.
        agent.reflect_next = True
        return InterventionResult(
            arm=arm,
            observation=observation,
            reflect_queued=True,
            note="T1 reflect: self-check queued for the next step",
        )

    if arm == Intervention.T2_ROLLBACK:
        taken = list(env.history)
        keep = max(0, len(taken) - rollback_steps)
        rewound = len(taken) - keep

        if rewound == 0:
            # Nothing to undo. Reported honestly rather than silently treated as a rollback:
            # a T2 row that rewound nothing is really a T0 row, and the analysis has to know.
            return InterventionResult(
                arm=arm,
                observation=observation,
                steps_rewound=0,
                note="T2 rollback: nothing to rewind (too early in the run)",
            )

        restored = env.replay(taken[:keep])
        # Keep the agent's memory in step with the environment, or it would "remember" actions
        # that no longer happened in this timeline.
        agent.truncate_to(keep)

        return InterventionResult(
            arm=arm,
            observation=restored,
            steps_rewound=rewound,
            note=f"T2 rollback: rewound {rewound} step(s) to step {keep}",
        )

    if arm == Intervention.T3_RESTART:
        raise NotImplementedError(
            "T3 restart is optional and deferred to the Week 4 check-in (task P3). "
            "If it is adopted, implement it here and update DEFAULT_ARMS in both studies."
        )

    raise ValueError(f"unknown intervention {arm!r}")
