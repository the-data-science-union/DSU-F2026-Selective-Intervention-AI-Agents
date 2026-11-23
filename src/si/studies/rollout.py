"""Play one task to the end and return schema rows. Shared by both studies.

Every member, in both pods, needs the same thing before their study's own logic can run: play a
task, record what happened, decide whether it succeeded. Only what happens *around* that differs
-- Study A forks a run into arms, Study B randomizes at decision points. Both call this.

Keeping it here rather than in six notebooks is what makes the six sets poolable. If each member
wrote their own loop, the rows would differ in small ways -- a `valid_action` computed before
the step instead of after, a `tokens_in` that is a per-run total copied onto every row -- and
the differences would not show up until analysis, long after the money was spent.

Three decisions are deliberate and worth knowing about:

- **Success comes from the environment.** `Observation.won`, never the model's opinion and never
  a heuristic over the final text. An LLM-judged outcome would make the dependent variable a
  function of the thing being studied.
- **Tokens are per step, not per run.** The client reports usage per call; the difference across
  a step is that step's cost. A per-run total copied onto every row would make any per-step cost
  analysis wrong by a factor of the run length.
- **`valid_action` is judged against the commands offered BEFORE the step**, because that is the
  list the agent was choosing from.

Owner: the lead. Pods call `rollout`; they do not need to modify it.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from si.agent.react import ReactAgent
from si.data.schema import Outcome, TraceEvent
from si.env import make_env

__all__ = ["RolloutResult", "rollout"]

# A run that never ends would spend money until someone noticed. The study budget is 300.
DEFAULT_MAX_STEPS = 300


@dataclass(frozen=True)
class RolloutResult:
    """What one played task produced.

    Attributes:
        trace: one `TraceEvent` per step, in order.
        outcome: the single `Outcome` row for the run.
        parse_failure_rate: share of steps where the agent's reply could not be parsed and a
            random command was used. Above ~0.05 the run is not a clean observation of a ReAct
            agent -- the number is here so a member can see it rather than discover it later.
    """

    trace: list[TraceEvent]
    outcome: Outcome
    parse_failure_rate: float


def rollout(
    task_id: str,
    *,
    study: str,
    agent: ReactAgent | None = None,
    seed: int = 0,
    max_steps: int = DEFAULT_MAX_STEPS,
    arm: int = 0,
    rand_prob: float | None = None,
    branch_id: str | None = None,
    run_id: str | None = None,
    env_name: str = "textworld",
    decision_every_n_steps: int | None = None,
) -> RolloutResult:
    """Play one task from the start and return its rows.

    Args:
        task_id: e.g. `medium/task_2000`.
        study: `"study-a"` or `"study-b"`. Recorded on every row.
        agent: the agent to use. A fresh `ReactAgent(seed=seed)` by default. Pass one in to
            continue an existing conversation, which is what Study A's branching needs.
        seed: seeds the agent and is recorded on every row.
        max_steps: step budget. The run stops here even if unfinished.
        arm: the intervention arm in effect for this run, as an int (see
            `si.agent.interventions.Intervention`). Study A sets this per branch.
        rand_prob: the probability this arm was drawn with. `None` when the arm was not
            randomized. **Study B must set this** -- without it the analysis is a correlation,
            not a causal estimate, and nothing raises an error.
        branch_id: Study A's branch identifier. `None` for Study B.
        run_id: identifier for this play-through. Generated when not given.
        env_name: `"textworld"` or `"alfworld"`.
        decision_every_n_steps: if set, `decision_point` is True every N steps -- the moments a
            supervisor was allowed to act. Study B sets this; Study A leaves it None and marks
            its branch points itself.

    Returns:
        A `RolloutResult` whose rows match `si.data.schema` exactly.

    Raises:
        ValueError: if `max_steps` is not positive.
    """
    if max_steps < 1:
        raise ValueError(f"max_steps must be at least 1, got {max_steps}")

    run_id = run_id or f"{task_id.replace('/', '-')}-{uuid.uuid4().hex[:8]}"
    agent = agent if agent is not None else ReactAgent(seed=seed)

    env = make_env(env_name, task_id)
    obs = env.reset()

    trace: list[TraceEvent] = []
    history: list[str] = []

    # Two sources of token counts, in order of preference:
    #   1. the client's totals, which come from the server's own `usage` -- exact, and what the
    #      bill is computed from;
    #   2. the agent's own chars/4 estimate, used when the server reports no usage (mock mode,
    #      an offline replay, or a server that omits the field).
    # Without the fallback every row reads 0 and no cost analysis is possible, which is a silent
    # failure: the rows look fine and the numbers are all zero.
    prev_in, prev_out = agent.client.tokens_in, agent.client.tokens_out
    prev_est_in, prev_est_out = agent.stats.tokens_in, agent.stats.tokens_out

    for step in range(1, max_steps + 1):
        # The list the agent is choosing from, captured BEFORE the step: `valid_action` asks
        # whether the action was among the options offered, not among the next step's options.
        offered = list(obs.admissible_commands)

        action = agent.act(obs, history)

        # This step's cost is the CHANGE in the running totals. Taking the totals themselves
        # would copy the whole run's cost onto every row, overstating per-step cost by the run
        # length.
        now_in, now_out = agent.client.tokens_in, agent.client.tokens_out
        step_in, step_out = now_in - prev_in, now_out - prev_out
        prev_in, prev_out = now_in, now_out

        now_est_in, now_est_out = agent.stats.tokens_in, agent.stats.tokens_out
        if step_in == 0 and step_out == 0:
            step_in = now_est_in - prev_est_in
            step_out = now_est_out - prev_est_out
        prev_est_in, prev_est_out = now_est_in, now_est_out

        obs = env.step(action)
        history.append(action)

        trace.append(
            TraceEvent(
                task_id=task_id,
                run_id=run_id,
                branch_id=branch_id,
                study=study,
                step=step,
                decision_point=(
                    decision_every_n_steps is not None and step % decision_every_n_steps == 0
                ),
                arm=arm,
                rand_prob=rand_prob,
                seed=seed,
                action=action,
                observation=obs.text,
                # `action` is what ran; the harness substitutes an admissible command when the
                # model's proposal is rejected, so this is True on nearly every row. The two
                # `proposed_*` fields below are the invalid-action signal.
                valid_action=action in offered,
                proposed_action=agent.last_proposed_action,
                proposed_valid=agent.last_proposed_valid,
                subgoal_progress=float(obs.score),
                tokens_in=step_in,
                tokens_out=step_out,
            )
        )

        if obs.done:
            break

    outcome = Outcome(
        run_id=run_id,
        branch_id=branch_id,
        task_id=task_id,
        arm=arm,
        seed=seed,
        # The environment decides. Never the model, never a person, never the final text.
        success=bool(obs.won),
        tokens_used=sum(r.tokens_in + r.tokens_out for r in trace),
        steps_used=len(trace),
    )

    return RolloutResult(
        trace=trace,
        outcome=outcome,
        parse_failure_rate=agent.stats.parse_failure_rate,
    )
