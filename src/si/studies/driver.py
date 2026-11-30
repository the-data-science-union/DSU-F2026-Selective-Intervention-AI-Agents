"""Collection drivers: the loops that turn the pods' functions into schema rows.

The split is deliberate. The pods implement four small, pure functions -- where to branch, which
arms to run, when a decision point occurs, which arm to draw -- and this module does everything
around them: running the environment, restoring state, applying the arm, building rows,
accounting for tokens. That way a member's exercise is the part with the research decision in
it, and the part that has to be identical across six people is written once.

**What each study is measuring**, because the code only makes sense against it:

The quantity of interest is not "will this run fail" but "would intervening here help" -- the
causal effect of an intervention at a state, on that run's outcome. Those are different: a run
that was doomed anyway and a run that was one nudge from recovering can look identical to a
failure predictor.

- **Study A** holds the state fixed. Replay restores step k exactly, then T0/T1/T2 each continue
  from that byte-identical state. The difference between arms *is* the effect at that state,
  with no modelling assumption. Pairing seeds across arms removes the model's sampling noise
  from the comparison.

- **Study B** never rewinds, so it cannot hold state fixed. What makes it causal instead is that
  every decision point records the probability its arm was drawn with. The analysis reweights by
  that probability, so a wrong `rand_prob` biases every estimate while raising no error.

Both write the same schema, which is what lets six members' files pool into one dataset.

Owner: the lead. The pods call `collect_study_a_task` / `collect_study_b_run`; they should not
need to modify this.
"""

from __future__ import annotations

import random
import uuid
from dataclasses import dataclass, field

from si.agent.executor import apply_intervention
from si.agent.interventions import Intervention
from si.agent.react import ReactAgent
from si.data.schema import Outcome, TraceEvent
from si.env import make_env
from si.studies.rollout import DEFAULT_MAX_STEPS

__all__ = [
    "BranchResult",
    "TaskResult",
    "collect_study_a_task",
    "collect_study_b_run",
]


@dataclass
class BranchResult:
    """One continuation: a single arm run from a single branch point."""

    branch_id: str
    branch_step: int
    arm: Intervention
    seed: int
    trace: list[TraceEvent] = field(default_factory=list)
    outcome: Outcome | None = None


@dataclass
class TaskResult:
    """Everything one task produced: its baseline run plus every continuation."""

    task_id: str
    trace: list[TraceEvent] = field(default_factory=list)
    outcomes: list[Outcome] = field(default_factory=list)
    branch_steps: list[int] = field(default_factory=list)
    note: str = ""


def _row(
    *,
    task_id: str,
    run_id: str,
    branch_id: str | None,
    study: str,
    step: int,
    action: str,
    offered: list[str],
    obs,
    arm: int,
    rand_prob: float | None,
    seed: int,
    decision_point: bool,
    tokens_in: int,
    tokens_out: int,
    proposed_action: str | None = None,
    proposed_valid: bool = True,
) -> TraceEvent:
    """Build one trace row. Centralised so every study fills the schema identically."""
    return TraceEvent(
        task_id=task_id,
        run_id=run_id,
        branch_id=branch_id,
        study=study,
        step=step,
        decision_point=decision_point,
        arm=arm,
        rand_prob=rand_prob,
        seed=seed,
        action=action,
        observation=obs.text,
        # Judged against what was offered BEFORE the step: the question is whether the agent
        # named something from the list it was choosing from.
        #
        # `action` is what the agent EXECUTED, and the harness substitutes a random admissible
        # command when the model's proposal is rejected -- so this is True on nearly every row.
        # `proposed_valid` is the one that carries the invalid-action signal S4 needs.
        valid_action=action in offered,
        proposed_action=proposed_action,
        proposed_valid=proposed_valid,
        subgoal_progress=float(obs.score),
        tokens_in=tokens_in,
        tokens_out=tokens_out,
    )


def _step_tokens(
    agent: ReactAgent, prev: tuple[int, int, int, int]
) -> tuple[int, int, tuple[int, int, int, int]]:
    """Tokens used by the step just taken, as a delta.

    Two sources, and they must never be mixed. The client's totals come from the server's own
    usage accounting and are exact; `agent.stats` is a chars/4 estimate used when the server
    reports nothing (mock mode). A running total copied onto every row would overstate
    per-step cost by the run length, which is why this is a delta.

    `prev` carries BOTH counters -- `(client_in, client_out, est_in, est_out)` -- so each
    subtraction stays inside its own source no matter which branch fired last. An earlier
    version carried a single pair holding whichever source was used most recently. That is
    correct only while one source is used for the whole run: mock mode (always the estimate)
    and a server that reports usage on every call (always the client). It breaks on an endpoint
    that reports usage on *some* calls -- vLLM in certain configs, a streaming endpoint, a
    proxy -- because the next subtraction then crosses sources. The symptom is not a negative
    number: `max(est, 0)` turns the negative delta into the *whole running estimate*, so every
    silent step re-reports the total and the column overstates cost by 2-3x. Measured on an
    alternating-usage stub: rows summed to 2,550 against a true 1,000.

    DeepInfra reported usage on all 152k calls behind the collected sets, so no shipped data is
    affected; this keeps the next endpoint from silently inflating the cost column that H4
    divides by.
    """
    c_in, c_out, e_in_prev, e_out_prev = prev
    live = (agent.client.tokens_in, agent.client.tokens_out)
    est = (agent.stats.tokens_in, agent.stats.tokens_out)
    nxt = (*live, *est)

    d_in, d_out = live[0] - c_in, live[1] - c_out
    if d_in > 0 or d_out > 0:
        return d_in, d_out, nxt

    # The server reported nothing this step, so fall back to the agent's own estimate --
    # subtracting the previous estimate, never the previous client reading.
    return max(est[0] - e_in_prev, 0), max(est[1] - e_out_prev, 0), nxt


def _require_implemented(fns: dict[str, object], probe: dict[str, tuple] | None = None) -> None:
    """Fail early, and in plain language, when a pod function is still a scaffold.

    The notebook ships each of the four functions as a body of `...`, which **returns None
    instead of raising**. Both drivers play a full run before they first call one, so without
    this check an unwritten function costs a whole task of paid API calls and then dies on
    `list(None)` or an unpacking error inside this file -- a traceback that points at the
    driver, not at the cell the member has to go back and finish.

    Args:
        fns: label -> the function passed in, where the label names the owning task (A7, B8...).
        probe: for functions that are cheap and safe to call with dummy arguments, the arguments
            to call them with. A None return from a probe means the body is still `...`.

    Raises:
        NotImplementedError: naming the function, its task and what to do about it.
    """
    for label, fn in fns.items():
        if fn is None or not callable(fn):
            raise NotImplementedError(
                f"{label} was not passed in. Define it in your notebook (Part 3b) first."
            )

    for label, args in (probe or {}).items():
        try:
            if fns[label](*args) is None:  # type: ignore[operator]
                raise NotImplementedError(
                    f"{label} returned None, so its body is still the `...` placeholder "
                    f"(or is missing a `return`).\n"
                    f"Go back to Part 3b, write the function, and run the checker cell until "
                    f"it passes -- then come back here. Collection would otherwise spend a "
                    f"task's worth of API calls before failing."
                )
        except NotImplementedError:
            raise
        except Exception:  # noqa: BLE001
            # A real error in a written function is the member's own bug; let the driver run
            # and surface it where it happens, with the actual arguments.
            pass


def _make_agent(seed: int, agent_kwargs: dict | None) -> ReactAgent:
    """Build the agent for one run.

    `agent_kwargs` carries the ReAct settings that belong to the *experiment*, not to this
    module: `show_admissible` (a preregistered decision), `max_history`, `temperature`,
    `max_tokens`, and `client` for tests. Hard-coding them here would make
    `configs/config.yaml`'s `react:` block decorative -- the same failure that got
    `configs/llm/` deleted, where a preset nobody read could silently disagree with what was
    actually served.

    Omitting a key leaves `ReactAgent`'s own default, so callers that pass nothing behave
    exactly as before.
    """
    return ReactAgent(seed=seed, **(agent_kwargs or {}))


# --- Study A ---------------------------------------------------------------------------------


def collect_study_a_task(
    task_id: str,
    *,
    choose_branch_points,
    assign_arms,
    n_branch_points: int = 2,
    seed: int = 0,
    max_steps: int = DEFAULT_MAX_STEPS,
    env_name: str = "textworld",
    rollback_steps: int = 3,
    agent_kwargs: dict | None = None,
) -> TaskResult:
    """Run one task's full Study A design: a baseline, then every arm from every branch point.

    The sequence, and why it is this way:

    1. **Baseline run.** Played once to the end, recording the action at every step. This is
       both a data point and the source of the action prefix that replay needs.
    2. **Choose branch points** -- the pod's `choose_branch_points`, given the baseline's real
       length. Choosing after the run means the points are always inside it.
    3. **For each branch point, for each (arm, seed):** restore the environment to that step by
       replaying the prefix, apply the arm, and continue to the end.

    Step 3 is what the whole design rests on: all arms at one branch point start from a state
    restored the same way, so the only thing differing between them is the intervention.

    Args:
        task_id: e.g. `medium/task_2047`.
        choose_branch_points: the pod's A7 function.
        assign_arms: the pod's A8 function.
        n_branch_points: how many points to branch from.
        seed: seeds the branch-point RNG and the baseline agent.
        max_steps: step budget for every run.
        env_name: `"textworld"` or `"alfworld"`.
        rollback_steps: how far T2 rewinds.
        agent_kwargs: ReAct settings for the agent -- `show_admissible` (preregistered),
            `max_history`, `temperature`, `max_tokens`, or `client` in tests. Read from
            `configs/config.yaml`'s `react:` block by the caller, so the preregistered
            decision travels with the run instead of being hard-coded here.

    Returns:
        A `TaskResult` holding the baseline rows plus every continuation's rows.

    Raises:
        NotImplementedError: if the pod's functions are not written yet. The message names the
            task that owns them.
    """
    # Check the pod's functions BEFORE playing anything. The baseline below is a real run of up
    # to `max_steps` against a paid endpoint, and the first use of `choose_branch_points` comes
    # after it -- so without this guard an unwritten function costs a full task of API calls and
    # minutes of waiting, then fails on `list(None)` deep in this file with nothing pointing at
    # the cause. A scaffold left as `...` returns None rather than raising, which is exactly the
    # state the notebook ships in.
    _require_implemented(
        {"choose_branch_points (A7)": choose_branch_points, "assign_arms (A8)": assign_arms},
        probe={"choose_branch_points (A7)": (40, 2, random.Random(0))},
    )

    result = TaskResult(task_id=task_id)

    # --- 1. baseline -------------------------------------------------------------------
    baseline_run_id = f"{task_id.replace('/', '-')}-base-{uuid.uuid4().hex[:8]}"
    env = make_env(env_name, task_id)
    agent = _make_agent(seed, agent_kwargs)
    obs = env.reset()

    prefix: list[str] = []
    prev = (
        agent.client.tokens_in,
        agent.client.tokens_out,
        agent.stats.tokens_in,
        agent.stats.tokens_out,
    )

    for step in range(1, max_steps + 1):
        offered = list(obs.admissible_commands)
        action = agent.act(obs, prefix)
        t_in, t_out, prev = _step_tokens(agent, prev)
        obs = env.step(action)
        prefix.append(action)

        result.trace.append(
            _row(
                task_id=task_id,
                run_id=baseline_run_id,
                branch_id=None,
                study="study-a",
                step=step,
                action=action,
                offered=offered,
                obs=obs,
                arm=int(Intervention.T0_CONTINUE),
                rand_prob=None,
                seed=seed,
                decision_point=False,
                tokens_in=t_in,
                tokens_out=t_out,
                # The model's own choice, kept even when the harness substituted for it.
                proposed_action=agent.last_proposed_action,
                proposed_valid=agent.last_proposed_valid,
            )
        )
        if obs.done:
            break

    result.outcomes.append(
        Outcome(
            run_id=baseline_run_id,
            branch_id=None,
            task_id=task_id,
            arm=int(Intervention.T0_CONTINUE),
            seed=seed,
            success=bool(obs.won),
            tokens_used=sum(r.tokens_in + r.tokens_out for r in result.trace),
            steps_used=len(prefix),
        )
    )

    # --- 2. branch points --------------------------------------------------------------
    points = choose_branch_points(len(prefix), n_branch_points, random.Random(seed))
    result.branch_steps = list(points)

    if not points:
        result.note = (
            f"baseline ran {len(prefix)} steps, too short for {n_branch_points} branch points"
        )
        return result

    # --- 3. continuations --------------------------------------------------------------
    for point in points:
        for arm, arm_seed in assign_arms():
            branch_id = f"{task_id.replace('/', '-')}-s{point}-{arm.name}-{arm_seed}"
            branch = _run_branch(
                task_id=task_id,
                prefix=prefix,
                branch_step=point,
                arm=arm,
                seed=arm_seed,
                branch_id=branch_id,
                max_steps=max_steps,
                env_name=env_name,
                rollback_steps=rollback_steps,
                # The branches MUST use the same agent settings as the baseline they branch
                # from. A different `show_admissible` or temperature between the two would
                # make the continuation a different agent, and the paired comparison would be
                # measuring that difference rather than the intervention.
                agent_kwargs=agent_kwargs,
            )
            result.trace.extend(branch.trace)
            if branch.outcome is not None:
                result.outcomes.append(branch.outcome)

    return result


def _run_branch(
    *,
    task_id: str,
    prefix: list[str],
    branch_step: int,
    arm: Intervention,
    seed: int,
    branch_id: str,
    max_steps: int,
    env_name: str,
    rollback_steps: int,
    agent_kwargs: dict | None = None,
) -> BranchResult:
    """Restore one branch point and run a single arm from it to the end."""
    env = make_env(env_name, task_id)
    agent = _make_agent(seed, agent_kwargs)
    obs = env.reset()

    # Replay the baseline's own actions up to the branch point. Re-applying the identical
    # prefix is what makes the restored state exact rather than approximate -- this was
    # verified against real TextWorld before the design was settled.
    replayed = prefix[:branch_step]
    for action in replayed:
        obs = env.step(action)
        if obs.done:
            break

    # The agent's memory has to match the environment, or it would reason from a history it
    # never had. Feeding it the replayed actions keeps the two in step.
    agent.reset()
    for action in replayed:
        agent._turns.append(("(replayed)", action))

    branch = BranchResult(branch_id=branch_id, branch_step=branch_step, arm=arm, seed=seed)

    if obs.done:
        # The baseline finished at or before this point; there is no future to intervene on.
        return branch

    # Apply the arm. T0 changes nothing, T1 queues the reflect message, T2 rewinds further
    # and truncates the agent's memory to match.
    applied = apply_intervention(arm, env, agent, obs, rollback_steps=rollback_steps)
    obs = applied.observation

    history = list(replayed)
    prev = (
        agent.client.tokens_in,
        agent.client.tokens_out,
        agent.stats.tokens_in,
        agent.stats.tokens_out,
    )
    step = branch_step

    while step < max_steps and not obs.done:
        step += 1
        offered = list(obs.admissible_commands)
        action = agent.act(obs, history)
        t_in, t_out, prev = _step_tokens(agent, prev)
        obs = env.step(action)
        history.append(action)

        branch.trace.append(
            _row(
                task_id=task_id,
                run_id=branch_id,
                branch_id=branch_id,
                study="study-a",
                step=step,
                action=action,
                offered=offered,
                obs=obs,
                arm=int(arm),
                rand_prob=None,  # Study A assigns arms by design, not by coin toss
                seed=seed,
                # The branch point is the moment the supervisor acted.
                decision_point=(step == branch_step + 1),
                tokens_in=t_in,
                tokens_out=t_out,
                # The model's own choice, kept even when the harness substituted for it.
                proposed_action=agent.last_proposed_action,
                proposed_valid=agent.last_proposed_valid,
            )
        )

    branch.outcome = Outcome(
        run_id=branch_id,
        branch_id=branch_id,
        task_id=task_id,
        arm=int(arm),
        seed=seed,
        success=bool(obs.won),  # the environment decides, never the model
        tokens_used=sum(r.tokens_in + r.tokens_out for r in branch.trace),
        # TOTAL steps the run reached, counting the replayed prefix -- not just the steps after
        # the branch point. The loop above stops at `step < max_steps`, where `step` is the
        # absolute step number, so a continuation that branches late and runs to the cap has
        # few rows of its own. Recording the row count made `steps_used >= max_steps` miss
        # every capped continuation, which is the obvious way to ask "did this run give up?"
        # Reported by a member whose capped continuations all looked short.
        steps_used=step,
    )
    return branch


# --- Study B ---------------------------------------------------------------------------------


def collect_study_b_run(
    task_id: str,
    *,
    is_decision_point,
    sample_intervention,
    p: float = 0.15,
    cap: int = 2,
    every: int = 3,
    start: int = 3,
    seed: int = 0,
    max_steps: int = DEFAULT_MAX_STEPS,
    env_name: str = "textworld",
    rollback_steps: int = 3,
    agent_kwargs: dict | None = None,
) -> TaskResult:
    """Play one task once, rolling for an intervention at each decision point.

    At every step the driver asks the pod's `is_decision_point` whether the supervisor may act.
    When it may, `sample_intervention` returns an arm **and the probability it was drawn with**,
    and that probability goes into `rand_prob` on the row.

    That column is the study. It is what the causal estimator reweights by, so it must describe
    the draw that actually happened -- the marginal probability of the arm returned, not a
    conditional. Non-decision steps carry `rand_prob=None`, because nothing was drawn there.

    Args:
        task_id: e.g. `medium/task_2047`.
        is_decision_point: the pod's B7 function.
        sample_intervention: the pod's B8 function.
        p: probability of intervening at a decision point.
        cap: most interventions allowed in one run.
        every: spacing between decision points.
        start: first step that can be a decision point.
        seed: seeds the agent and the intervention RNG.
        max_steps: step budget.
        env_name: `"textworld"` or `"alfworld"`.
        rollback_steps: how far T2 rewinds.
        agent_kwargs: ReAct settings for the agent -- `show_admissible` (preregistered),
            `max_history`, `temperature`, `max_tokens`, or `client` in tests. Read from
            `configs/config.yaml`'s `react:` block by the caller, so the preregistered
            decision travels with the run instead of being hard-coded here.

    Returns:
        A `TaskResult` with one run's rows and its outcome.

    Raises:
        NotImplementedError: if the pod's functions are not written yet.
    """
    # Same reason as Study A: check before spending. `is_decision_point` is consulted on step 1
    # so it would fail quickly, but `sample_intervention` is not reached until the first
    # decision point, by which time the run has already cost real calls.
    _require_implemented(
        {
            "is_decision_point (B7)": is_decision_point,
            "sample_intervention (B8)": sample_intervention,
        },
        probe={"is_decision_point (B7)": (start,)},
    )

    result = TaskResult(task_id=task_id)
    run_id = f"{task_id.replace('/', '-')}-{uuid.uuid4().hex[:8]}"

    env = make_env(env_name, task_id)
    agent = _make_agent(seed, agent_kwargs)
    rng = random.Random(seed)
    obs = env.reset()

    history: list[str] = []
    prev = (
        agent.client.tokens_in,
        agent.client.tokens_out,
        agent.stats.tokens_in,
        agent.stats.tokens_out,
    )
    n_interventions = 0

    for step in range(1, max_steps + 1):
        at_decision = is_decision_point(step, every=every, start=start)

        arm = Intervention.T0_CONTINUE
        rand_prob: float | None = None

        if at_decision:
            arm, rand_prob = sample_intervention(rng, p=p, n_so_far=n_interventions, cap=cap)
            if arm != Intervention.T0_CONTINUE:
                applied = apply_intervention(arm, env, agent, obs, rollback_steps=rollback_steps)
                obs = applied.observation
                n_interventions += 1
                # T2 rewound the environment, so the recorded history must rewind too or the
                # agent's prompt would describe steps that no longer happened.
                if applied.steps_rewound:
                    history = history[: max(len(history) - applied.steps_rewound, 0)]

        offered = list(obs.admissible_commands)
        action = agent.act(obs, history)
        t_in, t_out, prev = _step_tokens(agent, prev)
        obs = env.step(action)
        history.append(action)

        result.trace.append(
            _row(
                task_id=task_id,
                run_id=run_id,
                branch_id=None,
                study="study-b",
                step=step,
                action=action,
                offered=offered,
                obs=obs,
                arm=int(arm),
                rand_prob=rand_prob,
                seed=seed,
                decision_point=at_decision,
                tokens_in=t_in,
                tokens_out=t_out,
                # The model's own choice, kept even when the harness substituted for it.
                proposed_action=agent.last_proposed_action,
                proposed_valid=agent.last_proposed_valid,
            )
        )
        if obs.done:
            break

    result.outcomes.append(
        Outcome(
            run_id=run_id,
            branch_id=None,
            task_id=task_id,
            arm=int(Intervention.T0_CONTINUE),  # a run is not one arm; per-step arms are in trace
            seed=seed,
            success=bool(obs.won),
            tokens_used=sum(r.tokens_in + r.tokens_out for r in result.trace),
            steps_used=len(result.trace),
        )
    )
    result.note = f"{n_interventions} intervention(s) at {len(result.trace)} steps"
    return result
