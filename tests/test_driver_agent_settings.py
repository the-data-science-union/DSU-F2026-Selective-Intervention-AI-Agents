"""The study drivers must build their agents from the experiment's settings, not their own.

Background: both drivers used to construct `ReactAgent(seed=seed)` with no settings, so
`configs/config.yaml`'s `react:` block -- which holds the PREREGISTERED `show_admissible`
decision -- was never read on the collection path. The pilot path (`si.runner.experiments`)
did read it. The two agreed only because `ReactAgent`'s hard-coded defaults happened to match
the config, so a change to either would have silently desynchronised collection from the
operating point the calibration gate measured.

The branch case matters most: every arm at a branch point has to run under the same settings
as the baseline it branches from, or the paired comparison measures the settings difference
rather than the intervention.
"""

import pytest

import si.studies.driver as drv
from si.studies import _reference as ref


@pytest.fixture
def medium_task(monkeypatch):
    """A generated `medium` task, or skip.

    Game files are not committed, so CI and a fresh clone have none, and `list_tasks` raises
    rather than returning an empty list when the directory is absent. Same guard as
    `tests/test_rollout.py`.
    """
    pytest.importorskip("textworld")
    monkeypatch.setenv("LLM_MODE", "mock")
    monkeypatch.setenv("WANDB_MODE", "disabled")
    from si.env import list_tasks

    try:
        tasks = list_tasks("textworld", "medium")
    except (ValueError, FileNotFoundError):
        pytest.skip("no medium tasks generated; run `make data`")
    if not tasks:
        pytest.skip("no medium tasks generated; run `make data`")
    return tasks[0]


CONFIG = {"show_admissible": False, "max_history": 3, "temperature": 0.1, "max_tokens": 42}


def _spy(monkeypatch):
    """Record the settings of every agent the driver builds."""
    seen: list[dict] = []
    real = drv.ReactAgent

    class Spy(real):  # type: ignore[misc,valid-type]
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            seen.append(
                {
                    "show_admissible": self.show_admissible,
                    "max_history": self.max_history,
                    "temperature": self.temperature,
                    "max_tokens": self.max_tokens,
                }
            )

    monkeypatch.setattr(drv, "ReactAgent", Spy)
    return seen


def test_study_a_passes_settings_to_the_baseline_and_every_branch(monkeypatch, medium_task):
    seen = _spy(monkeypatch)
    drv.collect_study_a_task(
        medium_task,
        choose_branch_points=ref.ref_choose_branch_points,
        assign_arms=ref.ref_assign_arms,
        n_branch_points=1,
        seed=0,
        max_steps=4,
        agent_kwargs=CONFIG,
    )
    assert seen, "no agent was built"
    assert all(a == CONFIG for a in seen), f"settings differ across runs: {seen}"


def test_study_b_passes_settings(monkeypatch, medium_task):
    seen = _spy(monkeypatch)
    drv.collect_study_b_run(
        medium_task,
        is_decision_point=ref.ref_is_decision_point,
        sample_intervention=ref.ref_sample_intervention,
        p=0.5,
        cap=1,
        seed=0,
        max_steps=4,
        agent_kwargs=CONFIG,
    )
    assert seen, "no agent was built"
    assert all(a == CONFIG for a in seen)


def test_omitting_settings_keeps_the_agent_defaults(monkeypatch, medium_task):
    """Callers that pass nothing must behave exactly as before this parameter existed."""
    seen = _spy(monkeypatch)
    drv.collect_study_b_run(
        medium_task,
        is_decision_point=ref.ref_is_decision_point,
        sample_intervention=ref.ref_sample_intervention,
        seed=0,
        max_steps=4,
    )
    assert seen[0] == {
        "show_admissible": True,
        "max_history": 8,
        "temperature": 0.7,
        "max_tokens": 160,
    }


# --- per-step token accounting ---------------------------------------------------------------
#
# Regression: `_step_tokens` read the client's server-reported totals but subtracted a previous
# reading that could have come from `agent.stats` (the chars/4 estimate), or from a previous
# agent entirely -- each Study A branch builds a fresh one. The result was NEGATIVE per-step
# token counts and outcomes whose `tokens_used` summed to zero: structurally perfect rows with
# the cost column silently wrong, which is the failure mode this project keeps guarding against.
# Mock mode hit it on every step after the first, because the client stays at 0 there while the
# estimate climbs. H4 is defined at a matched token budget, so this column has to be right.


def test_tokens_are_never_negative_and_never_all_zero(monkeypatch, medium_task):
    """Every row carries a positive token count, in the mode that exposed the bug."""
    from si.studies import _reference as ref

    result = drv.collect_study_a_task(
        medium_task,
        choose_branch_points=ref.ref_choose_branch_points,
        assign_arms=ref.ref_assign_arms,
        n_branch_points=2,
        seed=0,
        max_steps=20,
    )

    per_step = [(r.tokens_in, r.tokens_out) for r in result.trace]
    assert per_step, "no trace rows"
    assert all(i >= 0 and o >= 0 for i, o in per_step), (
        f"negative token counts: {[x for x in per_step if x[0] < 0 or x[1] < 0][:3]}"
    )
    assert any(i > 0 for i, _ in per_step), "every row reported zero input tokens"

    # A continuation that ran steps must have cost something. Zero here is what made the
    # per-task cost figures wrong without anything raising.
    ran = [o for o in result.outcomes if o.steps_used > 0]
    assert ran, "no outcome ran any steps"
    assert all(o.tokens_used > 0 for o in ran), (
        f"{sum(1 for o in ran if o.tokens_used == 0)}/{len(ran)} outcomes used zero tokens"
    )


def test_per_step_tokens_are_a_delta_not_a_running_total(monkeypatch, medium_task):
    """A running total copied onto every row would grow with the step number."""
    from si.studies import _reference as ref

    result = drv.collect_study_a_task(
        medium_task,
        choose_branch_points=ref.ref_choose_branch_points,
        assign_arms=ref.ref_assign_arms,
        n_branch_points=1,
        seed=0,
        max_steps=20,
    )
    baseline = [r for r in result.trace if r.branch_id is None]
    if len(baseline) < 4:
        return  # too short to say anything
    first, last = baseline[0].tokens_in, baseline[-1].tokens_in
    # A prompt grows slowly with history, so the last step is larger -- but nowhere near the
    # multiple a running total would give.
    assert last < first * len(baseline), (
        f"tokens_in looks cumulative: step 1 = {first}, step {len(baseline)} = {last}"
    )


# --- steps_used is an absolute step count ----------------------------------------------------
#
# Reported by a member after his first full set: `steps_used >= 300` matched no capped
# continuation, so "did this run give up?" was unanswerable. `_run_branch` recorded
# `len(branch.trace)` -- the rows the continuation itself wrote -- while the loop stops at
# `step < max_steps` on the ABSOLUTE step number. A continuation branching at step 250 and
# running to the 300 cap wrote 50 rows and reported `steps_used = 50`.
#
# These tests assert the VALUE, not that the call returns. Every earlier test here checked
# only that collection ran, which all three of that member's findings passed.


def test_a_capped_continuation_reports_the_cap(monkeypatch, medium_task):
    """A continuation that never finishes reports max_steps, so capping is detectable."""
    from si.studies import _reference as ref

    cap = 25
    result = drv.collect_study_a_task(
        medium_task,
        choose_branch_points=ref.ref_choose_branch_points,
        assign_arms=ref.ref_assign_arms,
        n_branch_points=2,
        seed=0,
        max_steps=cap,
        agent_kwargs={},
    )
    conts = [o for o in result.outcomes if o.branch_id is not None]
    assert conts, "no continuations produced"
    lost = [o for o in conts if not o.success]
    if not lost:
        return  # every arm won inside the cap; nothing to assert about capping
    assert any(o.steps_used >= cap for o in lost), (
        "no losing continuation reports reaching the cap, so a capped run cannot be "
        f"identified: steps_used = {sorted(o.steps_used for o in lost)}, cap = {cap}"
    )
    assert all(o.steps_used <= cap for o in conts), (
        f"steps_used exceeds the cap: {[o.steps_used for o in conts if o.steps_used > cap]}"
    )


def test_baselines_are_distinguishable_from_t0_continuations(monkeypatch, medium_task):
    """`branch_id` separates the two, so an arm-only groupby can be corrected.

    A baseline is a whole run from step 0; a T0 continuation resumes from a branch point. Both
    carry arm 0, so without this column they pool into one number and bias the headline
    comparison.
    """
    from si.studies import _reference as ref

    result = drv.collect_study_a_task(
        medium_task,
        choose_branch_points=ref.ref_choose_branch_points,
        assign_arms=ref.ref_assign_arms,
        n_branch_points=2,
        seed=0,
        max_steps=20,
        agent_kwargs={},
    )
    baselines = [o for o in result.outcomes if o.branch_id is None]
    conts = [o for o in result.outcomes if o.branch_id is not None]
    assert len(baselines) == 1, f"expected exactly one baseline, got {len(baselines)}"
    assert baselines[0].arm == 0, "the baseline is recorded as arm 0, which is why this matters"
    assert conts, "no continuations produced"
    # The counts a member sees: arms must be balanced ONCE baselines are dropped.
    counts = {a: sum(1 for o in conts if o.arm == a) for a in {o.arm for o in conts}}
    assert len(set(counts.values())) == 1, (
        f"continuation arms are unbalanced {counts} -- a baseline is probably counted as T0"
    )


def test_mixed_usage_endpoint_does_not_inflate_per_step_tokens():
    """An endpoint that reports usage on SOME calls must not overstate the cost column.

    The regression above was only ever exercised in mock mode, where the client stays at 0
    for the whole run so the two sources never alternate. That made the suite's green
    uninformative about the bug its own comment describes: re-introducing the single-`prev`
    version left every test passing.

    This drives `_step_tokens` directly with a stub whose server reports usage on alternate
    steps -- the shape a vLLM config, a streaming endpoint or a proxy produces. With one
    shared `prev`, the estimate branch subtracts a *client* reading, goes negative, and the
    `max(..., 0)` guard re-reports the whole running estimate on every silent step, inflating
    the column 2-3x. H4 divides by this column, so an inflated cost silently changes the
    answer rather than raising.
    """

    class _Client:
        tokens_in = 0
        tokens_out = 0

    class _Stats:
        tokens_in = 0
        tokens_out = 0

    class _Agent:
        def __init__(self):
            self.client = _Client()
            self.stats = _Stats()

    agent = _Agent()
    prev = (
        agent.client.tokens_in,
        agent.client.tokens_out,
        agent.stats.tokens_in,
        agent.stats.tokens_out,
    )

    rows = []
    reported = 0
    for step in range(6):
        if step % 2 == 0:  # server reports usage on even steps only
            agent.client.tokens_in += 500
            agent.client.tokens_out += 100
            reported += 500
        agent.stats.tokens_in += 10  # estimate always climbs
        agent.stats.tokens_out += 22
        t_in, t_out, prev = drv._step_tokens(agent, prev)
        rows.append((t_in, t_out))

    assert all(a >= 0 and b >= 0 for a, b in rows), f"negative per-step tokens: {rows}"

    # The summed column must stay close to what the server actually charged. The single-`prev`
    # version returned 3060 against a true 1500 (2.0x); anything past a small fallback
    # allowance means the sources crossed again.
    total = sum(a for a, _ in rows)
    assert total <= reported * 1.2, (
        f"per-step tokens sum to {total} against {reported} reported by the server -- "
        "the two token sources are being mixed again"
    )
