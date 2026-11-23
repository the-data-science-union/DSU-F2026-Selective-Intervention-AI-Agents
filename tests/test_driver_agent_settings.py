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
