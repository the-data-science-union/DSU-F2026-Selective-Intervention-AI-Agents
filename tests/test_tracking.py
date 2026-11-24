"""init_run() validates its arguments before it ever contacts W&B.

WANDB_MODE=disabled is set in conftest.py, so these tests never touch the network.
"""

import pytest

from si.tracking import init_run


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"project": "si-nope"}, "project must be one of"),
        ({"job_type": "nope"}, "job_type must be one of"),
        ({"team": "study-z"}, "team must be one of"),
    ],
)
def test_init_run_rejects_unknown_values(kwargs, match):
    args = {"team": "study-a", "person": "test", "desc": "smoke", **kwargs}
    with pytest.raises(ValueError, match=match):
        init_run(**args)


def test_init_run_names_and_tags_the_run():
    run = init_run(team="study-a", person="test", desc="smoke", tags=("wk2",))
    try:
        assert run.name == "study-a-test-smoke"
        assert set(run.tags) == {"study-a", "wk2"}
    finally:
        run.finish()


def test_init_run_accepts_the_deprecated_pod_argument():
    with pytest.warns(DeprecationWarning):
        run = init_run(pod="p5", person="test", desc="smoke")
    try:
        assert run.name == "study-b-test-smoke"
    finally:
        run.finish()


# --- tracking failure must never cost a run --------------------------------------------------
#
# `init_run` called `wandb.init` bare, so a bad key, no network or a wrong WANDB_BASE_URL
# raised `CommError: user is not logged in` and killed the caller's cell. In a collection
# notebook that is a member blocked before collecting anything, over a dashboard they do not
# need -- every row is written to results/ by the store, and the pull request is the hand-in.
# Reported by a member whose W&B key could not write to si-collection.


def test_init_run_degrades_when_wandb_raises(monkeypatch):
    """A tracking outage returns a stand-in run instead of raising."""
    import si.tracking as tracking

    def boom(**kwargs):
        raise RuntimeError("user is not logged in")

    monkeypatch.setattr(tracking.wandb, "init", boom)
    run = tracking.init_run(
        person="tester",
        desc="collection-set-1",
        team="study-a",
        project="si-collection",
        job_type="collect",
    )
    assert run is not None, "init_run returned None; callers do `run.log(...)`"
    # Everything a collection notebook calls on the run must be safe.
    run.log({"tasks_done": 1})
    run.summary["anything"] = 1
    run.finish()


def test_a_bad_project_still_raises(monkeypatch):
    """Validation is the caller's bug and must not be swallowed with the outage path.

    Silently writing collection runs into the wrong project is worse than stopping.
    """
    import pytest

    import si.tracking as tracking

    monkeypatch.setattr(tracking.wandb, "init", lambda **kw: object())
    with pytest.raises(ValueError):
        tracking.init_run(
            person="tester",
            desc="x",
            team="study-a",
            project="not-a-real-project",
            job_type="collect",
        )
