"""`si.intro.start_run` is what every intro notebook calls, so it must never raise.

These tests run with W&B pointed at an unreachable host, which is the case that matters: a
member whose W&B is down still has to get through the whole notebook.
"""

import json

import pytest

from si.intro import start_run


@pytest.fixture
def offline(monkeypatch, tmp_path):
    """W&B unreachable, and outputs redirected into a temporary folder."""
    monkeypatch.setenv("WANDB_BASE_URL", "https://localhost:1")
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.setenv("SI_OUTPUTS_DIR", str(tmp_path / "outputs"))
    # `start_run` calls `load_env()`, which reads the developer's own `.env`. Mark it loaded so
    # that call cannot put a real key back and send a test run to the live server.
    monkeypatch.setattr("si.settings._loaded", True)
    return tmp_path / "outputs"


def test_start_run_survives_wandb_being_down(offline):
    run, log = start_run("tester", "00-test")
    assert run is not None
    assert log is not None


def test_log_writes_a_local_copy(offline):
    _, log = start_run("tester", "00-test")
    log({"alpha": 1.5, "beta": 2})

    saved = offline / "intro" / "00-test-tester.json"
    assert saved.is_file()
    assert json.loads(saved.read_text()) == {"alpha": 1.5, "beta": 2}


def test_filename_keeps_runs_from_different_people_apart(offline):
    _, log_a = start_run("ada", "00-test")
    log_a({"x": 1})
    _, log_b = start_run("grace", "00-test")
    log_b({"x": 2})

    folder = offline / "intro"
    assert {p.name for p in folder.glob("*.json")} == {
        "00-test-ada.json",
        "00-test-grace.json",
    }


def test_run_methods_are_safe_when_wandb_is_down(offline):
    run, _ = start_run("tester", "00-test")
    # A notebook calls these unconditionally; none may raise.
    run.log({"x": 1})
    run.log_artifact(object())
    run.finish()


def test_log_does_not_raise_on_unserializable_values(offline):
    _, log = start_run("tester", "00-test")
    log({"path": offline})  # a Path is not JSON-serializable by default
    saved = offline / "intro" / "00-test-tester.json"
    assert saved.is_file()


# --- pods: runs from one pod have to land together ----------------------------------------


def test_rejects_a_pod_name_that_is_not_a_team_code(offline):
    """`pod-a` is the folder-and-people name; the team code is the study it owns."""
    with pytest.raises(ValueError, match="study-a"):
        start_run("tester", "A9", team="pod-a")


@pytest.mark.parametrize("team", ["study-a", "study-b", "lead"])
def test_accepts_every_real_team_code(offline, team):
    run, _ = start_run("tester", "A9", team=team)
    assert run is not None


def test_team_codes_match_the_runner(offline):
    """`si.intro` must not grow its own idea of the teams."""
    from si.intro import TEAMS
    from si.runner.registry import TEAM_FOLDERS

    assert TEAMS == frozenset(TEAM_FOLDERS)


def test_group_defaults_to_team_and_task(offline, monkeypatch):
    """Two people in one pod on one task must get the same group without coordinating.

    The group is what collects a pod's runs side by side in W&B. It is computed, not typed, so
    nobody has to remember a name and nobody can typo it apart.
    """
    seen = []

    def fake_init_run(**kwargs):
        seen.append(kwargs)
        raise RuntimeError("stop before touching the network")

    monkeypatch.setenv("WANDB_API_KEY", "x" * 40)
    monkeypatch.setattr("si.tracking.init_run", fake_init_run)
    monkeypatch.setattr("wandb.login", lambda **_: True)

    start_run("tester", "A9-branch-points", team="study-a")
    start_run("risk-baseline", "A9-branch-points", team="study-a")
    start_run("sam", "B9-decision-points", team="study-b")

    assert seen[0]["group"] == "study-a-A9-branch-points"
    assert seen[1]["group"] == seen[0]["group"], "same pod, same task -> same group"
    assert seen[2]["group"] == "study-b-B9-decision-points"
    assert seen[2]["group"] != seen[0]["group"], "different pods must not share a group"

    # The team is also the run-name prefix and a tag, so a project filters down to one pod.
    assert seen[0]["team"] == "study-a"
    assert seen[2]["team"] == "study-b"


def test_an_explicit_group_wins(offline, monkeypatch):
    """A pod comparing runs across tasks can still name its own group."""
    seen = []

    def fake_init_run(**kwargs):
        seen.append(kwargs)
        raise RuntimeError("stop before touching the network")

    monkeypatch.setenv("WANDB_API_KEY", "x" * 40)
    monkeypatch.setattr("si.tracking.init_run", fake_init_run)
    monkeypatch.setattr("wandb.login", lambda **_: True)

    start_run("tester", "A9", team="study-a", group="estimator-comparison")
    assert seen[0]["group"] == "estimator-comparison"
