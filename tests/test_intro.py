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
