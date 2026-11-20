"""`make new-exp` scaffolding: creates both files, and never overwrites."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from new_experiment import main  # noqa: E402


@pytest.fixture
def fake_repo(tmp_path, monkeypatch):
    """A minimal repo layout with the two templates, so nothing real is touched."""
    (tmp_path / "configs" / "experiment").mkdir(parents=True)
    (tmp_path / "pods" / "study-a").mkdir(parents=True)
    (tmp_path / "configs" / "experiment" / "_template.yaml").write_text(
        "name: FILL_ME\n"
        "entrypoint: FILL_ME\n"
        "team: FILL_ME # study-a | study-b | lead\n"
        "person: FILL_ME # your first name, lowercase\n"
    )
    (tmp_path / "pods" / "_experiment_template.py").write_text(
        "def main(cfg, ctx):\n    return {}\n"
    )
    monkeypatch.setattr("new_experiment.repo_root", lambda: tmp_path)
    return tmp_path


def test_creates_config_and_script(fake_repo, capsys):
    assert main(["--team", "study-a", "--person", "tester", "--name", "branch_points"]) == 0
    config = fake_repo / "configs" / "experiment" / "study-a" / "branch_points.yaml"
    script = fake_repo / "pods" / "study-a" / "experiments" / "branch_points.py"
    assert config.is_file()
    assert script.is_file()

    text = config.read_text()
    assert "name: branch_points" in text
    assert "team: study-a" in text
    assert "person: tester" in text
    assert "entrypoint: pods/study-a/experiments/branch_points.py:main" in text
    assert "FILL_ME" not in text


def test_deprecated_pod_code_maps_to_a_team(fake_repo):
    """`make new-exp POD=p3` keeps working, writing into the study-a team folder."""
    with pytest.warns(DeprecationWarning):
        assert main(["--team", "p3", "--person", "tester", "--name", "legacy"]) == 0
    assert (fake_repo / "configs" / "experiment" / "study-a" / "legacy.yaml").is_file()


def test_unknown_team_is_rejected(fake_repo, capsys):
    assert main(["--team", "study-z", "--person", "tester", "--name", "x"]) == 1
    assert "Unknown team" in capsys.readouterr().err


def test_refuses_to_overwrite(fake_repo, capsys):
    main(["--team", "study-a", "--person", "tester", "--name", "dup"])
    capsys.readouterr()
    assert main(["--team", "study-a", "--person", "tester", "--name", "dup"]) == 1
    assert "Refusing to overwrite" in capsys.readouterr().err


def test_rejects_bad_names(fake_repo):
    assert main(["--team", "study-a", "--person", "tester", "--name", "Bad-Name"]) == 1
    assert main(["--team", "study-a", "--person", "Maya", "--name", "ok_name"]) == 1
