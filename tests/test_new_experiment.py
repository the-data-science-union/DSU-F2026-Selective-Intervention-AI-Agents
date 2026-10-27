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
    (tmp_path / "pods" / "p3-modeling").mkdir(parents=True)
    (tmp_path / "configs" / "experiment" / "_template.yaml").write_text(
        "name: FILL_ME\n"
        "entrypoint: FILL_ME\n"
        "pod: FILL_ME # p1 | p2 | p3 | p4 | p5 | lead\n"
        "person: FILL_ME # your first name, lowercase\n"
    )
    (tmp_path / "pods" / "_experiment_template.py").write_text(
        "def main(cfg, ctx):\n    return {}\n"
    )
    monkeypatch.setattr("new_experiment.repo_root", lambda: tmp_path)
    return tmp_path


def test_creates_config_and_script(fake_repo, capsys):
    assert main(["--pod", "p3", "--person", "maya", "--name", "xlearner_v1"]) == 0
    config = fake_repo / "configs" / "experiment" / "p3" / "xlearner_v1.yaml"
    script = fake_repo / "pods" / "p3-modeling" / "experiments" / "xlearner_v1.py"
    assert config.is_file()
    assert script.is_file()

    text = config.read_text()
    assert "name: xlearner_v1" in text
    assert "pod: p3" in text
    assert "person: maya" in text
    assert "entrypoint: pods/p3-modeling/experiments/xlearner_v1.py:main" in text
    assert "FILL_ME" not in text


def test_refuses_to_overwrite(fake_repo, capsys):
    main(["--pod", "p3", "--person", "maya", "--name", "dup"])
    capsys.readouterr()
    assert main(["--pod", "p3", "--person", "maya", "--name", "dup"]) == 1
    assert "Refusing to overwrite" in capsys.readouterr().err


def test_rejects_bad_names(fake_repo):
    assert main(["--pod", "p3", "--person", "maya", "--name", "Bad-Name"]) == 1
    assert main(["--pod", "p3", "--person", "Maya", "--name", "ok_name"]) == 1
