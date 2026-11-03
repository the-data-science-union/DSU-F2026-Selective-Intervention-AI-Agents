"""The runner: every run leaves a complete, reproducible record.

All of these run with WANDB_MODE=disabled (set in conftest), so nothing contacts W&B.
"""

import json

import pytest

textworld = pytest.importorskip("textworld")

from si.env.textworld_gen import Level, generate_level  # noqa: E402
from si.runner.core import run_experiment, run_name  # noqa: E402
from si.runner.registry import (  # noqa: E402
    TEAM_FOLDERS,
    list_builtins,
    resolve_entrypoint,
)

LEVEL = Level(
    name="runner", world_size=2, nb_objects=3, quest_length=2, seed_start=91000, n_tasks=2
)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """A temporary games dir and outputs dir, so a test run touches nothing real."""
    games_dir = tmp_path / "games"
    generate_level(LEVEL, games_dir=games_dir)
    monkeypatch.setenv("SI_GAMES_DIR", str(games_dir))
    monkeypatch.setenv("SI_OUTPUTS_DIR", str(tmp_path / "outputs"))
    monkeypatch.setenv("SI_DATA_DIR", str(tmp_path / "data"))
    return tmp_path


def _cfg(**overrides) -> dict:
    cfg = {
        "name": "test-smoke",
        "entrypoint": "env_smoke",
        "team": "lead",
        "person": "test",
        "seed": 0,
        "n_tasks": 2,
        "steps": 5,
        "env": {"name": "textworld", "split": "runner"},
        "wandb": {"project": "si-sandbox", "job_type": "eval"},
        "tags": [],
    }
    cfg.update(overrides)
    return cfg


def test_env_smoke_is_registered():
    assert "env_smoke" in list_builtins()


def test_run_name_uses_team_person_name():
    assert run_name(_cfg()) == "lead-test-test-smoke"
    assert run_name(_cfg(run_name="explicit")) == "explicit"


def test_legacy_pod_field_still_works_with_a_warning():
    """Old configs that say `pod: p3` keep running, mapped to the owning team."""
    cfg = _cfg()
    del cfg["team"]
    cfg["pod"] = "p3"
    with pytest.warns(DeprecationWarning, match="deprecated"):
        assert run_name(cfg) == "study-a-test-test-smoke"


def test_unknown_team_is_refused(workspace):
    with pytest.raises(ValueError, match="Unknown team"):
        run_experiment(_cfg(team="study-z"))


def test_run_produces_the_expected_metrics(workspace):
    metrics = run_experiment(_cfg())
    assert metrics["n_tasks"] == 2
    # The whole point of env_smoke: replay must reproduce every final state.
    assert metrics["replay_match_rate"] == 1.0
    assert metrics["steps_mean"] > 0


def test_run_folder_contains_the_full_record(workspace):
    run_experiment(_cfg())
    runs = list((workspace / "outputs").glob("*/*"))
    assert len(runs) == 1
    run_dir = runs[0]
    for filename in ("config.yaml", "meta.json", "run.log", "metrics.json"):
        assert (run_dir / filename).is_file(), filename

    meta = json.loads((run_dir / "meta.json").read_text())
    assert meta["status"] == "ok"
    assert meta["run_name"] == "lead-test-test-smoke"
    assert "git_commit" in meta
    assert "duration_seconds" in meta

    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["replay_match_rate"] == 1.0


def test_meta_never_contains_the_api_key(workspace, monkeypatch):
    secret = "totally-secret-value-9876"
    monkeypatch.setenv("LLM_API_KEY", secret)
    run_experiment(_cfg())
    run_dir = next(iter((workspace / "outputs").glob("*/*")))
    assert secret not in (run_dir / "meta.json").read_text()
    assert secret not in (run_dir / "run.log").read_text()


@pytest.mark.parametrize("missing", ["team", "person"])
def test_missing_team_or_person_is_refused_with_guidance(workspace, missing):
    cfg = _cfg()
    cfg[missing] = None
    with pytest.raises(ValueError, match=f"`{missing}` is not set"):
        run_experiment(cfg)


def test_missing_entrypoint_is_refused(workspace):
    cfg = _cfg()
    cfg["entrypoint"] = None
    with pytest.raises(ValueError, match="`entrypoint` is not set"):
        run_experiment(cfg)


def test_a_failing_experiment_is_recorded_then_reraised(workspace, tmp_path):
    script = tmp_path / "boom.py"
    script.write_text("def main(cfg, ctx):\n    raise RuntimeError('boom')\n")
    with pytest.raises(RuntimeError, match="boom"):
        run_experiment(_cfg(entrypoint=f"{script}:main"))

    run_dir = next(iter((workspace / "outputs").glob("*/*")))
    meta = json.loads((run_dir / "meta.json").read_text())
    assert meta["status"] == "failed"
    assert "boom" in meta["error"]


def test_experiment_must_return_a_dict(workspace, tmp_path):
    script = tmp_path / "wrong.py"
    script.write_text("def main(cfg, ctx):\n    return 42\n")
    with pytest.raises(TypeError, match="must return a dict"):
        run_experiment(_cfg(entrypoint=f"{script}:main"))


def test_team_script_is_loaded_by_file_path(workspace, tmp_path):
    """Team folders have hyphens, so entrypoints load by path rather than by import."""
    script = tmp_path / "exp.py"
    script.write_text("def main(cfg, ctx):\n    return {'from_team_script': True}\n")
    assert run_experiment(_cfg(entrypoint=f"{script}:main")) == {"from_team_script": True}


def test_unknown_entrypoint_lists_the_builtins():
    with pytest.raises(ValueError, match="Unknown entrypoint"):
        resolve_entrypoint("not_a_thing")


def test_missing_script_tells_you_how_to_create_one():
    with pytest.raises(FileNotFoundError, match="make new-exp"):
        resolve_entrypoint("pods/study-a/experiments/nope.py:main")


def test_missing_function_is_explained(tmp_path):
    script = tmp_path / "nofunc.py"
    script.write_text("x = 1\n")
    with pytest.raises(AttributeError, match="needs `def main"):
        resolve_entrypoint(f"{script}:main")


def test_every_team_code_maps_to_a_folder_under_pods():
    # The folders themselves are created on demand by `make new-exp`, so this checks the
    # mapping is well-formed rather than that the directories already exist.
    for code, folder in TEAM_FOLDERS.items():
        assert folder == f"pods/{code}", (code, folder)


def test_team_is_recorded_and_tagged(workspace):
    import json

    run_experiment(_cfg(team="study-b"))
    run_dir = next(iter((workspace / "outputs").glob("*/*")))
    assert json.loads((run_dir / "meta.json").read_text())["team"] == "study-b"
