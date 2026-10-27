"""Paths resolve from the repo, and every directory can be overridden by an env var."""

from pathlib import Path

from si.paths import ENV_OVERRIDES, describe, ensure_dirs, get_paths, repo_root


def test_repo_root_contains_pyproject():
    assert (repo_root() / "pyproject.toml").is_file()


def test_defaults_are_under_the_repo():
    paths = get_paths()
    root = repo_root()
    assert paths.config_dir == root / "configs"
    assert paths.data_dir == root / "data"
    assert paths.raw_dir == paths.data_dir / "raw"
    assert paths.sim_dir == paths.data_dir / "sim"
    assert paths.artifact_dir == paths.data_dir / "artifacts"
    assert paths.games_dir == root / "tw_games"
    assert paths.llm_cache_dir == root / "llm_cache"
    assert paths.outputs_dir == root / "outputs"


def test_env_vars_override_paths(monkeypatch, tmp_path):
    monkeypatch.setenv("SI_DATA_DIR", str(tmp_path / "d"))
    monkeypatch.setenv("SI_GAMES_DIR", str(tmp_path / "g"))
    monkeypatch.setenv("SI_OUTPUTS_DIR", str(tmp_path / "o"))
    monkeypatch.setenv("SI_LLM_CACHE_DIR", str(tmp_path / "c"))
    monkeypatch.setenv("ALFWORLD_DATA", str(tmp_path / "a"))

    paths = get_paths()
    assert paths.data_dir == (tmp_path / "d").resolve()
    # Derived directories follow the override.
    assert paths.raw_dir == (tmp_path / "d").resolve() / "raw"
    assert paths.games_dir == (tmp_path / "g").resolve()
    assert paths.outputs_dir == (tmp_path / "o").resolve()
    assert paths.llm_cache_dir == (tmp_path / "c").resolve()
    assert paths.alfworld_data == (tmp_path / "a").resolve()


def test_overrides_are_read_at_call_time(monkeypatch, tmp_path):
    before = get_paths().data_dir
    monkeypatch.setenv("SI_DATA_DIR", str(tmp_path))
    assert get_paths().data_dir != before


def test_ensure_dirs_creates_them(monkeypatch, tmp_path):
    monkeypatch.setenv("SI_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("SI_GAMES_DIR", str(tmp_path / "games"))
    monkeypatch.setenv("SI_OUTPUTS_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("SI_LLM_CACHE_DIR", str(tmp_path / "cache"))

    paths = ensure_dirs()
    for name in paths.WRITABLE:
        assert getattr(paths, name).is_dir(), name


def test_describe_lists_every_path_and_its_source(monkeypatch, tmp_path):
    monkeypatch.setenv("SI_DATA_DIR", str(tmp_path))
    text = describe()
    for name in ENV_OVERRIDES:
        assert name in text, name
    assert "SI_DATA_DIR" in text  # the override is reported as the source
    assert "Colab:" in text


def test_describe_marks_unset_overrides_as_default(monkeypatch):
    monkeypatch.delenv("SI_GAMES_DIR", raising=False)
    assert "default" in describe()


def test_paths_are_absolute():
    paths = get_paths()
    for name in paths.WRITABLE:
        assert Path(getattr(paths, name)).is_absolute(), name
