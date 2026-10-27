"""Settings load from .env, env vars win, and secrets never appear in output."""

import pytest

from si.settings import Settings, get_settings, load_env

SECRET = "super-secret-key-1234"


def _clear(monkeypatch):
    for name in (
        "LLM_MODE", "LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL",
        "WANDB_ENTITY", "WANDB_MODE", "HF_TOKEN",
    ):  # fmt: skip
        monkeypatch.delenv(name, raising=False)


def test_defaults(monkeypatch):
    _clear(monkeypatch)
    settings = Settings()
    assert settings.llm_mode == "replay"
    assert settings.hf_token_present is False


def test_invalid_mode_raises_with_guidance():
    with pytest.raises(ValueError, match="LLM_MODE must be one of"):
        Settings(llm_mode="turbo")


@pytest.mark.parametrize("mode", ["record", "replay", "mock"])
def test_valid_modes(mode):
    assert Settings(llm_mode=mode).llm_mode == mode


def test_env_vars_are_read(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("LLM_MODE", "mock")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setenv("HF_TOKEN", "hf_example")
    settings = get_settings()
    assert settings.llm_mode == "mock"
    assert settings.llm_model == "test-model"
    assert settings.hf_token_present is True


def test_env_file_is_loaded(monkeypatch, tmp_path):
    """A .env file supplies values that aren't already in the environment."""
    _clear(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text("LLM_MODE=mock\nLLM_MODEL=from-dotenv\n")
    monkeypatch.setattr("si.settings.repo_root", lambda: tmp_path)
    monkeypatch.setattr("si.settings._loaded", False, raising=False)
    load_env(override=True)
    assert get_settings().llm_model == "from-dotenv"


def test_real_env_wins_over_dotenv(monkeypatch, tmp_path):
    _clear(monkeypatch)
    (tmp_path / ".env").write_text("LLM_MODEL=from-dotenv\n")
    monkeypatch.setenv("LLM_MODEL", "from-environment")
    monkeypatch.setattr("si.settings.repo_root", lambda: tmp_path)
    monkeypatch.setattr("si.settings._loaded", False, raising=False)
    load_env()
    assert get_settings().llm_model == "from-environment"


def test_api_key_is_masked_in_repr_and_describe():
    settings = Settings(llm_api_key=SECRET)
    assert SECRET not in repr(settings)
    assert SECRET not in settings.describe()
    assert "****1234" in repr(settings)


def test_hf_token_value_is_never_stored(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("HF_TOKEN", SECRET)
    settings = get_settings()
    assert SECRET not in repr(settings)
    assert SECRET not in settings.describe()
    assert not hasattr(settings, "hf_token")


def test_short_secret_is_not_partially_revealed():
    assert "<set>" in repr(Settings(llm_api_key="abc"))


def test_unset_key_is_reported_clearly():
    assert "<not set>" in Settings().describe()


def test_require_live_server_explains_what_is_missing():
    with pytest.raises(ValueError, match="record mode needs"):
        Settings(llm_mode="record").require_live_server()
    with pytest.raises(ValueError, match="not 'record'"):
        Settings(llm_mode="mock").require_live_server()
    # Fully configured: no error.
    Settings(
        llm_mode="record", llm_base_url="http://localhost:8000/v1", llm_api_key=SECRET
    ).require_live_server()
