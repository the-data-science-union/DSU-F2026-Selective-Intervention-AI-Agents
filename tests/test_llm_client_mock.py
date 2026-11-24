import pytest

from si.agent.llm_client import LLMClient

MESSAGES = [{"role": "user", "content": "hi"}]


def test_mock_is_deterministic():
    a = LLMClient(mode="mock", script=["look", "take apple"])
    b = LLMClient(mode="mock", script=["look", "take apple"])
    assert [a.chat(MESSAGES) for _ in range(3)] == [b.chat(MESSAGES) for _ in range(3)]
    assert a.chat(MESSAGES) == "take apple"  # cycles through the script


def test_from_env_mock(monkeypatch):
    monkeypatch.setenv("LLM_MODE", "mock")
    assert "Action: look" in LLMClient.from_env().chat(MESSAGES)


def test_replay_raises_a_cache_miss_rather_than_not_implemented(tmp_path):
    """Replay is implemented now, so an unrecorded request is a miss, not a missing feature.

    Full record/replay coverage is in `tests/test_llm_client_cache.py`.
    """
    from si.agent.llm_client import CacheMiss

    with pytest.raises(CacheMiss):
        LLMClient(mode="replay", cache_dir=tmp_path).chat(MESSAGES)


def test_record_without_a_server_address_says_so(tmp_path):
    """Record is implemented; without LLM_BASE_URL it explains what to set."""
    with pytest.raises(RuntimeError, match="LLM_BASE_URL"):
        LLMClient(mode="record", cache_dir=tmp_path).chat(MESSAGES)


def test_bad_mode():
    with pytest.raises(ValueError):
        LLMClient(mode="nope")
