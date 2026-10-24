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
    assert LLMClient.from_env().chat(MESSAGES) == "ok"


def test_record_and_replay_are_not_implemented():
    for mode in ("record", "replay"):
        with pytest.raises(NotImplementedError):
            LLMClient(mode=mode).chat(MESSAGES)


def test_bad_mode():
    with pytest.raises(ValueError):
        LLMClient(mode="nope")
