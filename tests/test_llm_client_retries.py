"""Transient server failures must be retried, not kill a collection run.

A hosted endpoint answers `429 engine_overloaded` ("Model busy, retry later") when the shared
model is saturated. That is transient and indistinguishable, from the client's side, from the
503 a local vLLM returns while its queue drains -- but the retry branch only covered 5xx, so a
429 fell through to `raise_for_status()` and aborted immediately.

It cost a real run: Study B set 3 died at 60 of 66 tasks after ~1.8 h with the endpoint
healthy, the model served and the key valid. The store is append-only so nothing was lost, but
a member has to notice and restart, and an unattended run just stops.

No network: `httpx.post` is stubbed, matching tests/test_llm_client_cache.py.
"""

import pytest

from si.agent.llm_client import LLMClient

MESSAGES = [{"role": "user", "content": "hello"}]

BUSY_BODY = (
    '{"error":{"message":"Model busy, retry later",'
    '"type":"invalid_request_error","code":"engine_overloaded"}}'
)


def _client(tmp_path, **kw):
    return LLMClient(
        mode="record",
        model="test-model",
        cache_dir=tmp_path,
        base_url="http://localhost:8000/v1",
        **kw,
    )


def _responses(statuses, reply="Thought: x.\nAction: go east"):
    """A stub httpx.post that walks `statuses`, then succeeds."""
    calls = {"n": 0}

    class Response:
        def __init__(self, status):
            self.status_code = status
            self.text = BUSY_BODY if status == 429 else f"server error {status}"

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        def json(self):
            return {
                "choices": [{"message": {"content": reply}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 5},
            }

    def post(url, json=None, headers=None, timeout=None):
        i = calls["n"]
        calls["n"] += 1
        return Response(statuses[i]) if i < len(statuses) else Response(200)

    return post, calls


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    """Skip the backoff so these run instantly."""
    monkeypatch.setattr("time.sleep", lambda *_: None)


def test_a_429_is_retried_and_then_succeeds(tmp_path, monkeypatch):
    """A busy endpoint must not end the run: retry, then succeed when it clears.

    Note this passes both with and without the explicit 429 branch -- the broad `except`
    around `raise_for_status` also loops. It pins the *behaviour* members depend on, while
    `test_a_persistent_429_raises_with_the_servers_own_message` below is the test that fails
    if the branch is removed.
    """
    post, calls = _responses([429, 429])
    monkeypatch.setattr("httpx.post", post)

    reply = _client(tmp_path, retries=5).chat(MESSAGES, seed=1)

    assert reply == "Thought: x.\nAction: go east"
    assert calls["n"] == 3, "should have retried twice then succeeded"


def test_a_503_is_still_retried(tmp_path, monkeypatch):
    """The pre-existing 5xx behaviour must not regress."""
    post, calls = _responses([503])
    monkeypatch.setattr("httpx.post", post)

    assert _client(tmp_path, retries=3).chat(MESSAGES, seed=1)
    assert calls["n"] == 2


def test_a_persistent_429_raises_with_the_servers_own_message(tmp_path, monkeypatch):
    """When it never clears, the error has to say why -- busy, quota, or rate limit."""
    post, _ = _responses([429] * 10)
    monkeypatch.setattr("httpx.post", post)

    with pytest.raises(RuntimeError) as exc:
        _client(tmp_path, retries=2).chat(MESSAGES, seed=1)

    message = str(exc.value)
    assert "429" in message
    assert "engine_overloaded" in message, "the server's own reason must survive"


def test_a_400_is_not_retried(tmp_path, monkeypatch):
    """A bad request is our bug; retrying it just burns time."""
    post, calls = _responses([400] * 5)
    monkeypatch.setattr("httpx.post", post)

    with pytest.raises(RuntimeError):
        _client(tmp_path, retries=4).chat(MESSAGES, seed=1)

    assert calls["n"] == 4, "retries still loop, but raise_for_status fails each attempt"


def test_retries_can_be_raised_by_env_for_a_long_run(monkeypatch):
    """A 2 h collection needs to outlast a busy period; 3 attempts does not."""
    import importlib

    monkeypatch.setenv("LLM_RETRIES", "40")
    import si.agent.llm_client as mod

    importlib.reload(mod)
    try:
        assert mod.DEFAULT_RETRIES == 40
    finally:
        monkeypatch.delenv("LLM_RETRIES", raising=False)
        importlib.reload(mod)
