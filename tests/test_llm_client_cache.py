"""Tests for the record/replay cache.

Replay is what makes a finished experiment reproducible after the rented GPU is returned. The
property these tests protect: a recorded run re-runs byte for byte with no server, and a request
that was never recorded fails loudly rather than quietly returning something plausible.

No network. `record` is exercised against a stub transport, so these run in CI.
"""

import json

import pytest

from si.agent.llm_client import KEYED_PARAMS, CacheMiss, LLMClient

MESSAGES = [{"role": "user", "content": "hello"}]


def _client(mode, tmp_path, **kw):
    return LLMClient(mode=mode, model="test-model", cache_dir=tmp_path, **kw)


def _seed_cache(tmp_path, client, messages, seed, params, response):
    """Write a cache entry the way `record` would."""
    key = client.cache_key(messages, seed, params)
    path = tmp_path / key[:2] / f"{key}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "key": key, "model": client.model, "messages": messages,
        "params": {k: params[k] for k in KEYED_PARAMS if k in params},
        "seed": seed, "response": response,
        "usage": {"prompt_tokens": 11, "completion_tokens": 7},
    }))  # fmt: skip
    return key


# --------------------------------------------------------------------------------------
# mock mode
# --------------------------------------------------------------------------------------


def test_mock_mode_cycles_its_script():
    client = LLMClient(mode="mock", script=("a", "b"))
    assert [client.chat(MESSAGES) for _ in range(4)] == ["a", "b", "a", "b"]


def test_mock_mode_needs_no_network_or_cache():
    client = LLMClient(mode="mock")
    assert "Action: look" in client.chat(MESSAGES)


def test_an_unknown_mode_raises():
    with pytest.raises(ValueError, match="mode must be one of"):
        LLMClient(mode="telepathy")


def test_an_empty_script_raises():
    with pytest.raises(ValueError, match="at least one response"):
        LLMClient(mode="mock", script=())


# --------------------------------------------------------------------------------------
# The cache key
# --------------------------------------------------------------------------------------


def test_the_same_request_hashes_the_same(tmp_path):
    c = _client("replay", tmp_path)
    a = c.cache_key(MESSAGES, 1, {"temperature": 0.7})
    b = c.cache_key(MESSAGES, 1, {"temperature": 0.7})
    assert a == b


def test_a_different_seed_changes_the_key(tmp_path):
    """The ground-truth subset runs 8 seeds per state; they must not collide."""
    c = _client("replay", tmp_path)
    assert c.cache_key(MESSAGES, 1, {}) != c.cache_key(MESSAGES, 2, {})


def test_different_messages_change_the_key(tmp_path):
    c = _client("replay", tmp_path)
    other = [{"role": "user", "content": "goodbye"}]
    assert c.cache_key(MESSAGES, 1, {}) != c.cache_key(other, 1, {})


@pytest.mark.parametrize("param", KEYED_PARAMS)
def test_every_keyed_sampling_param_changes_the_key(tmp_path, param):
    """A param that changed the reply but not the key would make replay return a stale answer."""
    c = _client("replay", tmp_path)
    base = c.cache_key(MESSAGES, 1, {})
    assert c.cache_key(MESSAGES, 1, {param: 0.5}) != base


def test_an_unkeyed_param_does_not_change_the_key(tmp_path):
    """Params that cannot change the reply must not fragment the cache."""
    c = _client("replay", tmp_path)
    base = c.cache_key(MESSAGES, 1, {"temperature": 0.7})
    assert c.cache_key(MESSAGES, 1, {"temperature": 0.7, "user": "alice"}) == base


def test_the_model_name_is_part_of_the_key(tmp_path):
    a = LLMClient(mode="replay", model="qwen", cache_dir=tmp_path)
    b = LLMClient(mode="replay", model="llama", cache_dir=tmp_path)
    assert a.cache_key(MESSAGES, 1, {}) != b.cache_key(MESSAGES, 1, {})


# --------------------------------------------------------------------------------------
# replay
# --------------------------------------------------------------------------------------


def test_replay_returns_the_recorded_response(tmp_path):
    c = _client("replay", tmp_path)
    _seed_cache(tmp_path, c, MESSAGES, 1, {"temperature": 0.7}, "Thought: x.\nAction: go east")
    assert c.chat(MESSAGES, seed=1, temperature=0.7) == "Thought: x.\nAction: go east"
    assert c.n_hits == 1


def test_replay_raises_on_a_miss_rather_than_inventing_a_reply(tmp_path):
    """The most important test in this file.

    A silent fallback would mean a "reproduced" result was not reproduced, and nothing would
    say so.
    """
    c = _client("replay", tmp_path)
    with pytest.raises(CacheMiss) as excinfo:
        c.chat(MESSAGES, seed=1)
    assert "no cached response" in str(excinfo.value)


def test_a_replay_miss_message_says_how_to_fix_it(tmp_path):
    c = _client("replay", tmp_path)
    with pytest.raises(CacheMiss, match="LLM_MODE=record"):
        c.chat(MESSAGES, seed=1)


def test_replay_never_touches_the_network(tmp_path, monkeypatch):
    c = _client("replay", tmp_path)
    _seed_cache(tmp_path, c, MESSAGES, 1, {}, "cached")

    def explode(*a, **k):
        raise AssertionError("replay mode must not make a network call")

    monkeypatch.setattr("httpx.post", explode)
    assert c.chat(MESSAGES, seed=1) == "cached"


def test_replay_accumulates_token_counts(tmp_path):
    c = _client("replay", tmp_path)
    _seed_cache(tmp_path, c, MESSAGES, 1, {}, "cached")
    c.chat(MESSAGES, seed=1)
    assert c.tokens_in == 11
    assert c.tokens_out == 7


# --------------------------------------------------------------------------------------
# record
# --------------------------------------------------------------------------------------


def _stub_post(reply="Thought: x.\nAction: go east", status=200, calls=None):
    class Response:
        status_code = status

        def raise_for_status(self):
            if status >= 400:
                raise RuntimeError(f"HTTP {status}")

        def json(self):
            return {
                "choices": [{"message": {"content": reply}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 5},
            }

    def post(url, json=None, headers=None, timeout=None):
        if calls is not None:
            calls.append({"url": url, "json": json, "headers": headers})
        return Response()

    return post


def test_record_calls_the_server_and_writes_the_cache(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr("httpx.post", _stub_post(calls=calls))
    c = _client("record", tmp_path, base_url="http://localhost:8000/v1", api_key="secret")

    reply = c.chat(MESSAGES, seed=1, temperature=0.7)

    assert reply == "Thought: x.\nAction: go east"
    assert c.n_server_calls == 1
    assert c.n_writes == 1
    assert len(list(tmp_path.rglob("*.json"))) == 1


def test_a_recorded_run_replays_identically(tmp_path, monkeypatch):
    """The end-to-end property: record once, then reproduce with no server."""
    monkeypatch.setattr("httpx.post", _stub_post(reply="Thought: a.\nAction: look"))
    rec = _client("record", tmp_path, base_url="http://localhost:8000/v1")
    recorded = rec.chat(MESSAGES, seed=42, temperature=0.7)

    def explode(*a, **k):
        raise AssertionError("replay must not call the server")

    monkeypatch.setattr("httpx.post", explode)
    rep = _client("replay", tmp_path)
    assert rep.chat(MESSAGES, seed=42, temperature=0.7) == recorded


def test_record_reuses_an_existing_entry_instead_of_paying_again(tmp_path, monkeypatch):
    """So an interrupted collection can resume without re-buying the work already done."""
    calls = []
    monkeypatch.setattr("httpx.post", _stub_post(calls=calls))
    c = _client("record", tmp_path, base_url="http://localhost:8000/v1")
    c.chat(MESSAGES, seed=1)
    c.chat(MESSAGES, seed=1)
    assert len(calls) == 1
    assert c.n_hits == 1


def test_record_sends_the_model_messages_and_seed(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr("httpx.post", _stub_post(calls=calls))
    c = _client("record", tmp_path, base_url="http://localhost:8000/v1")
    c.chat(MESSAGES, seed=9, temperature=0.3, max_tokens=160)

    body = calls[0]["json"]
    assert body["model"] == "test-model"
    assert body["messages"] == MESSAGES
    assert body["seed"] == 9
    assert body["temperature"] == 0.3
    assert body["max_tokens"] == 160


def test_record_sends_the_key_as_a_bearer_header(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr("httpx.post", _stub_post(calls=calls))
    c = _client("record", tmp_path, base_url="http://localhost:8000/v1", api_key="shhh")
    c.chat(MESSAGES, seed=1)
    assert calls[0]["headers"]["Authorization"] == "Bearer shhh"


def test_record_without_a_base_url_says_what_to_do(tmp_path):
    c = _client("record", tmp_path)
    with pytest.raises(RuntimeError, match="LLM_BASE_URL"):
        c.chat(MESSAGES, seed=1)


def test_record_retries_then_fails_with_a_useful_message(tmp_path, monkeypatch):
    def always_fail(*a, **k):
        raise OSError("connection reset")

    monkeypatch.setattr("httpx.post", always_fail)
    monkeypatch.setattr("time.sleep", lambda s: None)
    c = _client("record", tmp_path, base_url="http://localhost:8000/v1", retries=3)

    with pytest.raises(RuntimeError, match="failed after 3 attempt"):
        c.chat(MESSAGES, seed=1)


def test_a_failed_record_writes_no_cache_entry(tmp_path, monkeypatch):
    """A cached failure would poison every later replay of that key."""
    monkeypatch.setattr("httpx.post", lambda *a, **k: (_ for _ in ()).throw(OSError("down")))
    monkeypatch.setattr("time.sleep", lambda s: None)
    c = _client("record", tmp_path, base_url="http://localhost:8000/v1", retries=1)
    with pytest.raises(RuntimeError):
        c.chat(MESSAGES, seed=1)
    assert list(tmp_path.rglob("*.json")) == []


def test_the_cache_is_sharded_so_one_directory_never_holds_everything(tmp_path, monkeypatch):
    """Study A could record ~450,000 calls; one flat directory would be unusably slow."""
    monkeypatch.setattr("httpx.post", _stub_post())
    c = _client("record", tmp_path, base_url="http://localhost:8000/v1")
    for i in range(5):
        c.chat([{"role": "user", "content": f"m{i}"}], seed=i)

    files = list(tmp_path.rglob("*.json"))
    assert len(files) == 5
    for f in files:
        assert f.parent != tmp_path, "cache entries must live in a shard directory"
        assert len(f.parent.name) == 2


def test_no_temporary_files_are_left_behind(tmp_path, monkeypatch):
    monkeypatch.setattr("httpx.post", _stub_post())
    c = _client("record", tmp_path, base_url="http://localhost:8000/v1")
    c.chat(MESSAGES, seed=1)
    assert list(tmp_path.rglob("*.tmp")) == []


# --------------------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------------------


def test_stats_never_contain_the_api_key(tmp_path):
    c = _client("record", tmp_path, base_url="http://x/v1", api_key="super-secret-value")
    assert "super-secret-value" not in json.dumps(c.stats())


def test_stats_report_the_mode_and_counters(tmp_path):
    c = _client("replay", tmp_path)
    stats = c.stats()
    assert stats["mode"] == "replay"
    assert stats["cache_hits"] == 0
