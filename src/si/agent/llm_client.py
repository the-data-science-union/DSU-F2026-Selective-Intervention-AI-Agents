"""LLM client with record, replay and mock modes.

Owner: P1 Infrastructure (with the lead). Due: record/replay working by Week 3.

Every model call goes through this client so that runs are reproducible:

- **mock** — a scripted responder. No network. Used by tests, CI, and every pod task that is
  being built before the GPU exists.
- **record** — call the model server over HTTP and save `(model, messages, params, seed) ->
  response` into `llm_cache/`.
- **replay** — serve from that cache and never touch the network, so a recorded episode re-runs
  exactly on a laptop after the GPU is released.

Why replay matters for the research
-----------------------------------
The project's results have to be checkable after collection ends. A rented GPU is returned; a
model version changes; a server is reconfigured. If reproducing a number required the original
server, the numbers would not be reproducible at all. `replay` makes a finished experiment a
pure function of the repo plus the cache.

It also makes the analysis free: re-running Week 5's collection to fix a bug in Week 7 costs no
GPU time.

The cache key
-------------
`(model, messages, sampling params, seed)`, hashed. Anything that could change the reply is in
the key, so a cache hit is a genuine hit rather than a near-miss. A `replay` miss raises loudly
instead of silently calling the server or inventing a reply -- a silent fallback is how a
"reproduced" result quietly stops being reproduced.

The server protocol
-------------------
OpenAI-compatible `/chat/completions`, which is what vLLM serves. So the same client talks to
vLLM on a rented GPU, vLLM in a notebook, or any other compatible endpoint, and the agent cannot
tell the difference. That portability is why nobody on the team needs their own GPU.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from si.paths import get_paths
from si.settings import get_settings

MODES = ("record", "replay", "mock")

# The default mock reply. It must be a reply the ReAct parser accepts, or `LLM_MODE=mock`
# cannot run the agent at all -- the mode every pod task that is not gated on compute relies
# on. `look` is used because TextWorld offers it in essentially every state, so tier 1 of the
# parser (the exact Action line) hits rather than falling through to the random substitute.
DEFAULT_MOCK_REPLY = "Thought: I should get my bearings first.\nAction: look"

# Sampling parameters that are part of the cache key. Anything that changes the reply must be
# here, or a cache hit could return a response generated under different settings.
KEYED_PARAMS = ("temperature", "max_tokens", "top_p", "stop", "presence_penalty",
                "frequency_penalty")  # fmt: skip

DEFAULT_TIMEOUT = 120.0

# Attempts on a transient failure (timeout, 5xx, 429 "model busy"). Raise it with
# `LLM_RETRIES` for a long collection run: a shared hosted endpoint can stay overloaded for
# minutes, and the backoff below caps each wait at 30 s, so 3 attempts buys about a minute --
# not enough. A run that dies at task 60 of 66 has to be restarted (it resumes, but a member
# has to notice), so a collection is better off waiting than failing.
DEFAULT_RETRIES = int(os.environ.get("LLM_RETRIES", "3"))


class CacheMiss(KeyError):
    """Raised in replay mode when a request is not in the cache.

    Loud on purpose. The alternatives -- calling the server, or returning something plausible --
    would both turn a reproduction failure into a silent inconsistency.
    """


class LLMClient:
    """Chat client. The mode is `record`, `replay` or `mock`."""

    def __init__(
        self,
        mode: str = "mock",
        model: str = "mock",
        script: Sequence[str] = (DEFAULT_MOCK_REPLY,),
        base_url: str | None = None,
        api_key: str | None = None,
        cache_dir: Path | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        retries: int = DEFAULT_RETRIES,
    ):
        """Create a client.

        Args:
            mode: one of "record", "replay", "mock".
            model: model name sent to the server in record mode (unused in mock mode).
            script: mock mode only. Responses returned in order, cycling when exhausted.
                Defaults to a well-formed ReAct reply, because a mock whose output the agent
                cannot parse makes mock mode useless for the thing it exists for -- running
                the pipeline with no server. A bare "ok" used to be the default, and the
                collection notebook's own setup check (which asserts the reply contains an
                `Action:` line) rejected it.
            base_url: server address, e.g. `http://localhost:8000/v1`. Record mode only.
            api_key: server key. Record mode only. Never logged or printed.
            cache_dir: where record writes and replay reads. Defaults to `llm_cache/`.
            timeout: per-request timeout in seconds.
            retries: attempts on a transient error (timeout, 5xx, connection reset).

        Raises:
            ValueError: on an unknown mode or an empty script.
        """
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if not script:
            raise ValueError("script must contain at least one response")
        self.mode = mode
        self.model = model
        self._script = tuple(script)
        self._calls = 0
        self.base_url = (base_url or "").rstrip("/")
        self._api_key = api_key
        self.timeout = timeout
        self.retries = retries
        self.cache_dir = Path(cache_dir) if cache_dir else get_paths().llm_cache_dir

        # Counters, so a run can report its own cache behaviour.
        self.n_hits = 0
        self.n_writes = 0
        self.n_server_calls = 0
        self.tokens_in = 0
        self.tokens_out = 0

    @classmethod
    def from_env(cls) -> LLMClient:
        """Build a client from the project settings (see `.env.example`).

        Reads `LLM_MODE`, `LLM_MODEL`, `LLM_BASE_URL` and `LLM_API_KEY`. The key is never
        printed; `si.settings` masks it everywhere it is displayed.
        """
        settings = get_settings()
        return cls(
            mode=settings.llm_mode,
            model=settings.llm_model or "",
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
        )

    # ----------------------------------------------------------------------------------
    # The cache key
    # ----------------------------------------------------------------------------------

    def cache_key(self, messages: list[dict[str, str]], seed: int | None, params: dict) -> str:
        """Hash `(model, messages, keyed params, seed)` into a stable cache key.

        Sorted keys and a fixed separator, so the same request hashes identically across
        processes and Python versions.

        Args:
            messages: the chat messages.
            seed: the per-request seed.
            params: sampling parameters; only `KEYED_PARAMS` take part.

        Returns:
            A 32-character hex digest.
        """
        keyed = {k: params[k] for k in KEYED_PARAMS if k in params}
        payload = json.dumps(
            {"model": self.model, "messages": messages, "params": keyed, "seed": seed},
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:32]

    def _cache_path(self, key: str) -> Path:
        # Sharded by the first two hex chars: a 450,000-call Study A collection would otherwise
        # put half a million files in one directory, which is slow on every filesystem.
        return self.cache_dir / key[:2] / f"{key}.json"

    # ----------------------------------------------------------------------------------
    # The public call
    # ----------------------------------------------------------------------------------

    def chat(self, messages: list[dict[str, str]], seed: int | None = None, **params: Any) -> str:
        """Return the model's reply to `messages`.

        Args:
            messages: chat messages, each `{"role": ..., "content": ...}`.
            seed: per-request sampling seed, part of the cache key in record/replay.
            **params: sampling parameters, part of the cache key in record/replay.

        Returns:
            The reply text.

        Raises:
            CacheMiss: in replay mode, when the request was never recorded.
            RuntimeError: in record mode, when the server cannot be reached after `retries`.
        """
        if self.mode == "mock":
            reply = self._script[self._calls % len(self._script)]
            self._calls += 1
            return reply
        if self.mode == "record":
            return self._record(messages, seed, params)
        return self._replay(messages, seed, params)

    # ----------------------------------------------------------------------------------
    # record
    # ----------------------------------------------------------------------------------

    def _record(self, messages: list[dict[str, str]], seed: int | None, params: dict) -> str:
        """Call the server, save the response, and return it.

        An existing cache entry is reused rather than re-requested, so an interrupted
        collection can be resumed without paying for the work already done.
        """
        key = self.cache_key(messages, seed, params)
        path = self._cache_path(key)

        if path.is_file():
            self.n_hits += 1
            return self._read_entry(path)

        reply, usage = self._call_server(messages, seed, params)
        self.n_server_calls += 1
        self.tokens_in += usage.get("prompt_tokens", 0)
        self.tokens_out += usage.get("completion_tokens", 0)

        path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "key": key,
            "model": self.model,
            "messages": messages,
            "params": {k: params[k] for k in KEYED_PARAMS if k in params},
            "seed": seed,
            "response": reply,
            "usage": usage,
        }
        # Write to a temporary file then rename: an interrupted write would otherwise leave a
        # truncated JSON file that replay would fail to parse.
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(entry, indent=2))
        tmp.replace(path)
        self.n_writes += 1
        return reply

    def _call_server(
        self, messages: list[dict[str, str]], seed: int | None, params: dict
    ) -> tuple[str, dict]:
        """POST to an OpenAI-compatible `/chat/completions`, with retries.

        Raises:
            RuntimeError: if `base_url` is unset, or every attempt fails.
        """
        if not self.base_url:
            raise RuntimeError(
                "record mode needs LLM_BASE_URL. Set it in .env (see .env.example), or use "
                "LLM_MODE=mock to work without a server. See guide/compute.md."
            )
        try:
            import httpx
        except ImportError as exc:  # pragma: no cover - httpx ships with the project
            raise RuntimeError("record mode needs httpx: `uv pip install httpx`") from exc

        body: dict[str, Any] = {"model": self.model, "messages": messages}
        for name in KEYED_PARAMS:
            if name in params:
                body[name] = params[name]
        if seed is not None:
            body["seed"] = seed

        headers = {"Content-Type": "application/json"}
        key = self._api_key or os.environ.get("LLM_API_KEY")
        if key:
            headers["Authorization"] = f"Bearer {key}"

        url = f"{self.base_url}/chat/completions"
        last: Exception | None = None
        for attempt in range(self.retries):
            if attempt:
                # Back off between attempts. A tight retry loop against an overloaded server
                # makes the overload worse, and vLLM under a long queue returns 503 until it
                # drains. Capped at 30 s so a long `LLM_RETRIES` can wait out a hosted
                # endpoint's busy period without the wait growing unbounded.
                time.sleep(min(2.0**attempt, 30.0))
            try:
                response = httpx.post(url, json=body, headers=headers, timeout=self.timeout)
                # 429 is transient on a hosted endpoint and must be retried like a 5xx. A
                # shared model goes busy under load and answers `429 engine_overloaded`
                # ("Model busy, retry later"); without this branch that fell through to
                # raise_for_status() and killed a collection run outright. It ended one at
                # 60/66 tasks after ~1.8 h, with the endpoint healthy and the model served.
                #
                # A 429 for a real quota or rate limit retries here too and then raises with
                # the server's own message, which says which it was.
                if response.status_code >= 500 or response.status_code == 429:
                    detail = response.text[:200].replace("\n", " ")
                    last = RuntimeError(f"server returned {response.status_code}: {detail}")
                    continue
                response.raise_for_status()
                data = response.json()
                text = data["choices"][0]["message"]["content"]
                return text, data.get("usage", {})
            except Exception as exc:  # noqa: BLE001 - retried, then re-raised below
                last = exc
        raise RuntimeError(
            f"the model server at {self.base_url} failed after {self.retries} attempt(s): "
            f"{type(last).__name__}: {last}. Check that vLLM is running and that "
            f"LLM_BASE_URL and LLM_API_KEY match it (see guide/compute.md)."
        ) from last

    # ----------------------------------------------------------------------------------
    # replay
    # ----------------------------------------------------------------------------------

    def _replay(self, messages: list[dict[str, str]], seed: int | None, params: dict) -> str:
        """Return the cached response for this exact request.

        Raises:
            CacheMiss: when the request is not cached. Deliberately fatal: a silent fallback
                would mean a "reproduced" run was not actually reproduced.
        """
        key = self.cache_key(messages, seed, params)
        path = self._cache_path(key)
        if not path.is_file():
            raise CacheMiss(
                f"no cached response for key {key} (model={self.model!r}, seed={seed}). "
                f"Replay needs a cache recorded with identical model, messages, sampling "
                f"params and seed. Re-run with LLM_MODE=record to create it, or check that "
                f"LLM_MODEL matches the recording."
            )
        self.n_hits += 1
        return self._read_entry(path)

    def _read_entry(self, path: Path) -> str:
        entry = json.loads(path.read_text())
        usage = entry.get("usage") or {}
        self.tokens_in += usage.get("prompt_tokens", 0)
        self.tokens_out += usage.get("completion_tokens", 0)
        return entry["response"]

    # ----------------------------------------------------------------------------------
    # Reporting
    # ----------------------------------------------------------------------------------

    def stats(self) -> dict[str, int | str]:
        """Counters for the run log. Contains no secrets."""
        return {
            "mode": self.mode,
            "model": self.model,
            "cache_hits": self.n_hits,
            "cache_writes": self.n_writes,
            "server_calls": self.n_server_calls,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
        }
