"""LLM client with record, replay and mock modes.

Owner: P1 Infrastructure (with the lead). Due: record/replay working by Week 3.

Every model call goes through this client so that runs are reproducible:
- record: call the model server and save (model, messages, sampling params, seed) -> response.
- replay: return saved responses, so a recorded episode re-runs exactly with no server.
- mock: a tiny scripted responder for tests and CI. This is the only mode implemented so far.
"""

from collections.abc import Sequence
from typing import Any

from si.settings import get_settings

MODES = ("record", "replay", "mock")


class LLMClient:
    """Chat client. The mode is `record`, `replay` or `mock`."""

    def __init__(self, mode: str = "mock", model: str = "mock", script: Sequence[str] = ("ok",)):
        """Create a client.

        Args:
            mode: one of "record", "replay", "mock".
            model: model name sent to the server in record mode (unused in mock mode).
            script: mock mode only. Responses returned in order, cycling when exhausted.
        """
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if not script:
            raise ValueError("script must contain at least one response")
        self.mode = mode
        self.model = model
        self._script = tuple(script)
        self._calls = 0

    @classmethod
    def from_env(cls) -> "LLMClient":
        """Build a client from the project settings (LLM_MODE, LLM_MODEL; see .env.example)."""
        settings = get_settings()
        return cls(mode=settings.llm_mode, model=settings.llm_model or "")

    def chat(self, messages: list[dict[str, str]], seed: int | None = None, **params: Any) -> str:
        """Return the model's reply to `messages`.

        Args:
            messages: chat messages, each {"role": ..., "content": ...}.
            seed: per-request sampling seed, part of the cache key in record/replay.
            **params: sampling parameters, part of the cache key in record/replay.

        Returns:
            The reply text.
        """
        if self.mode == "mock":
            reply = self._script[self._calls % len(self._script)]
            self._calls += 1
            return reply
        if self.mode == "record":
            return self._record(messages, seed, params)
        return self._replay(messages, seed, params)

    def _record(self, messages: list[dict[str, str]], seed: int | None, params: dict) -> str:
        """Call the model server and save the response to the cache.

        Contract: key = (model, messages, sampling params, seed); needs LLM_BASE_URL and
        LLM_API_KEY. Owned by P1 with the lead, due Week 3.
        """
        raise NotImplementedError("record mode: owned by P1 with the lead, due Week 3")

    def _replay(self, messages: list[dict[str, str]], seed: int | None, params: dict) -> str:
        """Return the cached response for the same key; fail loudly on a cache miss.

        Contract: needs no server, so a recorded episode re-runs exactly on any machine.
        Owned by P1 with the lead, due Week 3.
        """
        raise NotImplementedError("replay mode: owned by P1 with the lead, due Week 3")
