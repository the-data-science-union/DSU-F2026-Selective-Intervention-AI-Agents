"""Build an agent by name, so the choice can live in a config file.

    agent: random   # needs no model: use this while building a study
    agent: llm      # the ReAct agent (si.agent.react.ReactAgent)

The `llm` agent takes its mode from `LLM_MODE`, so it works without a GPU:

    LLM_MODE=mock    scripted replies, no network. Tests, CI, and building study code.
    LLM_MODE=record  calls the server and caches every reply.
    LLM_MODE=replay  serves from the cache, no server needed.

That means `agent: llm` is testable today and does not wait on the GPU.

Owner: the lead. Due: Week 2 (random), Week 3 (llm).
"""

from si.agent.base import Agent

AGENT_NAMES = ("random", "llm")


def make_agent(name: str = "random", seed: int = 0, **kwargs) -> Agent:
    """Create an agent by name.

    Args:
        name: `"random"` or `"llm"`.
        seed: seed for the agent's own randomness.
        **kwargs: passed to the agent. For `llm`: `client`, `max_history`, `show_admissible`,
            `temperature`, `max_tokens`.

    Returns:
        An `Agent`.

    Raises:
        ValueError: on an unknown name.
    """
    if name == "random":
        from si.agent.random_agent import RandomAgent

        return RandomAgent(seed=seed, **kwargs)
    if name == "llm":
        from si.agent.react import ReactAgent

        return ReactAgent(seed=seed, **kwargs)
    raise ValueError(f"unknown agent {name!r}; expected one of {AGENT_NAMES}")
