"""Build an agent by name, so the choice can live in a config file.

    agent: random   # needs no model: use this while building a study
    agent: llm      # the real ReAct agent (not built yet)

Owner: the lead. Due: Week 2.
"""

from si.agent.base import Agent

AGENT_NAMES = ("random", "llm")


def make_agent(name: str = "random", seed: int = 0, **kwargs) -> Agent:
    """Create an agent by name.

    Args:
        name: `"random"` or `"llm"`.
        seed: seed for the agent's own randomness.
        **kwargs: passed to the agent.

    Returns:
        An `Agent`.
    """
    if name == "random":
        from si.agent.random_agent import RandomAgent

        return RandomAgent(seed=seed, **kwargs)
    if name == "llm":
        raise NotImplementedError(
            "The LLM agent loop is not built yet (owned by the lead, due Week 3). "
            "Use `agent: random` to build and test study code in the meantime."
        )
    raise ValueError(f"unknown agent {name!r}; expected one of {AGENT_NAMES}")
