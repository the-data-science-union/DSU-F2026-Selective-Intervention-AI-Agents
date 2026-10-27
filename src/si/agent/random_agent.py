"""An agent that picks a random valid command.

Why this exists: it needs no model and no GPU, so both study teams can build and test their
whole pipeline (branch points, randomized supervisors, trace logging, analysis) on a laptop
before any real agent runs exist. Switch to the real agent later by changing `agent` in the
config.

It is also a useful baseline: it shows what the environment gives you for free, so a real
agent's success rate can be read against it.

Owner: the lead. Due: Week 2.
"""

import random

from si.agent.base import Agent
from si.env.base import Observation

# Used when the environment offers no admissible commands, which should not normally happen.
FALLBACK_ACTION = "look"


class RandomAgent(Agent):
    """Picks uniformly at random from the admissible commands.

    Seeded, so an episode is reproducible: the same seed and the same environment give the same
    actions.
    """

    name = "random"

    def __init__(self, seed: int = 0):
        """Create the agent.

        Args:
            seed: seeds this agent's own generator, so it does not disturb global randomness.
        """
        self.seed = seed
        self._rng = random.Random(seed)

    def reset(self) -> None:
        """Restart the random sequence, so the next episode repeats exactly."""
        self._rng = random.Random(self.seed)

    def act(self, observation: Observation, history: list[str]) -> str:
        """Pick a uniformly random admissible command."""
        commands = observation.admissible_commands
        if not commands:
            return FALLBACK_ACTION
        return self._rng.choice(list(commands))
