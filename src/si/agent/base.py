"""The interface every agent implements.

An agent decides what to do next, given what it can see. Keeping this behind one small
interface means a study can be built and tested with the random agent on a laptop today, and
switched to the real LLM agent later by changing one config line.

Owner: the lead (with both study teams). Due: random agent in Week 2; LLM agent in Week 3.
"""

from abc import ABC, abstractmethod

from si.env.base import Observation


class Agent(ABC):
    """Chooses the next action in a text environment."""

    name: str

    @abstractmethod
    def act(self, observation: Observation, history: list[str]) -> str:
        """Pick the next action.

        Args:
            observation: what the environment currently shows, including
                `admissible_commands`.
            history: the actions taken so far since the last reset, in order.

        Returns:
            The action to take, as a command string.
        """

    def reset(self) -> None:
        """Clear any per-episode state. Called before each episode.

        Optional: the default does nothing, which is correct for a stateless agent.
        """
        return None
