"""The one interface all agent and study code uses to talk to an environment.

**Why replay works.** The project's checkpoint mechanism is replay by action prefix: to restore
any earlier state, we reset the environment and re-apply the actions taken up to that point.
This is exact, not approximate, because the underlying game engines (TextWorld, ALFWorld) are
deterministic given the game file: the same actions from the same start always produce the same
state. That is what lets Study A clone a run at a branch point and give each copy a different
intervention, with every arm starting from an identical state.

Randomness in a run comes from the language model, not the environment, which is why the LLM
client caches responses by seed (see `si.agent.llm_client`).

Owner: the lead (with P1 Infrastructure). Due: before Week 2, with a passing replay test.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Observation:
    """What the agent sees after a reset or a step."""

    text: str
    admissible_commands: list[str]
    objective: str
    score: float
    won: bool
    lost: bool
    done: bool
    step: int
    info: dict = field(default_factory=dict)


class TextEnv(ABC):
    """A replayable, deterministic text environment.

    Subclasses wrap one task (one game file). Switching between TextWorld and ALFWorld is a
    config change, because every study talks to this interface instead of a specific library.
    """

    name: str
    task_id: str

    @abstractmethod
    def reset(self) -> Observation:
        """Start the task from the beginning and return the first observation."""

    @abstractmethod
    def step(self, action: str) -> Observation:
        """Apply one action and return the resulting observation."""

    @property
    @abstractmethod
    def history(self) -> list[str]:
        """The actions taken since the last reset, in order."""

    @abstractmethod
    def close(self) -> None:
        """Release the underlying environment."""

    def replay(self, actions: list[str]) -> Observation:
        """Reset, then re-apply `actions` in order, returning the final observation.

        This is how any earlier state is restored: deterministic re-execution of the action
        prefix. The default implementation works for every deterministic environment, so
        subclasses rarely need to override it.
        """
        observation = self.reset()
        for action in actions:
            observation = self.step(action)
        return observation

    def __enter__(self) -> "TextEnv":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
