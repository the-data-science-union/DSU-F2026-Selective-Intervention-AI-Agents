"""The interface every supervisor policy implements.

Owner: not yet assigned (see si.policy). Due: interface merged by Week 3; policies learned in
Week 8.
"""

from abc import ABC, abstractmethod
from typing import Any

from si.agent.interventions import Intervention


class Policy(ABC):
    """Chooses an intervention arm at a decision point."""

    @abstractmethod
    def decide(self, features: Any) -> Intervention:
        """Pick the arm for one decision point.

        Args:
            features: the trace features of the current state.

        Returns:
            The arm to apply. Intervention.T0_CONTINUE means leave the agent alone.
        """
