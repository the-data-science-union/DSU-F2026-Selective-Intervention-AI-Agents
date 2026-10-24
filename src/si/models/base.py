"""The interface every effect estimator implements.

Owner: P3 Modeling. Due: merged by Week 3. From the T-learner to the PyTorch network, every
estimator implements it so the eval harness can score any of them the same way.
"""

from abc import ABC, abstractmethod
from typing import Any


class Estimator(ABC):
    """Estimates the per-arm effect of an intervention from randomized data."""

    @abstractmethod
    def fit(self, X: Any, T: Any, Y: Any, groups: Any) -> "Estimator":
        """Fit the estimator.

        Args:
            X: features of the state at the decision point, shape (n, d).
            T: the arm assigned at that state, shape (n,).
            Y: the outcome (1 = success, 0 = failure), shape (n,).
            groups: the task id of each row, used for task-level cross-fitting and clustering.

        Returns:
            self.
        """

    @abstractmethod
    def effect(self, X: Any) -> Any:
        """Estimate the effect of each non-baseline arm versus continuing (T0).

        Args:
            X: features, shape (n, d).

        Returns:
            Per-arm effect estimates (change in success probability), shape (n, number of arms - 1).
        """
