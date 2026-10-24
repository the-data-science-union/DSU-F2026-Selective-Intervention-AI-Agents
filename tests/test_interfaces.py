import pytest

from si.agent.interventions import OPTIONAL_ARMS, Intervention
from si.models.base import Estimator
from si.policy.base import Policy


def test_abstract_classes_cannot_be_instantiated():
    with pytest.raises(TypeError):
        Estimator()
    with pytest.raises(TypeError):
        Policy()


def test_trivial_subclasses_work():
    class ZeroEstimator(Estimator):
        def fit(self, X, T, Y, groups):
            return self

        def effect(self, X):
            return [[0.0] for _ in X]

    class NeverPolicy(Policy):
        def decide(self, features):
            return Intervention.T0_CONTINUE

    assert ZeroEstimator().fit([[1]], [0], [1], ["t1"]).effect([[1]]) == [[0.0]]
    assert NeverPolicy().decide({}) is Intervention.T0_CONTINUE


def test_arms():
    assert [int(a) for a in Intervention] == [0, 1, 2, 3]
    assert OPTIONAL_ARMS == {Intervention.T3_RESTART}
