"""Tests for applying the intervention arms.

These are the treatment definitions. If T0 is not a true no-op, or T2 leaves the agent's memory
out of step with the environment, then the arms are not what the preregistration says they are
and every effect estimate is measuring something else.

A fake environment is used so the arms can be tested exhaustively without TextWorld. A separate
test exercises the real environment, since T2's correctness depends on replay really being
exact.
"""

import pytest

from si.agent.executor import ROLLBACK_STEPS, apply_intervention
from si.agent.interventions import Intervention
from si.agent.llm_client import LLMClient
from si.agent.react import ReactAgent
from si.env.base import Observation, TextEnv


class FakeEnv(TextEnv):
    """A deterministic environment whose state is just the action list."""

    name = "fake"
    task_id = "fake/task_0"

    def __init__(self):
        self._actions: list[str] = []

    def _obs(self):
        return Observation(
            text=f"after {len(self._actions)} actions",
            admissible_commands=["go east", "look"],
            objective="Find the key.",
            score=float(len(self._actions)),
            won=False,
            lost=False,
            done=False,
            step=len(self._actions),
        )

    def reset(self):
        self._actions = []
        return self._obs()

    def step(self, action):
        self._actions.append(action)
        return self._obs()

    @property
    def history(self):
        return list(self._actions)

    def close(self):
        return None


def _setup(n_steps=10):
    env = FakeEnv()
    obs = env.reset()
    agent = ReactAgent(seed=0, client=LLMClient(mode="mock", script=["Thought: x.\nAction: look"]))
    for _ in range(n_steps):
        obs = env.step(agent.act(obs, env.history))
    return env, agent, obs


# --------------------------------------------------------------------------------------
# T0: the control
# --------------------------------------------------------------------------------------


def test_t0_changes_nothing():
    """T0 is the baseline every other arm is compared against. It must be a true no-op."""
    env, agent, obs = _setup(5)
    before_env = list(env.history)
    before_turns = list(agent.turns)

    result = apply_intervention(Intervention.T0_CONTINUE, env, agent, obs)

    assert result.observation is obs
    assert result.steps_rewound == 0
    assert result.reflect_queued is False
    assert env.history == before_env
    assert agent.turns == before_turns
    assert agent.reflect_next is False


# --------------------------------------------------------------------------------------
# T1: reflect
# --------------------------------------------------------------------------------------


def test_t1_queues_the_reflect_message_and_touches_nothing_else():
    env, agent, obs = _setup(5)
    before_env = list(env.history)

    result = apply_intervention(Intervention.T1_REFLECT, env, agent, obs)

    assert agent.reflect_next is True
    assert result.reflect_queued is True
    assert result.observation is obs
    assert env.history == before_env, "T1 must not change the environment"
    assert len(agent.turns) == 5, "T1 must not change the agent's history"


# --------------------------------------------------------------------------------------
# T2: rollback
# --------------------------------------------------------------------------------------


def test_t2_rewinds_the_environment_by_three_steps():
    env, agent, obs = _setup(10)
    result = apply_intervention(Intervention.T2_ROLLBACK, env, agent, obs)

    assert result.steps_rewound == ROLLBACK_STEPS
    assert len(env.history) == 7
    assert result.observation.step == 7


def test_t2_keeps_the_agent_memory_in_step_with_the_environment():
    """The test that matters most for T2.

    If the agent still remembered the rolled-back actions, T2 would be "rewind the world but
    not the agent" -- a different treatment from the one preregistered, and one that would make
    the agent act on a history that no longer happened.
    """
    env, agent, obs = _setup(10)
    apply_intervention(Intervention.T2_ROLLBACK, env, agent, obs)
    assert len(env.history) == len(agent.turns) == 7


def test_t2_too_early_in_a_run_is_an_honest_no_op():
    """A T2 that rewound nothing is really a T0, and the analysis has to be able to tell."""
    env, agent, obs = _setup(0)
    result = apply_intervention(Intervention.T2_ROLLBACK, env, agent, obs)

    assert result.steps_rewound == 0
    assert "nothing to rewind" in result.note


def test_t2_rewinds_what_it_can_when_fewer_than_three_steps_exist():
    env, agent, obs = _setup(2)
    result = apply_intervention(Intervention.T2_ROLLBACK, env, agent, obs)

    assert result.steps_rewound == 2
    assert len(env.history) == 0
    assert len(agent.turns) == 0


def test_the_rollback_depth_is_configurable():
    env, agent, obs = _setup(10)
    result = apply_intervention(Intervention.T2_ROLLBACK, env, agent, obs, rollback_steps=5)
    assert result.steps_rewound == 5
    assert len(env.history) == 5


def test_a_negative_rollback_depth_raises():
    env, agent, obs = _setup(5)
    with pytest.raises(ValueError, match="negative"):
        apply_intervention(Intervention.T2_ROLLBACK, env, agent, obs, rollback_steps=-1)


def test_the_rollback_depth_matches_the_project_spec():
    """The overview says "restore state 3 steps earlier"."""
    assert ROLLBACK_STEPS == 3


# --------------------------------------------------------------------------------------
# T3 and unknown arms
# --------------------------------------------------------------------------------------


def test_t3_raises_rather_than_guessing():
    """T3 is deferred to Week 4. A silent no-op would be worse than an error."""
    env, agent, obs = _setup(5)
    with pytest.raises(NotImplementedError, match="T3"):
        apply_intervention(Intervention.T3_RESTART, env, agent, obs)


def test_an_unknown_arm_raises():
    env, agent, obs = _setup(5)
    with pytest.raises(ValueError, match="unknown intervention"):
        apply_intervention(99, env, agent, obs)  # type: ignore[arg-type]


# --------------------------------------------------------------------------------------
# T2 against the real environment
# --------------------------------------------------------------------------------------


def test_t2_restores_an_exact_state_in_the_real_environment(tmp_path):
    """T2's validity rests on replay being exact, so check it against TextWorld itself.

    This is the same property intro notebook 02 verified by hand, asserted here so a change to
    the environment layer cannot break T2 unnoticed.
    """
    pytest.importorskip("textworld")
    from si.env import list_tasks, make_env

    try:
        tasks = list_tasks("textworld", "medium")
    except (ValueError, FileNotFoundError):
        pytest.skip("no medium games generated; run `make data`")
    if not tasks:
        pytest.skip("no medium games generated; run `make data`")

    agent = ReactAgent(seed=0, client=LLMClient(mode="mock", script=["Thought: x.\nAction: look"]))
    with make_env("textworld", tasks[0]) as env:
        obs = env.reset()
        snapshots = {}
        for _ in range(8):
            obs = env.step(agent.act(obs, env.history))
            snapshots[obs.step] = (obs.text, obs.score, tuple(obs.admissible_commands))

        target = len(env.history) - ROLLBACK_STEPS
        expected = snapshots[target]

        result = apply_intervention(Intervention.T2_ROLLBACK, env, agent, obs)
        restored = result.observation

    assert result.steps_rewound == ROLLBACK_STEPS
    assert (restored.text, restored.score, tuple(restored.admissible_commands)) == expected
