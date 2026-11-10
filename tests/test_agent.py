"""The random agent: seeded, reproducible, and only ever picks a valid command."""

import pytest

from si.agent.base import Agent
from si.agent.random_agent import FALLBACK_ACTION, RandomAgent
from si.agent.registry import make_agent
from si.env.base import Observation

COMMANDS = ["go north", "take apple", "open fridge", "look"]


def _obs(commands=COMMANDS, step=0):
    return Observation(
        text="You are in a kitchen.",
        admissible_commands=list(commands),
        objective="put the apple in the fridge",
        score=0.0,
        won=False,
        lost=False,
        done=False,
        step=step,
    )


def test_registry_builds_the_random_agent():
    agent = make_agent("random", seed=0)
    assert isinstance(agent, RandomAgent)
    assert isinstance(agent, Agent)
    assert agent.name == "random"


def test_default_agent_is_random():
    assert make_agent().name == "random"


def test_llm_agent_builds_a_react_agent():
    """`agent: llm` used to raise NotImplementedError; the ReAct agent now exists.

    It is constructed with an explicit mock client so this test needs no `.env`, no server
    and no GPU. Full coverage is in `tests/test_react.py`.
    """
    from si.agent.llm_client import LLMClient
    from si.agent.react import ReactAgent

    agent = make_agent("llm", seed=0, client=LLMClient(mode="mock"))
    assert isinstance(agent, ReactAgent)
    assert agent.name == "llm"


def test_unknown_agent():
    with pytest.raises(ValueError, match="unknown agent"):
        make_agent("alphago")


def test_only_picks_admissible_commands():
    agent = make_agent("random", seed=3)
    for _ in range(50):
        assert agent.act(_obs(), []) in COMMANDS


def test_same_seed_gives_the_same_actions():
    a, b = RandomAgent(seed=11), RandomAgent(seed=11)
    assert [a.act(_obs(), []) for _ in range(20)] == [b.act(_obs(), []) for _ in range(20)]


def test_different_seeds_differ():
    a, b = RandomAgent(seed=1), RandomAgent(seed=2)
    assert [a.act(_obs(), []) for _ in range(20)] != [b.act(_obs(), []) for _ in range(20)]


def test_reset_replays_the_same_sequence():
    agent = RandomAgent(seed=5)
    first = [agent.act(_obs(), []) for _ in range(10)]
    agent.reset()
    assert [agent.act(_obs(), []) for _ in range(10)] == first


def test_does_not_disturb_global_randomness():
    """The agent must use its own generator, or it would perturb a run's other seeds."""
    import random

    random.seed(42)
    expected = [random.random() for _ in range(3)]

    random.seed(42)
    agent = RandomAgent(seed=999)
    for _ in range(10):
        agent.act(_obs(), [])
    assert [random.random() for _ in range(3)] == expected


def test_falls_back_when_no_commands_are_offered():
    assert RandomAgent(seed=0).act(_obs(commands=[]), []) == FALLBACK_ACTION


def test_plays_a_real_game_to_completion():
    """End to end against a real environment: every action is accepted."""
    pytest.importorskip("textworld")
    import tempfile
    from pathlib import Path

    from si.env import make_env
    from si.env.textworld_gen import Level, generate_level

    with tempfile.TemporaryDirectory() as tmp:
        games_dir = Path(tmp)
        level = Level(
            name="agent", world_size=2, nb_objects=3, quest_length=2, seed_start=93000, n_tasks=1
        )
        generate_level(level, games_dir=games_dir)
        agent = make_agent("random", seed=0)
        with make_env("textworld", "agent/task_93000", games_dir=games_dir) as env:
            observation = env.reset()
            for _ in range(15):
                if observation.done:
                    break
                action = agent.act(observation, env.history)
                assert action in observation.admissible_commands
                observation = env.step(action)
        assert len(env.history) > 0
