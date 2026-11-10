"""Tests for the prompt templates.

These are **research-validity tests**, not style checks. The T1 reflect message is the T1 arm:
if it leaked task-specific information, every T1 effect estimate would measure "we told the
agent the answer" rather than "we asked the agent to reflect", and H1-H4 would all be reported
against a treatment that is not what the paper says it is.

`guide/project-overview.md` specifies T1 as "a fixed self-check message (restate goal, assess
recent progress, continue)", and `si.agent.interventions` states "Templates contain no
task-specific hints". This file enforces both.
"""

import pytest

from si.agent.prompts import (
    FORBIDDEN_IN_REFLECT,
    REFLECT_MESSAGE,
    SYSTEM_PROMPT,
    build_messages,
    format_observation,
)
from si.env.base import Observation


def _obs(step=1, commands=None, objective="Find the key.", text="You are in a room."):
    return Observation(
        text=text,
        admissible_commands=commands if commands is not None else ["look", "go east"],
        objective=objective,
        score=0.0,
        won=False,
        lost=False,
        done=False,
        step=step,
    )


# --------------------------------------------------------------------------------------
# T1 neutrality: the most important tests in this file
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("word", FORBIDDEN_IN_REFLECT)
def test_the_reflect_message_leaks_no_task_content(word):
    """T1 must not name an object, a room, a direction or a subgoal.

    Any of those would hand the agent information the T0 control never receives, so the
    measured T1 effect would be the information, not the reflection.
    """
    assert word.lower() not in REFLECT_MESSAGE.lower(), (
        f"the reflect message contains {word!r}, which leaks task content into the T1 arm"
    )


def test_the_reflect_message_asks_for_the_three_specified_things():
    """The project defines T1 as restate goal, assess progress, continue."""
    lowered = REFLECT_MESSAGE.lower()
    assert "restate" in lowered
    assert "progress" in lowered
    assert "continue" in lowered


def test_the_reflect_message_does_not_ask_the_model_to_judge_success():
    """Outcomes come from the environment only, never from an LLM.

    A reflect message that asked "have you won?" would invite the model to decide the outcome,
    which the project forbids.
    """
    lowered = REFLECT_MESSAGE.lower()
    for phrase in ("did you win", "have you won", "were you successful", "did you succeed"):
        assert phrase not in lowered


def test_the_reflect_message_is_task_independent():
    """The same string must be usable on any task, which is what makes T1 one treatment."""
    a = build_messages(_obs(objective="Find the key."), [], reflect_now=True)
    b = build_messages(_obs(objective="Cook the meal."), [], reflect_now=True)
    reflect_a = [m["content"] for m in a if "Pause" in m["content"]]
    reflect_b = [m["content"] for m in b if "Pause" in m["content"]]
    assert reflect_a == reflect_b


# --------------------------------------------------------------------------------------
# The system prompt
# --------------------------------------------------------------------------------------


def test_the_system_prompt_specifies_the_react_format():
    assert "Thought:" in SYSTEM_PROMPT
    assert "Action:" in SYSTEM_PROMPT


def test_the_system_prompt_gives_no_strategy_hints():
    """A prompt full of advice would make the prompt the subject of study, not supervision."""
    lowered = SYSTEM_PROMPT.lower()
    for hint in ("first take", "always open", "the key is", "you should go"):
        assert hint not in lowered


# --------------------------------------------------------------------------------------
# Rendering an observation
# --------------------------------------------------------------------------------------


def test_the_observation_includes_objective_and_text():
    rendered = format_observation(_obs(objective="Find the key.", text="A dusty room."))
    assert "Find the key." in rendered
    assert "A dusty room." in rendered


def test_admissible_commands_are_listed_when_shown():
    rendered = format_observation(_obs(commands=["go east", "take key"]), show_admissible=True)
    assert "- go east" in rendered
    assert "- take key" in rendered


def test_admissible_commands_are_hidden_when_not_shown():
    """The preregistered alternative: the agent must generate commands from the prose."""
    rendered = format_observation(_obs(commands=["go east"]), show_admissible=False)
    assert "- go east" not in rendered
    assert "Available commands" not in rendered


def test_the_command_list_is_capped():
    """A room with 200 objects must not blow the context window."""
    rendered = format_observation(_obs(commands=[f"take item{i}" for i in range(200)]),
                                  max_commands=10)  # fmt: skip
    assert rendered.count("- take item") == 10


# --------------------------------------------------------------------------------------
# Building the message list
# --------------------------------------------------------------------------------------


def test_the_first_message_is_the_system_prompt():
    messages = build_messages(_obs(), [])
    assert messages[0]["role"] == "system"
    assert messages[0]["content"] == SYSTEM_PROMPT


def test_history_is_included_as_assistant_turns():
    messages = build_messages(_obs(), [("I should look.", "look")])
    assistant = [m for m in messages if m["role"] == "assistant"]
    assert len(assistant) == 1
    assert "Thought: I should look." in assistant[0]["content"]
    assert "Action: look" in assistant[0]["content"]


def test_history_is_truncated_to_max_history():
    """A 300-step run would otherwise exceed any context window."""
    history = [(f"thought {i}", f"action {i}") for i in range(50)]
    messages = build_messages(_obs(), history, max_history=5)
    assert len([m for m in messages if m["role"] == "assistant"]) == 5
    # The most recent turns are the ones kept.
    assert "action 49" in messages[-2]["content"]


def test_no_reflect_message_unless_asked():
    messages = build_messages(_obs(), [], reflect_now=False)
    assert not any("Pause and check yourself" in m["content"] for m in messages)


def test_the_reflect_message_comes_last_when_asked():
    """It must be the final instruction, or the model may answer the observation instead."""
    messages = build_messages(_obs(), [], reflect_now=True)
    assert messages[-1]["content"] == REFLECT_MESSAGE


def test_every_message_has_a_valid_role_and_string_content():
    """Malformed messages are rejected by the server, mid-collection."""
    messages = build_messages(_obs(), [("t", "a")], reflect_now=True)
    for m in messages:
        assert m["role"] in {"system", "user", "assistant"}
        assert isinstance(m["content"], str) and m["content"]
