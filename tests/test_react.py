"""Tests for the ReAct agent and its reply parser.

The parser tests matter because a malformed reply on step 12 of a 300-step run must not kill the
run or silently change what the agent is. Every real model produces some malformed output, so
the question is not whether it happens but whether it is handled and counted.
"""

import pytest

from si.agent.llm_client import LLMClient
from si.agent.react import ReactAgent, ReactStats, parse_reply
from si.agent.registry import make_agent
from si.env.base import Observation

ADMISSIBLE = ["go east", "look", "take spherical key", "unlock Canadian box with Canadian key"]


def _obs(step=1, commands=None):
    return Observation(
        text="You are in a room.",
        admissible_commands=list(commands if commands is not None else ADMISSIBLE),
        objective="Find the key.",
        score=0.0,
        won=False,
        lost=False,
        done=False,
        step=step,
    )


def _agent(script, **kw):
    return ReactAgent(seed=0, client=LLMClient(mode="mock", script=script), **kw)


# --------------------------------------------------------------------------------------
# Parsing: the normal path
# --------------------------------------------------------------------------------------


def test_a_clean_reply_parses_exactly():
    thought, action, how, _proposed = parse_reply(
        "Thought: go that way.\nAction: go east", ADMISSIBLE
    )
    assert (thought, action, how) == ("go that way.", "go east", "exact")


@pytest.mark.parametrize(
    "reply",
    [
        "Thought: x.\nAction: go east",
        "**Thought:** x.\n**Action:** go east",
        "thought: x.\naction: go east",
        "THOUGHT: x.\nACTION: GO EAST",
        "Thought: x.\nAction: `go east`",
        "Thought: x.\nAction: go east.",
        "Thought: x.\nAction:   go east   ",
    ],
)
def test_realistic_formatting_variations_all_parse(reply):
    """Models add emphasis, change case and append punctuation. All of it must work."""
    _, action, how, _proposed = parse_reply(reply, ADMISSIBLE)
    assert action == "go east"
    assert how == "exact"


def test_a_long_multiword_command_parses():
    reply = "Thought: unlock it.\nAction: unlock Canadian box with Canadian key"
    _, action, _, _proposed = parse_reply(reply, ADMISSIBLE)
    assert action == "unlock Canadian box with Canadian key"


def test_the_first_action_line_wins_when_there_are_two():
    _, action, _, _proposed = parse_reply("Action: look\nAction: go east", ADMISSIBLE)
    assert action == "look"


# --------------------------------------------------------------------------------------
# Parsing: recovery and failure
# --------------------------------------------------------------------------------------


def test_a_command_mentioned_without_an_action_line_is_recovered():
    _, action, how, _proposed = parse_reply("I think I should go east now.", ADMISSIBLE)
    assert action == "go east"
    assert how == "recovered"


def test_recovery_prefers_the_longest_matching_command():
    """ "unlock ... key" must beat "look" when both appear, or the agent dawdles."""
    reply = "I could look around, or unlock Canadian box with Canadian key."
    _, action, how, _proposed = parse_reply(reply, ADMISSIBLE)
    assert action == "unlock Canadian box with Canadian key"
    assert how == "recovered"


def test_an_invalid_command_fails_rather_than_being_passed_through():
    """Passing an invalid action to the env would waste a step and corrupt the trace."""
    _, action, how, _proposed = parse_reply("Action: fly to the moon", ADMISSIBLE)
    assert action is None
    assert how == "failed"


def test_gibberish_fails_cleanly():
    _, action, how, _proposed = parse_reply("zzz qqq", ADMISSIBLE)
    assert action is None
    assert how == "failed"


def test_a_thought_is_optional():
    _, action, how, _proposed = parse_reply("Action: go east", ADMISSIBLE)
    assert action == "go east"
    assert how == "exact"


# --------------------------------------------------------------------------------------
# The agent always returns a usable action
# --------------------------------------------------------------------------------------


def test_the_agent_returns_an_admissible_command_on_a_clean_reply():
    agent = _agent(["Thought: x.\nAction: go east"])
    assert agent.act(_obs(), []) == "go east"
    assert agent.stats.exact_matches == 1
    assert agent.last_parse_failed is False


def test_a_malformed_reply_falls_back_to_an_admissible_command():
    """The run must continue, and the fallback must be counted, not hidden."""
    agent = _agent(["complete gibberish"])
    action = agent.act(_obs(), [])
    assert action in ADMISSIBLE
    assert agent.stats.fallbacks == 1
    assert agent.last_parse_failed is True


def test_the_fallback_is_random_not_a_fixed_action():
    """A fixed fallback would produce a fake stall and poison H3.

    H3 is about interventions helping more after looping or stalling. If every parse failure
    emitted "look", a model that often fails would generate runs that look like stalls but are
    really parser artefacts.
    """
    chosen = set()
    for seed in range(12):
        agent = ReactAgent(seed=seed, client=LLMClient(mode="mock", script=["gibberish"]))
        chosen.add(agent.act(_obs(), []))
    assert len(chosen) > 1, "the fallback is deterministic; it would manufacture fake stalls"


def test_an_empty_command_list_does_not_crash():
    agent = _agent(["Thought: x.\nAction: go east"])
    assert agent.act(_obs(commands=[]), []) == "look"


def test_the_parse_failure_rate_is_reported():
    agent = _agent(["Thought: x.\nAction: go east", "gibberish"])
    agent.act(_obs(), [])
    agent.act(_obs(), [])
    assert agent.stats.parse_failure_rate == 0.5


def test_a_fresh_stats_object_reports_zero_rather_than_dividing_by_zero():
    assert ReactStats().parse_failure_rate == 0.0
    assert ReactStats().recovery_rate == 0.0


# --------------------------------------------------------------------------------------
# T1: the reflect flag
# --------------------------------------------------------------------------------------


def test_reflect_next_puts_the_reflect_message_in_the_prompt():
    seen = {}

    class Spy(LLMClient):
        def chat(self, messages, seed=None, **params):
            seen["had_reflect"] = any("Pause and check yourself" in m["content"] for m in messages)
            return "Thought: x.\nAction: go east"

    agent = ReactAgent(seed=0, client=Spy(mode="mock"))
    agent.act(_obs(), [])
    assert seen["had_reflect"] is False

    agent.reflect_next = True
    agent.act(_obs(), [])
    assert seen["had_reflect"] is True


def test_one_reflect_affects_exactly_one_step():
    """T1 is a single intervention at a decision point, not a permanent prompt change."""
    agent = _agent(["Thought: x.\nAction: go east"])
    agent.reflect_next = True
    agent.act(_obs(), [])
    assert agent.reflect_next is False
    agent.act(_obs(), [])
    assert agent.stats.reflects == 1


# --------------------------------------------------------------------------------------
# T2: truncating the agent's memory
# --------------------------------------------------------------------------------------


def test_truncate_to_drops_later_turns():
    agent = _agent(["Thought: x.\nAction: go east"])
    for _ in range(5):
        agent.act(_obs(), [])
    assert len(agent.turns) == 5
    agent.truncate_to(2)
    assert len(agent.turns) == 2


def test_truncate_to_rejects_a_negative_count():
    agent = _agent(["Thought: x.\nAction: go east"])
    with pytest.raises(ValueError):
        agent.truncate_to(-1)


def test_truncating_beyond_the_history_is_harmless():
    agent = _agent(["Thought: x.\nAction: go east"])
    agent.act(_obs(), [])
    agent.truncate_to(99)
    assert len(agent.turns) == 1


# --------------------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------------------


def test_reset_clears_history_and_stats():
    agent = _agent(["Thought: x.\nAction: go east"])
    agent.act(_obs(), [])
    agent.reflect_next = True
    agent.reset()
    assert agent.turns == []
    assert agent.stats.steps == 0
    assert agent.reflect_next is False


def test_the_same_seed_gives_the_same_fallback_sequence():
    """Reproducibility has to hold on the failure path too, not just the happy one."""
    runs = []
    for _ in range(2):
        agent = ReactAgent(seed=7, client=LLMClient(mode="mock", script=["gibberish"]))
        runs.append([agent.act(_obs(), []) for _ in range(5)])
    assert runs[0] == runs[1]


def test_the_seed_reaches_the_client_so_replay_can_key_on_it():
    seen = []

    class Spy(LLMClient):
        def chat(self, messages, seed=None, **params):
            seen.append(seed)
            return "Thought: x.\nAction: go east"

    agent = ReactAgent(seed=100, client=Spy(mode="mock"))
    agent.act(_obs(step=5), [])
    assert seen == [105]


# --------------------------------------------------------------------------------------
# The registry
# --------------------------------------------------------------------------------------


def test_agent_llm_now_builds_instead_of_raising():
    """`agent: llm` used to raise NotImplementedError. Regression test."""
    agent = make_agent("llm", seed=0, client=LLMClient(mode="mock"))
    assert isinstance(agent, ReactAgent)
    assert agent.name == "llm"


def test_an_unknown_agent_still_raises():
    with pytest.raises(ValueError, match="unknown agent"):
        make_agent("telepathy")


# --- the model's own proposal survives substitution -----------------------------------------
#
# Regression: a member found `valid_action` True on all 55k rows of a collected set. The cause
# was structural, not a bad run -- `act()` only ever returns an admissible command (parsed, or
# a random substitute), so `action in offered` is True by construction and the invalid-action
# rate, one of the six stall signals S4 needs, was identically zero. The proposal itself was
# discarded inside `parse_reply` and never reached the trace.


def test_parse_reply_keeps_a_rejected_proposal():
    """The model's Action line is returned even when the environment would refuse it.

    `open coffer` when the coffer is already open is the stall this project studies, so it has
    to survive parsing. Losing it is what made the invalid-action rate unmeasurable.
    """
    _, action, how, proposed = parse_reply(
        "Thought: it should open.\nAction: open coffer", ["look"]
    )
    assert action is None
    assert how == "failed"
    assert proposed == "open coffer"


def test_parse_reply_reports_no_proposal_when_there_is_no_action_line():
    _, _, how, proposed = parse_reply("zzz qqq", ["look"])
    assert how == "failed"
    assert proposed is None


def test_the_agent_exposes_the_proposal_it_could_not_use():
    """After a substituted step the agent still reports what the model asked for."""

    class _Stalling(LLMClient):
        def __init__(self):
            pass

        mode = "mock"
        model = "stub"
        tokens_in = 0
        tokens_out = 0

        def chat(self, messages, seed=None, **params):
            return "Thought: it should open.\nAction: open coffer"

    agent = ReactAgent(seed=0, client=_Stalling())
    offered = ["look", "go east"]
    executed = agent.act(_obs(commands=offered), offered)

    # The substitute is admissible -- that is the point of the fallback.
    assert executed in offered
    assert agent.last_parse_failed is True
    # ...but the agent's real choice is still on record, and marked inadmissible.
    assert agent.last_proposed_action == "open coffer"
    assert agent.last_proposed_valid is False


def test_a_valid_proposal_is_marked_valid():
    class _Fine(LLMClient):
        def __init__(self):
            pass

        mode = "mock"
        model = "stub"
        tokens_in = 0
        tokens_out = 0

        def chat(self, messages, seed=None, **params):
            return "Thought: go.\nAction: go east"

    agent = ReactAgent(seed=0, client=_Fine())
    offered = ["look", "go east"]
    assert agent.act(_obs(commands=offered), offered) == "go east"
    assert agent.last_proposed_action == "go east"
    assert agent.last_proposed_valid is True
    assert agent.last_parse_failed is False
