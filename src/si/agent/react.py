"""The ReAct agent: think, act, observe, repeat.

What this is
------------
The project's agent, as named in `guide/project-overview.md`: "procedurally generated TextWorld
tasks, with a ReAct-style agent". At each step the model is shown the situation and the
available commands, and replies with a one-sentence thought and one command.

    Thought: the box is locked and I am holding a key, so I should try unlocking it.
    Action: unlock Canadian box with Canadian key

Why the parsing is defensive
----------------------------
A 300-step run that dies on step 12 because the model wrote "**Action:** go east" instead of
"Action: go east" costs a GPU-hour and produces nothing. Worse, if malformed output silently
became a *fixed* fallback action, the agent would quietly stop being a ReAct agent and the
collection would measure something else.

So this module does three things in order, and records which one happened:

1. Parse the `Action:` line. The normal path.
2. If that fails, try to recover a valid command from anywhere in the reply.
3. If that fails, fall back to a *seeded random* admissible command, and set
   `last_parse_failed`.

The fallback is random rather than fixed so a model that always fails does not produce a
degenerate "look, look, look" run that would look like a stall to the detector and poison H3.
Every fallback is counted, and `ReactAgent.stats` exposes the rate -- a run with a high
`parse_failure_rate` is not a valid observation of the agent and should be excluded, not
analysed. The pilot is where that gets caught.

Relationship to the interventions
---------------------------------
This agent does not decide when to intervene; the supervisor does. T1 reflect is applied by
setting `reflect_next` before the next `act` call, which inserts the frozen reflect message
into the prompt (see `si.agent.prompts`). T2 rollback is applied by the study driver, which
rewinds the environment by replay and truncates this agent's history to match -- see
`si.agent.executor`.

Owner: the lead. Due: Week 3.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

from si.agent.base import Agent
from si.agent.llm_client import LLMClient
from si.agent.prompts import build_messages
from si.env.base import Observation

# `Action:` possibly wrapped in markdown emphasis, with any capitalisation.
_ACTION_RE = re.compile(r"^\s*[*_`#\s]*action[*_`:\s]*:?\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)
_THOUGHT_RE = re.compile(
    r"^\s*[*_`#\s]*thought[*_`:\s]*:?\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE
)

# Stripped from a parsed action before matching: models like to add emphasis and trailing stops.
_STRIP_CHARS = " \t`*_\"'.,;:!?()[]"


@dataclass
class ReactStats:
    """How the agent's own machinery behaved during a run.

    This is diagnostic, not scientific: it says whether the agent worked, which decides whether
    a run is a valid observation at all.

    Attributes:
        steps: how many times `act` was called.
        exact_matches: replies whose Action line matched an admissible command exactly.
        recovered: replies where the action was recovered by a looser search.
        fallbacks: replies where nothing usable was found and a random command was used.
        reflects: how many times the T1 reflect message was included.
        tokens_in: prompt tokens, summed. Approximate unless the server reports usage.
        tokens_out: completion tokens, summed.
    """

    steps: int = 0
    exact_matches: int = 0
    recovered: int = 0
    fallbacks: int = 0
    reflects: int = 0
    tokens_in: int = 0
    tokens_out: int = 0

    @property
    def parse_failure_rate(self) -> float:
        """Share of steps that needed the random fallback.

        Above ~0.05 the run is not a clean observation of a ReAct agent. Investigate the prompt
        or the model before reading anything into the outcome.
        """
        return self.fallbacks / self.steps if self.steps else 0.0

    @property
    def recovery_rate(self) -> float:
        """Share of steps that parsed only after the looser search."""
        return self.recovered / self.steps if self.steps else 0.0


def parse_reply(reply: str, admissible: list[str]) -> tuple[str | None, str | None, str]:
    """Pull the thought and action out of a model reply.

    Args:
        reply: the raw model output.
        admissible: the commands the environment will accept right now.

    Returns:
        `(thought, action, how)` where `how` is one of `"exact"`, `"recovered"` or `"failed"`.
        `action` is `None` only when `how` is `"failed"`.

    Example:
        >>> parse_reply("Thought: try it.\\nAction: go east", ["go east", "look"])[1:]
        ('go east', 'exact')
    """
    thought_match = _THOUGHT_RE.search(reply)
    thought = thought_match.group(1).strip() if thought_match else None

    lookup = {c.lower().strip(): c for c in admissible}

    # 1. The Action line, taken literally.
    for match in _ACTION_RE.finditer(reply):
        candidate = match.group(1).strip().strip(_STRIP_CHARS)
        hit = lookup.get(candidate.lower())
        if hit is not None:
            return thought, hit, "exact"

    # 2. Looser: an admissible command appearing anywhere in the reply. Longest first, so
    #    "unlock box with key" wins over "look" when both appear.
    lowered = reply.lower()
    for command in sorted(admissible, key=len, reverse=True):
        if command.lower() in lowered:
            return thought, command, "recovered"

    # 3. Nothing usable.
    return thought, None, "failed"


class ReactAgent(Agent):
    """A ReAct agent driven by an `LLMClient`.

    The client's mode decides where replies come from: `mock` for tests and CI, `record` to call
    a real server and cache, `replay` to re-run a recorded episode with no server. The agent is
    identical in all three, which is what makes a recorded run reproducible on a laptop.
    """

    name = "llm"

    def __init__(
        self,
        seed: int = 0,
        client: LLMClient | None = None,
        max_history: int = 8,
        show_admissible: bool = True,
        temperature: float = 0.7,
        max_tokens: int = 160,
    ):
        """Create the agent.

        Args:
            seed: seeds the fallback RNG and is passed to the client, so a run is reproducible.
            client: the model client. Defaults to `LLMClient.from_env()`, which reads `.env`.
            max_history: recent `(thought, action)` turns to include in the prompt.
            show_admissible: whether to show the command list. **Preregistered decision** --
                see `si.agent.prompts.format_observation`.
            temperature: sampling temperature. Non-zero on purpose: the ground-truth subset
                needs 8 seeds per state to give different continuations, which requires
                sampling.
            max_tokens: completion cap. 160 fits a one-sentence thought and one command with
                room to spare; it also stops a rambling model from costing 2,000 tokens a step.
        """
        self.seed = seed
        self.client = client if client is not None else LLMClient.from_env()
        self.max_history = max_history
        self.show_admissible = show_admissible
        self.temperature = temperature
        self.max_tokens = max_tokens

        self._rng = random.Random(seed)
        self._turns: list[tuple[str, str]] = []
        self.stats = ReactStats()

        # Set by the supervisor to apply T1 at the next step. Cleared once consumed, so one
        # reflect affects exactly one step.
        self.reflect_next = False
        self.last_parse_failed = False

    def reset(self) -> None:
        """Clear per-episode state so the next episode repeats exactly."""
        self._rng = random.Random(self.seed)
        self._turns = []
        self.stats = ReactStats()
        self.reflect_next = False
        self.last_parse_failed = False

    @property
    def turns(self) -> list[tuple[str, str]]:
        """The `(thought, action)` pairs so far, oldest first."""
        return list(self._turns)

    def truncate_to(self, n_steps: int) -> None:
        """Drop the agent's memory back to `n_steps` turns, for a T2 rollback.

        The environment is rewound by replaying its action prefix; this keeps the agent's
        conversation in step with it. Without this the agent would "remember" actions that, in
        the rolled-back timeline, it has not taken -- and T2 would be measuring a rollback plus
        a contradictory memory rather than a rollback.

        Args:
            n_steps: how many turns to keep.

        Raises:
            ValueError: if `n_steps` is negative.
        """
        if n_steps < 0:
            raise ValueError(f"n_steps cannot be negative, got {n_steps}")
        self._turns = self._turns[:n_steps]

    def act(self, observation: Observation, history: list[str]) -> str:
        """Choose the next action.

        Args:
            observation: what the environment shows now.
            history: the environment's own action history. Not used for the prompt (the agent
                keeps its own `(thought, action)` pairs, which carry the thoughts too), but
                accepted to satisfy the `Agent` interface.

        Returns:
            A command. Always one the environment will accept, when any are available.
        """
        admissible = list(observation.admissible_commands)
        reflect = self.reflect_next
        self.reflect_next = False

        messages = build_messages(
            observation,
            self._turns,
            reflect_now=reflect,
            max_history=self.max_history,
            show_admissible=self.show_admissible,
        )

        reply = self.client.chat(
            messages,
            seed=self.seed + observation.step,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        thought, action, how = parse_reply(reply, admissible)

        self.stats.steps += 1
        if reflect:
            self.stats.reflects += 1
        # Rough token accounting, used when the server does not report usage. 4 chars/token is
        # the usual English approximation and is good enough for a budget, not for billing.
        self.stats.tokens_in += sum(len(m["content"]) for m in messages) // 4
        self.stats.tokens_out += len(reply) // 4

        if how == "exact":
            self.stats.exact_matches += 1
            self.last_parse_failed = False
        elif how == "recovered":
            self.stats.recovered += 1
            self.last_parse_failed = False
        else:
            self.stats.fallbacks += 1
            self.last_parse_failed = True
            action = self._rng.choice(admissible) if admissible else "look"
            thought = thought or "(unparseable reply)"

        self._turns.append((thought or "", action))
        return action
