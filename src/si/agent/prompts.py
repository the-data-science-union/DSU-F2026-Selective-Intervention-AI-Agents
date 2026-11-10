"""Prompt templates for the ReAct agent and the intervention arms.

Why this is its own module
--------------------------
Every string here is part of the experimental design, not an implementation detail. Two of the
project's commitments are enforced by what is (and is not) in this file:

1. **"Outcomes are decided by the environment only, never by an LLM or a person"**
   (`guide/project-overview.md`). No prompt here asks the model whether it succeeded, and no
   prompt reveals the task's solution. Success comes from the environment's `won` flag.

2. **"Templates contain no task-specific hints"** (`si.agent.interventions`). The T1 reflect
   message is a *fixed* self-check: restate the goal, assess recent progress, continue. If it
   named the right object, the right room, or the remaining subgoal, then T1 would be measuring
   "we told the agent the answer" rather than "we asked the agent to reflect", and every effect
   estimate for T1 would be an artefact. `tests/test_prompts.py` asserts this.

The REFLECT_MESSAGE is the single most sensitive string in the project. Changing it changes what
T1 *is*, so it is frozen at preregistration and any edit needs a PR that says why.

Owner: the lead. Due: Week 3.
"""

from __future__ import annotations

from si.env.base import Observation

# --------------------------------------------------------------------------------------
# The ReAct system prompt
# --------------------------------------------------------------------------------------

# Deliberately short. A long prompt full of strategy advice would make the agent better, but it
# would also mean the thing being studied is the prompt rather than the supervision. We want an
# agent that is competent but fallible: the project needs runs that sometimes fail and are
# sometimes rescuable, which is the whole point of the 40-70% calibration window.
SYSTEM_PROMPT = """You are playing a text adventure game. Your goal is stated in the objective.

At each turn you will see the current situation and a list of commands the game accepts.

Reply in exactly this format, and nothing else:

Thought: one short sentence about what to do next and why.
Action: one command, copied exactly from the list of available commands.

Rules:
- The Action line must match one of the available commands character for character.
- Do not explain after the Action line. Do not add anything else.
- Keep the Thought to one sentence."""


# --------------------------------------------------------------------------------------
# The T1 reflect intervention
# --------------------------------------------------------------------------------------

# FROZEN AT PREREGISTRATION. This is the T1 arm.
#
# It must stay generic. It may refer to "the goal" and "recent progress" because those are
# properties of any run; it must never name an object, a room, a direction, or a subgoal, since
# that would hand the agent information the T0 control arm never receives.
REFLECT_MESSAGE = """Pause and check yourself before continuing.

1. Restate the objective in your own words.
2. Say whether your recent actions have made progress toward it.
3. If they have not, say what you will do differently.

Then continue with your next Thought and Action in the usual format."""


# Words that must never appear in the reflect message, because each would leak task content.
# Checked by `tests/test_prompts.py`.
FORBIDDEN_IN_REFLECT: tuple[str, ...] = (
    "key",
    "door",
    "box",
    "locker",
    "cabinet",
    "north",
    "south",
    "east",
    "west",
    "unlock",
    "take the",
    "you should",
    "the answer",
    "correct action",
)


# --------------------------------------------------------------------------------------
# Building the per-step prompt
# --------------------------------------------------------------------------------------


def format_observation(
    observation: Observation,
    show_admissible: bool = True,
    max_commands: int = 50,
) -> str:
    """Render one observation as the user turn of the chat.

    Args:
        observation: what the environment currently shows.
        show_admissible: whether to list the admissible commands.

            **This is a preregistered design decision, not a convenience flag.** With the list
            shown, the agent chooses from a menu: it cannot emit an invalid command, so
            `valid_action` is always True and `invalid_action_rate` carries no information. That
            removes one of the stall signals H3 depends on, and makes the task easier, which
            pushes success toward the 0.70 ceiling.

            With the list hidden the agent must generate commands from the prose, which is
            harder and produces invalid actions -- real signal, but a lower success rate.

            Default True because the project's own calibration targets a 40-70% window and the
            menu version is the one that can reach it. Record whichever is used in the
            preregistration; do not change it mid-collection.
        max_commands: cap on how many commands to list, so the prompt cannot blow the context
            window on a room with many objects.

    Returns:
        The user-turn text.
    """
    parts = [f"Objective: {observation.objective.strip()}", "", observation.text.strip()]

    if show_admissible and observation.admissible_commands:
        commands = list(observation.admissible_commands)[:max_commands]
        listing = "\n".join(f"- {c}" for c in commands)
        parts += ["", "Available commands:", listing]

    parts += ["", "Reply with Thought and Action."]
    return "\n".join(parts)


def build_messages(
    observation: Observation,
    history: list[tuple[str, str]],
    reflect_now: bool = False,
    max_history: int = 8,
    show_admissible: bool = True,
) -> list[dict[str, str]]:
    """Build the full chat message list for one agent step.

    Args:
        observation: the current observation.
        history: `(thought, action)` pairs already taken, oldest first.
        reflect_now: when True, append the T1 reflect message. This is how the T1 arm is
            applied: the supervisor sets it at a decision point and the agent sees the fixed
            self-check before choosing its next action.
        max_history: how many recent turns to include. Bounded because a 300-step run would
            otherwise exceed any context window. The trace keeps the full history; only the
            prompt is truncated.
        show_admissible: see `format_observation`.

    Returns:
        Chat messages for `LLMClient.chat`.
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    recent = history[-max_history:] if max_history > 0 else []
    for thought, action in recent:
        messages.append({"role": "assistant", "content": f"Thought: {thought}\nAction: {action}"})

    rendered = format_observation(observation, show_admissible=show_admissible)
    messages.append({"role": "user", "content": rendered})

    if reflect_now:
        messages.append({"role": "user", "content": REFLECT_MESSAGE})

    return messages
