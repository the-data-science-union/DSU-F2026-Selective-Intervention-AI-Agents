"""Built-in experiments that ship with the repo.

These need no model and no GPU, so every member can run one in their first week.

Owner: P1 Infrastructure. Due: Week 2.
"""

from typing import Any

from si.agent.registry import make_agent
from si.env import list_tasks, make_env
from si.runner.registry import builtin


@builtin("env_smoke")
def env_smoke(cfg: Any, ctx) -> dict:
    """Play tasks with an agent, then verify replay determinism.

    This is the check that the project's checkpoint mechanism works: for each task we take K
    random actions, then replay the same actions from a fresh start and compare the final
    observation. `replay_match_rate` must be 1.0. Anything less means branching would not give
    every arm the same starting state, which would invalidate Study A.

    Config keys (see configs/experiment/lead/env_smoke.yaml):
        env.name: which environment to use.
        env.split: difficulty level or split to draw tasks from.
        agent: which agent acts (default `random`, which needs no model).
        n_tasks: how many tasks to check.
        steps: how many actions per task.

    Returns:
        steps_mean, replay_match_rate, won_rate, n_tasks.
    """
    env_cfg = cfg.get("env", {}) if hasattr(cfg, "get") else {}
    env_name = env_cfg.get("name", "textworld")
    split = env_cfg.get("split") or env_cfg.get("default_level")
    n_tasks = int(cfg.get("n_tasks", 3))
    steps = int(cfg.get("steps", 10))
    agent_name = cfg.get("agent", "random") if hasattr(cfg, "get") else "random"

    tasks = list_tasks(env_name, split=split)
    if not tasks:
        raise FileNotFoundError(
            f"No {env_name} tasks found. Run `make data` to generate the task set, then "
            f"try again. To see where the project looks, run `python -m si.paths`."
        )
    selected = tasks[:n_tasks]
    ctx.logger.info(
        "checking %d/%d %s task(s) with the %s agent",
        len(selected), len(tasks), env_name, agent_name,
    )  # fmt: skip

    step_counts, matches, wins = [], [], []
    for task in selected:
        agent = make_agent(agent_name, seed=ctx.seed)
        with make_env(env_name, task) as env:
            observation = env.reset()
            for _ in range(steps):
                if observation.done or not observation.admissible_commands:
                    break
                observation = env.step(agent.act(observation, env.history))

            actions, final = env.history, observation
            replayed = env.replay(actions)
            matched = (
                replayed.text == final.text
                and replayed.score == final.score
                and replayed.won == final.won
                and replayed.admissible_commands == final.admissible_commands
            )

        step_counts.append(len(actions))
        matches.append(matched)
        wins.append(final.won)
        ctx.logger.info(
            "  %-24s steps=%-3d score=%-4g won=%-5s replay=%s",
            task, len(actions), final.score, final.won, "ok" if matched else "MISMATCH",
        )  # fmt: skip

    metrics = {
        "agent": agent_name,
        "n_tasks": len(selected),
        "steps_mean": sum(step_counts) / len(step_counts),
        "replay_match_rate": sum(matches) / len(matches),
        "won_rate": sum(wins) / len(wins),
    }
    if metrics["replay_match_rate"] < 1.0:
        ctx.logger.error(
            "Replay did not reproduce every final state. This breaks the checkpoint mechanism "
            "Study A depends on: please report it in #help."
        )
    return metrics
