"""Built-in experiments that ship with the repo.

These need no model and no GPU, so every member can run one in their first week.

Owner: P1 Infrastructure. Due: Week 2.
"""

from typing import Any

from si.agent.registry import make_agent
from si.env import list_tasks, make_env
from si.runner.registry import builtin
from si.studies.calibration import summarize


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


@builtin("pilot")
def pilot(cfg: Any, ctx) -> dict:
    """Measure the agent's success rate at one (tier, step-budget) cell: the calibration gate.

    This is task P2, and it is the gate on all collection. Intro week ran `easy` at
    `max_steps=30` and measured a 0.0 win rate across every episode and every seed. At that
    operating point every treatment effect is exactly 0 **by construction**, and nothing in the
    code objects -- a full 3,000-continuation collection would burn GPU hours and return a clean
    table of zeros.

    So before either study collects anything, one cell has to be shown to satisfy two
    conditions at once: the success rate sits inside the preregistered 0.40-0.70 window, and the
    outcome actually varies. `si.studies.calibration.summarize` checks both and prints a verdict.

    Config keys (see configs/experiment/lead/pilot.yaml):
        env.level: the tier to measure.
        max_steps: the step budget. Not 30.
        n_tasks: episodes to run. 30 separates 0.15 from 0.50.
        agent: `random` gives the floor; rerun with `llm` for the real number.

    Returns:
        success_rate, outcome_variance, in_target_window, has_variance, usable, verdict,
        and the cell's identity, so several runs in the `calibration-pilot` group can be
        compared side by side on one W&B leaderboard.
    """
    env_cfg = cfg.get("env", {}) if hasattr(cfg, "get") else {}
    env_name = env_cfg.get("name", "textworld")
    tier = env_cfg.get("level") or env_cfg.get("split") or env_cfg.get("default_level")
    budget = int(cfg.get("max_steps", 300))
    n_tasks = int(cfg.get("n_tasks", 30))
    agent_name = cfg.get("agent", "random") if hasattr(cfg, "get") else "random"

    if budget <= 30:
        ctx.logger.warning(
            "max_steps=%d is at or below the intro-week default, which measured a 0.0 win "
            "rate on every episode and every seed. Expect zero variance.", budget,
        )  # fmt: skip

    tasks = list_tasks(env_name, split=tier)
    if not tasks:
        raise FileNotFoundError(
            f"No {env_name} tasks found for tier {tier!r}. Run `make data` first."
        )

    ctx.logger.info(
        "pilot: %s@%d, %d episode(s), %s agent", tier, budget, n_tasks, agent_name,
    )  # fmt: skip

    # ReAct settings come from the config so the preregistered `show_admissible` decision is
    # recorded with the run rather than hard-coded. Ignored by the random agent.
    react_cfg = cfg.get("react", {}) if hasattr(cfg, "get") else {}
    agent_kwargs: dict = {}
    if agent_name == "llm":
        for key in ("show_admissible", "max_history", "temperature", "max_tokens"):
            if key in react_cfg:
                agent_kwargs[key] = react_cfg[key]

    outcomes: list[bool] = []
    steps_to_win: list[int] = []
    parse_failures = 0
    agent_steps = 0
    for i in range(n_tasks):
        task = tasks[i % len(tasks)]
        agent = make_agent(agent_name, seed=ctx.seed + i, **agent_kwargs)
        with make_env(env_name, task) as env:
            observation = env.reset()
            for _ in range(budget):
                if observation.done or not observation.admissible_commands:
                    break
                observation = env.step(agent.act(observation, env.history))
        outcomes.append(bool(observation.won))
        if observation.won:
            steps_to_win.append(int(observation.step))
        stats = getattr(agent, "stats", None)
        if stats is not None:
            parse_failures += stats.fallbacks
            agent_steps += stats.steps

    result = summarize(tier, budget, outcomes, steps_to_win=steps_to_win or None)

    # The fallback rate counts steps where no admissible command could be found in the reply.
    #
    # Measured on Mistral-Small-24B, 2026-11-14: 94.9% of replies are well formed, and the
    # fallbacks are almost never a formatting problem. They are the model proposing a sensible
    # but currently-invalid command -- `open coffer` when the coffer is already open -- over and
    # over. That is a genuine agent stall, which is the phenomenon this project studies, not a
    # defect in the harness.
    #
    # So this is a NOTICE, not an error. It still matters, because every fallback step replaces
    # the model's choice with a random command: the trajectory after one is no longer a clean
    # observation of the agent. A high rate means stall-heavy tasks, which is informative for
    # Study B's detector and a caveat for Study A's branches.
    parse_failure_rate = parse_failures / agent_steps if agent_steps else 0.0
    if parse_failure_rate > 0.05:
        ctx.logger.warning(
            "The agent proposed a non-admissible command on %.1f%% of steps, and a random "
            "command was substituted. Most of these are genuine stalls (the model repeating an "
            "action the environment no longer accepts), not malformed replies -- but the steps "
            "after a substitution are not the agent's own choices. Worth a look at the "
            "trajectories before reading too much into the success rate.",
            parse_failure_rate * 100,
        )

    ctx.logger.info("%s", result.verdict())
    for note in result.notes:
        ctx.logger.info("  note: %s", note)
    if not result.usable:
        ctx.logger.error(
            "This cell is NOT usable for collection. See src/si/studies/calibration.py "
            "before changing anything else."
        )

    return {
        "tier": tier,
        "max_steps": budget,
        "agent": agent_name,
        "n_episodes": result.n_episodes,
        "success_rate": result.success_rate,
        "outcome_variance": result.outcome_variance,
        "mean_steps_to_win": result.mean_steps_to_win,
        "in_target_window": result.in_target_window,
        "has_variance": result.has_variance,
        "usable": result.usable,
        "verdict": result.verdict(),
        "parse_failure_rate": parse_failure_rate,
        "show_admissible": agent_kwargs.get("show_admissible"),
    }
