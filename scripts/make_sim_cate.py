#!/usr/bin/env python3
"""Generate `sim-cate`: simulated agent-like data with KNOWN intervention effects.

Rung 1 of the data ladder. Every estimator is tested here first, because the true per-row
effect is written into the file, so an estimate can be scored against the truth before anyone
trusts it on real agent runs.

This is simulated data. It says nothing about real agents: it only tells us whether our
estimators recover an effect we chose ourselves.

The effect function encodes the three patterns the project expects to find, so a correct
estimator should recover them:
  - rollback (T2) helps after a long stall: there is something to undo
  - reflect (T1) helps a little early in a run: a nudge before the agent commits
  - both hurt a run making steady progress: the "sleeping dog" case

Usage:
    python scripts/make_sim_cate.py                       # data/sim/sim_cate.parquet
    python scripts/make_sim_cate.py --n-tasks 2000 --seed 1

Owner: the lead. Due: Week 2.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ARMS = (0, 1, 2)  # T0 continue, T1 reflect, T2 roll back
ARM_PROBS = (1 / 3, 1 / 3, 1 / 3)  # known randomization probabilities
DEFAULT_N_TASKS = 1000
DEFAULT_POINTS_PER_TASK = 2

# Columns a model may use. Everything starting with `true_` is ground truth, never a feature.
FEATURE_COLUMNS = (
    "step",
    "repeated_actions",
    "steps_since_progress",
    "invalid_action_rate",
    "tokens_used",
)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def simulate(
    n_tasks: int = DEFAULT_N_TASKS,
    points_per_task: int = DEFAULT_POINTS_PER_TASK,
    seed: int = 0,
) -> pd.DataFrame:
    """Simulate decision points with known per-row effects.

    One row per (decision point, assigned arm): each decision point appears once per arm, which
    is what Study A's branching design produces.

    Args:
        n_tasks: number of tasks. Tasks are the clustering unit, as in the real studies.
        points_per_task: decision points per task (one early, one late).
        seed: RNG seed, so the dataset is reproducible.

    Returns:
        A dataframe with features, the assigned arm and its known probability, the realized
        outcome, and the true effect of each intervention for that row.
    """
    rng = np.random.default_rng(seed)
    n_points = n_tasks * points_per_task

    task_index = np.repeat(np.arange(n_tasks), points_per_task)
    task_id = np.array([f"sim-task-{i:05d}" for i in task_index])
    # Tasks differ in difficulty, which is why effects are clustered by task.
    task_difficulty = np.repeat(rng.normal(0.0, 0.6, size=n_tasks), points_per_task)

    # One early and one late decision point per task.
    position = np.tile(np.arange(points_per_task), n_tasks)
    step = 3 + position * 12 + rng.integers(0, 3, size=n_points)
    early = position == 0

    # Trace features.
    stall = rng.poisson(1.0 + 2.0 * (~early), size=n_points)  # longer stalls later in a run
    repeated_actions = rng.poisson(0.5 + 0.8 * (stall >= 3), size=n_points)
    invalid_action_rate = np.clip(rng.beta(1.5, 8.0, size=n_points), 0.0, 1.0)
    tokens_used = (step * rng.normal(420, 60, size=n_points)).clip(100).astype(int)

    # "Steady progress" means a short stall and little repetition: the sleeping dogs.
    progressing = (stall <= 1) & (repeated_actions == 0)
    long_stall = stall >= 3

    # Baseline success under T0, centred in the 40-70% window the project targets.
    trouble = 0.45 * stall + 0.35 * repeated_actions + 2.0 * invalid_action_rate + task_difficulty
    trouble_z = (trouble - trouble.mean()) / trouble.std()
    p0 = np.clip(_sigmoid(0.45 - 0.55 * trouble_z), 0.02, 0.98)

    # KNOWN effects, built from the three intended patterns.
    tau1 = np.where(early, 0.08, -0.01) + 0.05 * long_stall - 0.14 * progressing
    tau2 = 0.02 + 0.20 * long_stall - 0.18 * progressing - 0.04 * early

    p1 = np.clip(p0 + tau1, 0.01, 0.99)
    p2 = np.clip(p0 + tau2, 0.01, 0.99)
    # Recompute after clipping so the stored truth matches the stored probabilities exactly.
    tau1 = p1 - p0
    tau2 = p2 - p0

    # Each decision point is continued under every arm (Study A's paired design).
    rows = []
    for arm in ARMS:
        p_arm = (p0, p1, p2)[arm]
        rows.append(
            pd.DataFrame(
                {
                    "task_id": task_id,
                    "run_id": [f"sim-run-{i:06d}" for i in range(n_points)],
                    "branch_id": [f"sim-branch-{i:06d}-t{arm}" for i in range(n_points)],
                    "study": "sim-cate",
                    "step": step,
                    "decision_point": True,
                    "arm": arm,
                    "rand_prob": ARM_PROBS[arm],
                    "seed": seed,
                    # Features
                    "repeated_actions": repeated_actions,
                    "steps_since_progress": stall,
                    "invalid_action_rate": invalid_action_rate,
                    "tokens_used": tokens_used,
                    # Outcome (schema: success, tokens_used, steps_used)
                    "success": rng.random(n_points) < p_arm,
                    "steps_used": step + rng.integers(1, 20, size=n_points),
                    # Ground truth: never features
                    "true_p_t0": p0,
                    "true_p_t1": p1,
                    "true_p_t2": p2,
                    "true_tau_t1": tau1,
                    "true_tau_t2": tau2,
                }
            )
        )

    df = pd.concat(rows, ignore_index=True)
    return df.sort_values(["task_id", "step", "arm"], ignore_index=True)


def summarize(df: pd.DataFrame) -> str:
    """A short report on the generated data, used by the script and the tests."""
    stalled = df.steps_since_progress >= 3
    progressing = (df.steps_since_progress <= 1) & (df.repeated_actions == 0)
    # "early" means the first decision point of a task, which is how the data is generated.
    early = df.step == df.groupby("task_id")["step"].transform("min")
    t1_stall = df.loc[stalled, "true_tau_t1"].mean()
    t2_stall = df.loc[stalled, "true_tau_t2"].mean()
    t1_early = df.loc[early, "true_tau_t1"].mean()
    t1_prog = df.loc[progressing, "true_tau_t1"].mean()
    t2_prog = df.loc[progressing, "true_tau_t2"].mean()
    lines = [
        f"rows              : {len(df)}  (tasks={df.task_id.nunique()})",
        f"mean success      : {df.success.mean():.3f}",
        f"true ATE  reflect : {df.true_tau_t1.mean():+.4f}",
        f"true ATE rollback : {df.true_tau_t2.mean():+.4f}",
        "",
        "intended patterns (what a correct estimator should recover):",
        f"  rollback after a long stall : {t2_stall:+.4f} (want > 0)",
        f"  reflect  after a long stall : {t1_stall:+.4f}",
        f"  reflect  early in a run     : {t1_early:+.4f} (want > 0)",
        f"  reflect  on steady progress : {t1_prog:+.4f} (want < 0)",
        f"  rollback on steady progress : {t2_prog:+.4f} (want < 0)",
        "",
        f"effect sd : reflect={df.true_tau_t1.std():.3f} rollback={df.true_tau_t2.std():.3f}",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--n-tasks", type=int, default=DEFAULT_N_TASKS)
    parser.add_argument("--points-per-task", type=int, default=DEFAULT_POINTS_PER_TASK)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    from si.paths import get_paths

    out = args.out or get_paths().sim_dir / "sim_cate.parquet"
    df = simulate(args.n_tasks, args.points_per_task, args.seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)

    print(f"wrote {out}")
    print(summarize(df))


if __name__ == "__main__":
    main()
