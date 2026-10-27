#!/usr/bin/env python3
"""Generate `sim-cate`: simulated agent-like data with KNOWN intervention effects.

Rung 1 of the data ladder (see SETUP.md). Every estimator is tested here first, because the
true per-state effect is written into the file, so we can check an estimate against the truth
before trusting it on real agent runs.

This is simulated data. It is NOT agent behaviour and tells us nothing about real effects: it
only tells us whether our estimators recover an effect we chose ourselves.

Design, kept deliberately simple and readable:
- One row per decision point, grouped into tasks (so clustering by task has something to bite on).
- Features mimic the real trace features: step index, repeated actions, stalling, invalid-action
  rate, tokens used.
- Arms T0 (continue), T1 (reflect), T2 (roll back), assigned at random with known probabilities.
- The true effect varies by state: reflect helps most when the agent is stalling or looping, and
  slightly harms runs that are doing fine ("sleeping dogs"). Roll back is stronger but costlier.

Usage:
    python scripts/make_sim_cate.py                     # writes data/sim/sim_cate.parquet
    python scripts/make_sim_cate.py --n-tasks 400 --seed 0 --out path.parquet

Owner: the lead. Due: Week 2.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ARMS = (0, 1, 2)  # T0 continue, T1 reflect, T2 rollback
ARM_PROBS = (1 / 3, 1 / 3, 1 / 3)
DEFAULT_OUT = Path("data/sim/sim_cate.parquet")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def simulate(n_tasks: int = 500, points_per_task: int = 6, seed: int = 0) -> pd.DataFrame:
    """Simulate decision points with known per-state effects.

    Args:
        n_tasks: number of tasks (the clustering unit).
        points_per_task: decision points per task.
        seed: RNG seed, so the dataset is reproducible.

    Returns:
        One row per decision point, with features, the assigned arm, the realized outcome, and
        the true success probability and effect of every arm for that state.
    """
    rng = np.random.default_rng(seed)
    n = n_tasks * points_per_task

    task_id = np.repeat([f"sim-task-{i:04d}" for i in range(n_tasks)], points_per_task)
    # A per-task difficulty offset: tasks differ, which is why we cluster by task.
    task_difficulty = np.repeat(rng.normal(0.0, 0.6, size=n_tasks), points_per_task)

    step = np.tile(np.arange(1, points_per_task + 1) * 3, n_tasks)
    repeated_actions = rng.poisson(0.8, size=n) + (step > 9) * rng.poisson(0.6, size=n)
    steps_since_progress = rng.poisson(1.2 + 0.25 * (step / 3), size=n)
    invalid_action_rate = np.clip(rng.beta(1.5, 8.0, size=n), 0, 1)
    tokens_used = (step * rng.normal(420, 60, size=n)).clip(100).astype(int)

    # How much trouble the run is in. Positive = heading for failure.
    trouble = (
        0.45 * repeated_actions
        + 0.35 * steps_since_progress
        + 2.0 * invalid_action_rate
        + 0.05 * step
        + task_difficulty
    )
    # Baseline success probability under T0 (continue), centred near the 40-70% window.
    p0 = _sigmoid(0.9 - 0.55 * (trouble - trouble.mean()) / trouble.std())

    # KNOWN effects. Reflect helps a run in trouble and mildly harms a healthy one; roll back is
    # stronger where there is something to undo (looping) and more harmful when things are fine.
    z = (trouble - trouble.mean()) / trouble.std()
    tau1 = 0.16 * z - 0.05
    tau2 = 0.22 * np.clip(z, 0, None) - 0.09 + 0.03 * (repeated_actions >= 2)

    p1 = np.clip(p0 + tau1, 0.01, 0.99)
    p2 = np.clip(p0 + tau2, 0.01, 0.99)
    # Recompute effects after clipping so the stored truth matches the stored probabilities.
    tau1 = p1 - p0
    tau2 = p2 - p0

    arm = rng.choice(ARMS, size=n, p=ARM_PROBS)
    rand_prob = np.array(ARM_PROBS)[arm]
    p_assigned = np.where(arm == 0, p0, np.where(arm == 1, p1, p2))
    success = rng.random(n) < p_assigned

    return pd.DataFrame(
        {
            "task_id": task_id,
            "run_id": [f"sim-run-{i:05d}" for i in range(n)],
            "study": "sim-cate",
            "step": step,
            "decision_point": True,
            "arm": arm.astype(int),
            "rand_prob": rand_prob,
            "seed": seed,
            # Features (what an estimator is allowed to use)
            "repeated_actions": repeated_actions.astype(int),
            "steps_since_progress": steps_since_progress.astype(int),
            "invalid_action_rate": invalid_action_rate,
            "tokens_used": tokens_used,
            # Outcome
            "success": success,
            # Ground truth (for scoring estimators; never a feature)
            "true_p_t0": p0,
            "true_p_t1": p1,
            "true_p_t2": p2,
            "true_effect_t1": tau1,
            "true_effect_t2": tau2,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-tasks", type=int, default=500)
    parser.add_argument("--points-per-task", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    df = simulate(n_tasks=args.n_tasks, points_per_task=args.points_per_task, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)

    print(f"wrote {args.out}  rows={len(df)}  tasks={df.task_id.nunique()}")
    print(f"  mean success      : {df.success.mean():.3f}")
    print(f"  true ATE T1 (reflect) : {df.true_effect_t1.mean():+.3f}")
    print(f"  true ATE T2 (rollback): {df.true_effect_t2.mean():+.3f}")
    print(f"  effect spread T1  : {df.true_effect_t1.std():.3f} (heterogeneity to recover)")


if __name__ == "__main__":
    main()
