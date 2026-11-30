"""Collect the ground-truth slice: held-out states replayed many times per arm.

Why this exists: Study A runs ONE seed per (state, arm), so a per-state effect is a
single Bernoulli difference in {-1, 0, +1} -- unestimable. This slice replays the same
restored state `seeds_per_arm` times per arm, so the observed difference IS the effect
at that state, with no modelling assumptions. It is the only way to score a CATE
estimator against a known answer; without it there is no way to tell a working learner
from a broken one.

Honest limit, measured by simulation before writing this: at 5 seeds the per-state SD
is still ~0.31, so this does NOT make individual per-state effects precise. Its value is
the AGGREGATE check -- does an estimator recover roughly the right answer where we know it.

States are held out from Study A's branch points: same tasks, but branch steps that
Study A did NOT use, so this slice is not a re-run of training data.

Reuses driver._run_branch, so a continuation here means exactly what it means in Study A.
Resumable: a state counts as done only once all its outcome rows land.
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("LLM_RETRIES", "40")
sys.path.insert(0, "src")

import yaml
from dotenv import load_dotenv

load_dotenv()
os.environ.setdefault("LLM_MODE", "record")

from si.agent.interventions import Intervention  # noqa: E402
from si.data.collect import CollectionStore  # noqa: E402
from si.studies.driver import _run_branch  # noqa: E402

LEVEL = "medium"
MAX_STEPS = 300
ROLLBACK_STEPS = 3
ARMS = (Intervention.T0_CONTINUE, Intervention.T1_REFLECT, Intervention.T2_ROLLBACK)
OUT_DIR = Path("results/ground-truth")


def held_out_states(n_states: int) -> list[tuple[str, int]]:
    """Pick (task_id, branch_step) pairs that Study A did NOT branch at.

    Held out so the slice validates an estimator on unseen states rather than scoring it
    on its own training points.
    """
    used: dict[str, set[int]] = {}
    lengths: dict[str, int] = {}
    for s in (1, 2, 3):
        p = Path(f"results/study-a/set-{s}/outcomes.jsonl")
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            o = json.loads(line)
            if o["branch_id"]:
                import re

                m = re.search(r"-s(\d+)-", o["branch_id"])
                if m:
                    used.setdefault(o["task_id"], set()).add(int(m.group(1)))
            else:
                lengths[o["task_id"]] = o["steps_used"]

    rng = random.Random(20261129)
    candidates: list[tuple[str, int]] = []
    for task, length in sorted(lengths.items()):
        if length < 8:  # too short to hold out a distinct step
            continue
        taken = used.get(task, set())
        free = [s for s in range(2, length - 1) if s not in taken]
        if free:
            candidates.append((task, rng.choice(free)))
    rng.shuffle(candidates)
    return sorted(candidates[:n_states])


def baseline_prefix(task_id: str) -> list[str]:
    """The baseline's own action sequence, read from the collected trace."""
    for s in (1, 2, 3):
        p = Path(f"results/study-a/set-{s}/trace.jsonl")
        if not p.exists():
            continue
        rows = []
        for line in p.read_text().splitlines():
            if not line.strip() or task_id not in line:
                continue
            r = json.loads(line)
            if r["task_id"] == task_id and r["branch_id"] is None:
                rows.append(r)
        if rows:
            rows.sort(key=lambda r: r["step"])
            return [r["action"] for r in rows]
    return []


def main() -> int:
    cfg = yaml.safe_load(Path("configs/study/ground_truth.yaml").read_text())
    n_states = int(cfg["n_states"])
    seeds_per_arm = int(cfg["seeds_per_arm"])
    with open("configs/config.yaml") as fh:
        react = yaml.safe_load(fh)["react"]

    store = CollectionStore(OUT_DIR)
    states = held_out_states(n_states)
    print(f"ground-truth slice | {len(states)} states x {len(ARMS)} arms x {seeds_per_arm} seeds")
    print(f"  = {len(states) * len(ARMS) * seeds_per_arm} continuations")
    print(f"  store: {store.dir}")
    print(f"  react: {react}")
    print(f"  retries: {os.environ['LLM_RETRIES']}", flush=True)

    # a state is done when it has arms*seeds outcome rows
    existing: dict[str, int] = {}
    if store.outcome_path.exists():
        for line in store.outcome_path.read_text().splitlines():
            if line.strip():
                o = json.loads(line)
                key = f"{o['task_id']}|{o['branch_id'].rsplit('-', 3)[0] if o['branch_id'] else ''}"
                existing[key] = existing.get(key, 0) + 1
    need = len(ARMS) * seeds_per_arm

    t0 = time.time()
    consecutive_failures = 0
    for i, (task_id, step) in enumerate(states, start=1):
        gid = f"gt-{task_id.replace('/', '-')}-s{step}"
        if existing.get(f"{task_id}|{gid}", 0) >= need:
            print(
                f"  [{i}/{len(states)}] {task_id} s{step} already complete -- skipping", flush=True
            )
            continue
        prefix = baseline_prefix(task_id)
        if len(prefix) <= step:
            print(f"  !! {task_id}: prefix {len(prefix)} <= step {step}, skipping", flush=True)
            continue

        started = time.time()
        rows, outs = [], []
        failed = False
        for arm in ARMS:
            for seed in range(seeds_per_arm):
                bid = f"{gid}-{arm.name}-{seed}"
                try:
                    br = _run_branch(
                        task_id=task_id,
                        prefix=prefix,
                        branch_step=step,
                        arm=arm,
                        seed=seed,
                        branch_id=bid,
                        max_steps=MAX_STEPS,
                        env_name="textworld",
                        rollback_steps=ROLLBACK_STEPS,
                        agent_kwargs=react,
                    )
                except Exception as exc:  # noqa: BLE001
                    print(f"  !! {bid} raised {type(exc).__name__}: {exc}", flush=True)
                    failed = True
                    break
                if br.outcome is None:
                    print(f"  !! {bid} produced no outcome, skipping state", flush=True)
                    failed = True
                    break
                rows.extend(br.trace)
                outs.append(br.outcome)
            if failed:
                break

        if failed or len(outs) != need:
            consecutive_failures += 1
            print(
                f"  [{i}/{len(states)}] {task_id} s{step} INCOMPLETE "
                f"({len(outs)}/{need}) -- not written",
                flush=True,
            )
            if consecutive_failures >= 3:
                print("3 consecutive failures -- aborting; check the endpoint", flush=True)
                return 1
            continue
        consecutive_failures = 0

        store.append_trace(rows)
        store.append_outcomes(outs)
        wins = sum(int(o.success) for o in outs)
        by_arm = {a.name: sum(int(o.success) for o in outs if o.arm == int(a)) for a in ARMS}
        eta = (time.time() - t0) / i * (len(states) - i) / 60
        print(
            f"  [{i}/{len(states)}] {task_id} s{step}  {wins}/{need} won  {by_arm}  "
            f"({time.time() - started:.0f}s)  ~{eta:.0f} min left",
            flush=True,
        )

    print(f"\nelapsed {(time.time() - t0) / 3600:.2f} h")
    print(store.counts(), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
