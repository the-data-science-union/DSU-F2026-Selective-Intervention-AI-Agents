"""Run Study A set 2 collection unattended, exactly as the notebook's Part 5 does.

This is the notebook's loop, not a reimplementation of it: same driver call, same
per-task seed, same store, same ReAct settings read from configs/config.yaml. It
exists so the ~11 h run survives a closed laptop lid and a dropped SSH session,
and so progress lands in a log that can be tailed.

Resume is free: the store marks a task done only once its OUTCOME row lands, so
re-running this picks up exactly where it stopped.
"""

from __future__ import annotations

import os
import re
import sys
import time
import zlib

# Raised BEFORE si.agent.llm_client is imported, because DEFAULT_RETRIES is read at
# import time. DeepInfra answers `429 engine_overloaded` when the shared model is busy,
# and a busy period lasts minutes while the backoff caps each wait at 30 s -- so the
# default of 3 attempts buys only about a minute. That gap ended an earlier Study B run
# at 60/66 tasks after 1.8 h, with the endpoint healthy and the key valid. 40 attempts
# buys the patience an unattended overnight run needs.
os.environ.setdefault("LLM_RETRIES", "40")

sys.path.insert(0, "src")

import yaml
from dotenv import load_dotenv

load_dotenv()

os.environ.setdefault("LLM_MODE", "record")

PERSON, STUDY, SET_INDEX = "om", "study-a", 2
LEVEL = "medium"
MAX_STEPS = 300
N_BRANCH_POINTS = 2

from si.agent.llm_client import DEFAULT_RETRIES  # noqa: E402
from si.data.collect import CollectionStore  # noqa: E402
from si.data.partition import tasks_for_member  # noqa: E402
from si.env import list_tasks  # noqa: E402
from si.studies.driver import collect_study_a_task  # noqa: E402
from si.studies.study_a import DEFAULT_ARMS  # noqa: E402
from si.tracking import init_run  # noqa: E402


# --- the member functions (A7 / A8), identical to the notebook's Part 3b ---------------
def my_choose_branch_points(run_length, n_points, rng):
    """Pick the steps to branch from: one early, one late."""
    if n_points < 0:
        raise ValueError(f"n_points cannot be negative, got {n_points}")
    if n_points == 0:
        return []
    eligible = [s for s in range(1, max(run_length - 1, 1))]
    if not eligible:
        return []
    midpoint = run_length // 2
    halves = [
        [s for s in eligible if s < midpoint],
        [s for s in eligible if s >= midpoint],
    ]
    picks: list[int] = []
    for i in range(n_points):
        preferred, other = halves[i % 2], halves[(i + 1) % 2]
        pool = [s for s in preferred if s not in picks] or [s for s in other if s not in picks]
        if not pool:
            break
        picks.append(rng.choice(pool))
    return sorted(picks)


def my_assign_arms(arms=None, n_seeds=1):
    """One (arm, seed) pair per continuation to run from a branch point."""
    arms = DEFAULT_ARMS if arms is None else arms
    if not arms:
        raise ValueError("arms cannot be empty: there would be nothing to compare")
    if n_seeds < 1:
        raise ValueError(f"n_seeds must be at least 1, got {n_seeds}")
    return [(arm, seed) for arm in arms for seed in range(n_seeds)]


def main() -> int:
    with open("configs/config.yaml") as fh:
        react_settings = yaml.safe_load(fh)["react"]

    all_tasks = list_tasks("textworld", LEVEL)
    partition = tasks_for_member(all_tasks, STUDY, SET_INDEX)
    store = CollectionStore.for_member(STUDY, SET_INDEX)

    print(f"study-a set {SET_INDEX} | person={PERSON}", flush=True)
    print(f"model   : {os.environ.get('LLM_MODEL')}", flush=True)
    print(f"mode    : {os.environ.get('LLM_MODE')}  retries={DEFAULT_RETRIES}", flush=True)
    print(f"react   : {react_settings}", flush=True)
    print(f"store   : {store.dir}", flush=True)
    print(f"tasks   : {len(partition.tasks)}  max_steps={MAX_STEPS}", flush=True)

    # Sanity: all three arms must be in the design, or the whole point is lost.
    assert len(my_assign_arms()) == 3, "expected 3 continuations per branch point"

    run = init_run(
        person=PERSON,
        desc=f"collection-set-{SET_INDEX}",
        team=STUDY,
        project="si-collection",
        job_type="collect",
        group=STUDY,
        tags=[STUDY, "collection", f"set-{SET_INDEX}"],
        config={
            "study": STUDY,
            "set_index": SET_INDEX,
            "model": os.environ.get("LLM_MODEL"),
            "level": LEVEL,
            "max_steps": MAX_STEPS,
            "n_branch_points": N_BRANCH_POINTS,
            "llm_retries": DEFAULT_RETRIES,
            **{f"react_{k}": v for k, v in react_settings.items()},
        },
    )
    print(f"w&b     : {getattr(run, 'name', '(none)')}", flush=True)

    remaining = store.remaining(partition.tasks)
    done_already = len(partition.tasks) - len(remaining)
    print(
        f"\n{len(partition.tasks)} tasks | {done_already} already done | {len(remaining)} to go\n",
        flush=True,
    )

    wins = tokens = continuations = 0
    failures: list[str] = []
    # Consecutive-failure breaker. With LLM_RETRIES=40 a single call can burn ~98 min
    # (40 attempts x 120 s timeout + 18 min of capped backoff), so a sustained network
    # loss makes every task spend a full ladder and then 'fail' -- 66 tasks x 98 min is
    # ~108 h of an unattended run doing nothing and exiting 0. That is the real cause of
    # the 7 h stall seen on set 3. Three in a row means the endpoint is gone, not that
    # three tasks are unlucky.
    consecutive_failures = 0
    t0 = time.time()

    for i, task_id in enumerate(remaining, start=1):
        started = time.time()
        # A DISTINCT, STABLE seed per task: derived from the task id so a resumed task
        # replays identically, and distinct so all 66 tasks do not share one draw
        # sequence (that collapse voided an earlier set while erroring nowhere).
        task_seed = zlib.crc32(task_id.encode()) % (2**31)

        try:
            result = collect_study_a_task(
                task_id,
                choose_branch_points=my_choose_branch_points,
                assign_arms=my_assign_arms,
                n_branch_points=N_BRANCH_POINTS,
                seed=task_seed,
                max_steps=MAX_STEPS,
                agent_kwargs=react_settings,
            )
            rows, outcomes = result.trace, result.outcomes
        except Exception as exc:  # noqa: BLE001
            # One bad task must not end an 11 h run. It stays unfinished (no outcome row),
            # so a later resume retries just that task.
            failures.append(task_id)
            consecutive_failures += 1
            print(
                f"  [{done_already + i}/{len(partition.tasks)}] {task_id}  "
                f"FAILED: {type(exc).__name__}: {exc}",
                flush=True,
            )
            if consecutive_failures >= 3:
                print(
                    "3 consecutive task failures -- aborting rather than burning hours on a "
                    "dead endpoint. Collected tasks are safe on disk; re-run to resume.",
                    flush=True,
                )
                break
            continue

        # Assert VALUES, not just that it ran: a structurally perfect single-arm set is
        # the failure that survives review and dies at analysis.
        #
        # But "all three arms" is only required WHEN THERE IS A BRANCH POINT. A baseline
        # that wins in 1-2 steps yields no eligible branch step at all (step 0 and the
        # final step are both excluded by design), so it legitimately produces a lone
        # arm-0 baseline row and no continuations. Rejecting that drops a real fast win
        # from the set; the first version of this guard did exactly that to task_2175.
        # The honest invariant: every CONTINUATION set must cover all three arms.
        arms_here = sorted({o.arm for o in outcomes})
        conts = [o for o in outcomes if o.branch_id is not None]
        # Check arm coverage PER BRANCH POINT, not as a union over the task. A union check
        # passes a task whose first branch point has all three arms while the second has only
        # T0 -- an unpaired branch point inside a paired design, which is exactly what the
        # analysis cannot tolerate. `_run_branch` returns outcome=None when the replay hits a
        # finished game, so a short branch point genuinely can yield fewer arms.
        per_point: dict[str, set[int]] = {}
        for o in conts:
            m = re.search(r"-s(\d+)-", o.branch_id)
            if m:
                per_point.setdefault(m.group(1), set()).add(o.arm)
        incomplete = {k: sorted(v) for k, v in per_point.items() if sorted(v) != [0, 1, 2]}
        if incomplete:
            failures.append(f"{task_id} (incomplete branch points={incomplete})")
            print(
                f"  !! {task_id} branch point(s) missing arms: {incomplete} -- NOT written",
                flush=True,
            )
            continue
        if not conts:
            # Keep it: a 1-2 step win is real data the baseline rate needs. Say so, so
            # nobody later reads 1 outcome as a truncated task.
            print(
                f"       note: {task_id} won in {outcomes[0].steps_used} steps, too short "
                "for any branch point -- baseline kept, no continuations by design",
                flush=True,
            )

        store.append_trace(rows)
        store.append_outcomes(outcomes)  # last: this is what marks the task done
        consecutive_failures = 0

        # Count CONTINUATIONS, not all outcomes. Each task writes one baseline plus six
        # continuations, and baselines succeed at a higher rate (0.46 vs 0.37 on set 2), so
        # including them biases the running rate upward -- the same baseline/T0 conflation
        # ved-set-1.md warns about, reproduced in the progress line.
        wins += sum(int(o.success) for o in conts)
        tokens += sum(o.tokens_used for o in outcomes)
        continuations += len(conts)
        n_done = done_already + i
        rate = wins / continuations
        spent = tokens * 0.05 / 1e6
        eta_min = (time.time() - t0) / i * (len(remaining) - i) / 60

        try:
            run.log(
                {
                    "tasks_done": n_done,
                    "continuations": continuations,
                    "task_success": sum(int(o.success) for o in outcomes) / len(outcomes),
                    "running_success_rate": rate,
                    "tokens_used": sum(o.tokens_used for o in outcomes),
                }
            )
        except Exception as exc:  # noqa: BLE001
            print(f"       (W&B logging failed: {exc}. Data is safe on disk.)", flush=True)

        won_here = sum(int(o.success) for o in conts)
        print(
            f"  [{n_done}/{len(partition.tasks)}] {task_id}  "
            f"{won_here}/{len(outcomes)} won  arms={arms_here}  "
            f"({time.time() - started:.0f}s)",
            flush=True,
        )
        print(
            f"        so far: {rate:.0%} success over {continuations} continuations | "
            f"${spent:.3f} | ~{eta_min:.0f} min left",
            flush=True,
        )

    print(f"\n{store.progress(partition.tasks)}", flush=True)
    print(store.counts(), flush=True)
    if failures:
        print(f"\n{len(failures)} task(s) did not land (resume will retry): {failures}", flush=True)
    print(f"\nelapsed: {(time.time() - t0) / 3600:.2f} h", flush=True)

    try:
        run.finish()
    except Exception:  # noqa: BLE001
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
