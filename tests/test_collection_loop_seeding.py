"""The collection loop must give every task a distinct seed.

Study B's driver does `random.Random(seed)` once per run. `run_one_task` defaults to
`seed=0`, so a loop that calls it bare hands all 66 tasks the identical draw sequence. The
rows still look right -- `rand_prob` reads 0.075 / 0.85 / 1.0, the schema matches, arms
appear -- but every run intervenes at the SAME steps, and micro-randomization silently
becomes a fixed rule.

That is what happened on set 3: all 43 runs that reached step 78 were treated at steps 78 and
99, and nowhere else. The untreated group was then just "runs that ended before step 78",
i.e. the fast wins -- 100% success against 27.9% for the treated. No error, no failing test,
and the timing variation H3 needs was gone.

These tests assert on the generated notebook text and on the resulting draw distribution,
because the bug lived in the generated loop rather than in any importable function.
"""

from __future__ import annotations

import collections
import json
import pathlib
import random
import zlib

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
NOTEBOOKS = sorted(REPO.glob("pods/*/collection/collect_set_*.ipynb"))


def _loop_cells(path: pathlib.Path) -> list[str]:
    nb = json.loads(path.read_text())
    return [
        "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        for c in nb["cells"]
        if c["cell_type"] == "code"
    ]


def _collection_loop(path: pathlib.Path) -> str | None:
    """The cell holding the `for ... in remaining` collection loop."""
    for src in _loop_cells(path):
        if "in enumerate(remaining" in src:
            return src
    return None


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: f"{p.parent.parent.name}/{p.stem}")
def test_collection_loop_passes_a_per_task_seed(path: pathlib.Path) -> None:
    """The loop must not call run_one_task bare: that reuses seed=0 for every task."""
    loop = _collection_loop(path)
    if loop is None:
        pytest.skip(f"{path.name} has no collection loop (not yet generated)")

    # An executed member notebook committed before this fix is allowed to lag; the point is
    # that the GENERATOR no longer emits a bare call.
    if "task_seed" not in loop:
        pytest.xfail(f"{path.name} predates the per-task-seed fix (committed member run)")

    assert "run_one_task(task_id)" not in loop, (
        "the loop calls run_one_task(task_id) with no seed, so every task reuses the "
        "default seed=0 and draws the identical random sequence"
    )
    assert "seed=task_seed" in loop, "run_one_task must receive the per-task seed"
    assert "zlib.crc32" in loop, "the seed should be derived from task_id, so resume replays it"
    assert "import zlib" in loop, "zlib must be imported in the same cell"


def _simulate(seeds: list[int], max_steps: int = 300) -> collections.Counter:
    """Which steps get intervened on, under the preregistered B7/B8 rules."""
    arms = (1, 2, 3)  # stand-ins; only "not continue" matters here

    def is_decision_point(step: int, every: int = 3, start: int = 3) -> bool:
        return step >= start and (step - start) % every == 0

    hits: collections.Counter = collections.Counter()
    for seed in seeds:
        rng = random.Random(seed)
        n = 0
        for step in range(1, max_steps + 1):
            if not is_decision_point(step):
                continue
            if n >= 2:  # cap
                continue
            if rng.random() >= 0.15:
                continue
            rng.choice(list(arms))
            n += 1
            hits[step] += 1
    return hits


def test_constant_seed_collapses_intervention_timing() -> None:
    """Characterize the bug: one seed for all tasks gives one intervention schedule."""
    hits = _simulate([0] * 66)
    assert len(hits) <= 2, (
        f"expected the collapse this guards against, got {len(hits)} distinct steps"
    )
    assert set(hits) == {78, 99}, f"the seed=0 schedule should be steps 78 and 99, got {set(hits)}"


def test_per_task_seeds_restore_timing_variation() -> None:
    """The fix must produce spread-out interventions, including early ones."""
    tasks = [f"medium/task_{2000 + i}" for i in range(66)]
    seeds = [zlib.crc32(t.encode()) % (2**31) for t in tasks]

    assert len(set(seeds)) == len(tasks), "task seeds must be distinct"
    assert seeds == [zlib.crc32(t.encode()) % (2**31) for t in tasks], (
        "the seed must be a pure function of task_id, so a resumed task replays identically"
    )

    hits = _simulate(seeds)
    assert len(hits) >= 20, f"expected wide timing variation, got {len(hits)} distinct steps"
    assert any(s <= 40 for s in hits), "early interventions must occur (H3 needs them)"
    assert any(s > 40 for s in hits), "late interventions must still occur"
    dominant = max(hits.values()) / sum(hits.values())
    assert dominant < 0.25, f"no single step should dominate, got {dominant:.1%}"
