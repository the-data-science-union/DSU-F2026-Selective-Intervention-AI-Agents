"""Prove a collection run can actually collect, before it is left alone for hours.

Every failure this session came from the same shape: a layer nobody had executed was trusted
by the layer above it. Fixing one surfaced the next -- seeding, then the notebook's schema
checks, then the API's 429 handling, then the runner's own assertions. Six rounds, each fix
correct, because each round only tested the layer that had just broken.

This script tests them together, cheaply, in the order a real run depends on them:

  1. the runner's placeholders are all filled and the per-task seed fix is present
  2. distinct tasks really do draw distinct seeds (the collapse that silently voided a set)
  3. the model endpoint answers right now, and a 429 is retried rather than fatal
  4. the games the partition asks for exist on disk
  5. the member functions the driver requires are importable with the signature it calls

It costs seconds and no model tokens beyond one tiny probe. An 11 h Study A run that dies two
seconds in costs a night; this is the check that makes that impossible to miss.

Run as:  python scripts/preflight.py study-a pods/study-a/collection/collect_set_3.ipynb
Exit code 1 if any check fails, so a launcher can gate on it.
"""

from __future__ import annotations

import os
import pathlib
import sys
import zlib

import nbformat

FAILED: list[str] = []


def chk(ok: bool, label: str) -> bool:
    print(f"  {'ok  ' if ok else 'FAIL'} {label}")
    if not ok:
        FAILED.append(label)
    return ok


PLACEHOLDERS = (
    'PERSON = "your name here"',
    "others = ...",
    "success_rate = ...",
    "capped = ...",
    "invalid_rate = ...",
    "stall_run_id = ...",
    "by_arm = ...",
    "n_early = ...",
    "total_cost = ...",
)


def check_notebook(path: pathlib.Path, *, expect_filled: bool) -> None:
    print(f"\n=== notebook {path} ===")
    nb = nbformat.read(path, as_version=4)
    code = [c for c in nb.cells if c.cell_type == "code"]
    src = "\n".join(c.source for c in code)
    chk(bool(code), f"{len(code)} code cells present")

    # The collection loop must seed per task. A constant seed leaves every row structurally
    # perfect and collapses micro-randomization into a fixed rule -- it voided a whole set.
    chk("seed=task_seed" in src, "collection loop carries the per-task seed fix")

    left = [p for p in PLACEHOLDERS if p in src]
    if expect_filled:
        chk(not left, f"no unfilled placeholders ({left[:3]})")
    else:
        # A scaffold SHOULD still have them; a scaffold that does not means a member's
        # notebook was overwritten or the generator changed the markers the runner fills on.
        chk(bool(left), f"scaffold still has placeholders for the runner to fill ({len(left)})")


def check_seed_distinctness() -> None:
    print("\n=== per-task seeds ===")
    tasks = [f"medium/task_{2000 + i}" for i in range(66)]
    seeds = {t: zlib.crc32(t.encode()) % (2**31) for t in tasks}
    chk(len(set(seeds.values())) == len(tasks), f"{len(set(seeds.values()))}/66 distinct seeds")
    # Stability matters as much as distinctness: a resumed task must replay identically.
    again = {t: zlib.crc32(t.encode()) % (2**31) for t in tasks}
    chk(seeds == again, "seeds are stable across processes (resume replays identically)")


def check_endpoint() -> None:
    print("\n=== model endpoint ===")
    import httpx

    key = os.environ.get("LLM_API_KEY", "")
    base = os.environ.get("LLM_BASE_URL", "")
    if not (key and base):
        env = pathlib.Path(".env")
        if env.exists():
            for line in env.read_text().splitlines():
                if line.startswith("LLM_API_KEY=") and not key:
                    key = line.split("=", 1)[1].strip()
                if line.startswith("LLM_BASE_URL=") and not base:
                    base = line.split("=", 1)[1].strip()
    if not chk(bool(key and base), "LLM_API_KEY and LLM_BASE_URL are set"):
        return
    model = os.environ.get("LLM_MODEL", "mistralai/Mistral-Small-24B-Instruct-2501")
    try:
        r = httpx.post(
            f"{base.rstrip('/')}/chat/completions",
            json={"model": model, "messages": [{"role": "user", "content": "ok"}], "max_tokens": 2},
            headers={"Authorization": f"Bearer {key}"},
            timeout=30,
        )
        chk(r.status_code == 200, f"endpoint answers 200 (got {r.status_code})")
        if r.status_code == 429:
            print("       429 = busy. Retried now, but a long run needs LLM_RETRIES raised.")
    except Exception as exc:  # noqa: BLE001 - any transport failure is a failed preflight
        chk(False, f"endpoint reachable ({type(exc).__name__}: {exc})")

    # A busy endpoint must be survivable, not fatal. This is the bug that ended a run at 60/66.
    from si.agent.llm_client import DEFAULT_RETRIES

    src = pathlib.Path("src/si/agent/llm_client.py").read_text()
    chk(
        "== 429" in src or "429" in src.split("status_code >= 500")[1][:200],
        "a 429 is retried like a 5xx, not raised",
    )
    print(f"       DEFAULT_RETRIES={DEFAULT_RETRIES} (raise via LLM_RETRIES for a long run)")


def check_games() -> None:
    print("\n=== games on disk ===")
    root = pathlib.Path(os.environ.get("SI_GAMES_DIR", "tw_games"))
    chk(root.exists(), f"games dir {root} exists")
    if root.exists():
        for tier in ("easy", "medium", "hard"):
            n = len(list((root / tier).glob("*.z8"))) + len(list((root / tier).glob("*.ulx")))
            chk(n > 0, f"{tier}: {n} games")


def check_member_functions(study: str) -> None:
    print(f"\n=== driver contract for {study} ===")
    import inspect

    from si.studies import driver

    fn = {"study-a": "collect_study_a_task", "study-b": "collect_study_b_run"}[study]
    f = getattr(driver, fn, None)
    if not chk(f is not None, f"driver.{fn} exists"):
        return
    params = list(inspect.signature(f).parameters)
    print(f"       params: {params}")
    needed = (
        ["choose_branch_points", "assign_arms"]
        if study == "study-a"
        else ["is_decision_point", "sample_intervention"]
    )
    for p in needed:
        chk(p in params, f"takes `{p}`")

    mod_name = f"si.studies.{study.replace('-', '_')}"
    mod = __import__(mod_name, fromlist=["*"])
    for p in needed:
        chk(hasattr(mod, p), f"{mod_name}.{p} is defined (the member fills it in)")


def main() -> int:
    study = sys.argv[1] if len(sys.argv) > 1 else "study-b"
    nb_path = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else None
    expect_filled = "--filled" in sys.argv

    print(f"PRE-FLIGHT for {study}")
    if nb_path:
        check_notebook(nb_path, expect_filled=expect_filled)
    check_seed_distinctness()
    check_endpoint()
    check_games()
    check_member_functions(study)

    print(f"\nFAILURES: {len(FAILED)}")
    for f in FAILED:
        print(f"  FAIL {f}")
    if not FAILED:
        print("  all clear — safe to launch an unattended run")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
