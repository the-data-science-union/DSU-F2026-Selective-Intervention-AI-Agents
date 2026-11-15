"""Generate the six per-member collection notebooks.

Why generate rather than hand-write six files: within a study every member does the identical
work on a different slice of tasks. Six hand-maintained copies drift -- someone fixes a cell in
set 1 and sets 2 and 3 keep the bug, and the three slices stop being comparable. Here the
teaching content lives once, and the only thing that varies per notebook is the study name and
the set number.

Run it whenever the content below changes:

    make notebooks

The generated files are committed, so a member only has to open one. Editing a generated
notebook directly is fine for exploring, but the edit is lost the next time this runs -- change
this script instead.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STUDIES = ("study-a", "study-b")
SETS = (1, 2, 3)

STUDY_TITLE = {"study-a": "Study A — branching", "study-b": "Study B — micro-randomized"}

STUDY_BLURB = {
    "study-a": (
        "**Study A is the branching design.** You play a task until a chosen moment, then fork "
        "the run into three copies: one continues untouched (T0), one gets a reflect prompt "
        "(T1), one is rolled back a few steps (T2). All three start from the identical state, "
        "so any difference in how they end is caused by the intervention and nothing else.\n\n"
        "That is what makes it causal: the comparison is between three futures of the *same* "
        "past, not between three different runs that happened to go differently."
    ),
    "study-b": (
        "**Study B is the micro-randomized design.** You play each task once, straight through. "
        "At every few steps you roll a die: with some probability the agent gets an "
        "intervention, otherwise it continues. One run yields many small comparisons instead of "
        "one big one.\n\n"
        "The thing that makes this causal is `rand_prob` — the probability the arm was drawn "
        "with, recorded on every row. Without it the analysis is just a correlation between "
        "'got an intervention' and 'did well', which is not the same question at all. A wrong "
        "`rand_prob` raises no error and quietly invalidates every estimate, so it is the one "
        "number to get right."
    ),
}

Q4 = {
    "study-a": """### Q4 — Did the interventions help?

You have three arms per branch point, all starting from the identical state. Compare the
success rate by `arm`. Remember 0=continue, 1=reflect, 2=rollback.

Careful: a difference you can see is not the same as a difference that means something. With
your number of branch points, how large would a gap have to be before you would believe it?""",
    "study-b": """### Q4 — Did the timing of an intervention matter?

Group by when the intervention happened — early in a run versus late — and compare outcomes.

Careful: runs that got an intervention late are, by definition, runs that survived long enough
to get one. That is a selection effect, not an effect of timing. `rand_prob` is what lets the
proper analysis correct for it.""",
}

NB_META = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.11"},
}


def _cell_id(kind: str, n: int) -> str:
    """A stable per-cell id.

    nbformat 4.5 requires one, and deriving it from the position keeps regenerated notebooks
    byte-identical when the content has not changed -- so `make notebooks` does not produce a
    diff just from being run.
    """
    return f"{kind}{n:03d}"


def md(text: str, n: int = 0) -> dict:
    return {
        "cell_type": "markdown",
        "id": _cell_id("m", n),
        "metadata": {},
        "source": text.splitlines(keepends=True),
    }


def code(text: str, n: int = 0) -> dict:
    return {
        "cell_type": "code",
        "id": _cell_id("c", n),
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }


def build(study: str, set_index: int) -> dict:
    label = f"{study}-set-{set_index}"
    other_sets = [i for i in SETS if i != set_index]
    cells: list[dict] = []

    # ---- header -------------------------------------------------------------------------
    cells.append(
        md(
            f"""# {STUDY_TITLE[study]} — set {set_index} of 3

This is your collection notebook. You and the other two people in your pod run the identical
code; the only difference is which tasks you were given. You have **set {set_index}**, they have
sets {other_sets[0]} and {other_sets[1]}.

{STUDY_BLURB[study]}

### What you will do here

1. Check your environment is wired up (model endpoint, W&B)
2. Work out which tasks are yours — and prove the three sets do not overlap
3. Run **one** task end to end and watch it happen
4. Build the rows the dataset is made of, and check them against the schema
5. Collect your whole set — **you can stop and resume at any point**
6. Load your own results back and answer some questions about them

Parts 1–4 take about twenty minutes. Part 5 is the long one and is designed to be done across
several sittings. Part 6 is the interesting part: it is your data and your analysis.

### Before you start

You need a working `.env` with `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` and `WANDB_API_KEY`.
The lead distributes these. If `make check-llm` passes in a terminal, you are ready."""
        )
    )

    # ---- setup --------------------------------------------------------------------------
    cells.append(
        md(
            """---

## Setup

Three cells, same as the intro notebooks. On your own machine they are quick; on Colab the
install takes a minute."""
        )
    )
    cells.append(
        code(
            """# Step 1 of 3: find the repo.
import os, subprocess, sys, pathlib

IN_COLAB = "google.colab" in sys.modules
REPO = "DSU-F2026-Selective-Intervention-AI-Agents"

if IN_COLAB:
    from google.colab import userdata
    token = userdata.get("GH_TOKEN")
    root = pathlib.Path("/content") / REPO
    if not root.exists():
        url = f"https://{token}@github.com/the-data-science-union/{REPO}.git"
        subprocess.run(["git", "clone", "--quiet", url, str(root)], check=True)
else:
    root = pathlib.Path.cwd()
    while not (root / "pyproject.toml").exists() and root != root.parent:
        root = root.parent

os.chdir(root)
print("working in:", root)"""
        )
    )
    cells.append(
        code(
            """# Step 2 of 3: make `import si` work.
if IN_COLAB:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", "."], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "textworld", "wandb", "python-dotenv", "pandas", "matplotlib"], check=True)

sys.path.insert(0, str(pathlib.Path.cwd() / "src"))

import si
print("si imported from:", pathlib.Path(si.__file__).parent)"""
        )
    )
    cells.append(
        code(
            """# Step 3 of 3: load your .env and confirm the model endpoint is reachable.
from dotenv import load_dotenv
load_dotenv()

from si.agent.llm_client import LLMClient

client = LLMClient.from_env()
print("mode :", os.environ.get("LLM_MODE", "(unset)"))
print("model:", os.environ.get("LLM_MODEL", "(unset)"))

reply = client.chat([
    {"role": "user", "content": "Reply with exactly: Thought: ready\\nAction: look"}
])
print("\\nthe model answered:")
print(reply)"""
        )
    )
    cells.append(
        md(
            """If that last cell printed a `Thought:` / `Action:` pair, your endpoint works.

If it raised instead, stop here and fix it before going on — everything below needs it. The
most common cause is `LLM_MODE` still set to `mock`, which means no real calls are made."""
        )
    )

    # ---- W&B ----------------------------------------------------------------------------
    cells.append(
        md(
            """---

## Your W&B run

W&B is where you watch your own collection: how many tasks are done, what the success rate looks
like, how much the run has cost. It is a window, not the dataset — the dataset is written to
disk by the code further down, and it does not care whether W&B is up.

Put your first name in the cell below."""
        )
    )
    cells.append(
        code(
            f'''from si.tracking import init_run

PERSON = "yourname"        # <-- your first name, lowercase
STUDY = "{study}"
SET_INDEX = {set_index}

run = init_run(
    person=PERSON,
    desc="collection-set-{set_index}",
    team=STUDY,
    project="si-sandbox",
    job_type="collect",
    group=f"{{STUDY}}-collection",      # all three sets land on one board
    tags=["collection", f"set-{set_index}"],
    config={{"study": STUDY, "set_index": SET_INDEX}},
)
print("watch it here:", run.url)'''
        )
    )

    # ---- Part 1: partition --------------------------------------------------------------
    cells.append(
        md(
            f"""---

## Part 1 — Which tasks are yours

Six people collect data that has to pool into one dataset. Two risks, both silent:

- if two of you run the **same** task, that task contributes twice and biases everything
- if a task is run by **nobody**, the dataset is quietly smaller than it should be

Neither raises an error. So the split is computed, never typed: you ask for set {set_index} and
the code hands you exactly the tasks that belong to set {set_index}, the same way on every
machine.

**Both studies draw the same task ids.** Study A set {set_index} and Study B set {set_index} are
the identical list. That is deliberate: the two studies then differ only in *design*, so they can
be compared at the end."""
        )
    )
    cells.append(
        code(
            """from si.env import list_tasks
from si.data.partition import tasks_for_member, describe_partition

LEVEL = "medium"      # the tier the pilot settled on

all_tasks = list_tasks("textworld", LEVEL)
print(f"{len(all_tasks)} tasks exist at level {LEVEL!r}")

partition = tasks_for_member(all_tasks, STUDY, SET_INDEX)
print()
print(describe_partition(partition))"""
        )
    )
    cells.append(
        md(
            """### Your turn

Do not take the split on faith — check it. Fill in the cell below so that it proves two things:

1. your set does not overlap either of the other two
2. the three sets together account for every task, with none left over

`tasks_for_member(all_tasks, STUDY, i)` gives you set `i`. Python's set operations (`&` for
overlap, `|` for union) are the quick way to do this."""
        )
    )
    cells.append(
        code(
            """# TODO: build the other two sets and check them against yours.
#
# mine   = set(partition.tasks)
# others = ...        # the task ids in the other two sets
#
# overlap  = ...      # should be empty
# everyone = ...      # all three sets together; should equal set(all_tasks)

mine = set(partition.tasks)
others = ...
overlap = ...
everyone = ...

print("overlap with other sets:", overlap)
print("all tasks covered:", everyone == set(all_tasks))"""
        )
    )
    cells.append(
        code(
            """# Check — run this after the cell above.
assert isinstance(mine, set) and mine, "mine should be a non-empty set of task ids"
assert overlap is not Ellipsis, "fill in `overlap` above"
assert everyone is not Ellipsis, "fill in `everyone` above"
assert not overlap, (
    f"your set shares {len(overlap)} task(s) with another set: {sorted(overlap)[:3]}. "
    "If this ever fires, stop and tell the lead -- the pooled dataset would double-count."
)
assert everyone == set(all_tasks), (
    f"the three sets cover {len(everyone)} tasks but {len(all_tasks)} exist. "
    "Some task belongs to nobody."
)
print(f"OK — {len(mine)} tasks are yours, no overlap, nothing missed.")"""
        )
    )

    # ---- Part 2: one task live ----------------------------------------------------------
    cells.append(
        md(
            """---

## Part 2 — Run one task and watch it

Before collecting tens of tasks, run one and look at it. You are checking that the agent
behaves sensibly, and building intuition for what a trajectory looks like — which you need in
Part 6 when you interpret your own numbers.

This costs a fraction of a cent."""
        )
    )
    cells.append(
        code(
            """from si.env import make_env
from si.agent.react import ReactAgent

task_id = partition.tasks[0]
print("running:", task_id)

env = make_env("textworld", task_id)
agent = ReactAgent(client=client)

obs = env.reset()
print("\\nobjective:", obs.objective[:300])
print()

MAX_STEPS = 20          # just a look; the real budget is 300
for step in range(MAX_STEPS):
    action = agent.act(obs, obs.admissible_commands)
    obs = env.step(action)
    print(f"  {step + 1:>2}. {action}")
    if obs.done:
        break

print()
print("finished:", obs.done, "| won:", getattr(obs, "won", None))"""
        )
    )
    cells.append(
        md(
            """### What to look at

- Do the actions make sense, or is it wandering?
- Does it repeat itself? Repeated identical actions are the **stall** signal the whole project
  is about.
- Twenty steps is short. Most tasks need many more."""
        )
    )

    # ---- Part 3: schema rows ------------------------------------------------------------
    cells.append(
        md(
            """---

## Part 3 — The rows you are producing

The dataset is the point of all this. Every member writes rows in one fixed format
(`src/si/data/schema.py`), which is what lets six people's work concatenate into one benchmark.

Two kinds of row:

- **`TraceEvent`** — one per agent step. What it saw, what it did, which arm was in effect.
- **`Outcome`** — one per finished run. Did it succeed, how many steps, how many tokens.

You met both in intro notebook 04. Here you build them from a real run."""
        )
    )
    cells.append(
        code(
            """from si.data.schema import TRACE_COLUMNS, OUTCOME_COLUMNS

print("TraceEvent:", len(TRACE_COLUMNS), "columns")
print("   ", ", ".join(TRACE_COLUMNS))
print()
print("Outcome:", len(OUTCOME_COLUMNS), "columns")
print("   ", ", ".join(OUTCOME_COLUMNS))"""
        )
    )
    cells.append(
        md(
            """### Your turn

Write `build_trace_row(...)` so it returns a `TraceEvent` for one step.

Two fields deserve thought rather than a default:

- **`decision_point`** — was the supervisor *allowed* to act at this step? Filling this in
  honestly is what intro notebook 03 was about.
- **`rand_prob`** — the probability the arm was drawn with. `None` when the arm was not
  randomized. For Study B this is the field that makes the analysis causal; getting it wrong
  invalidates the result without raising anything."""
        )
    )
    cells.append(
        code(
            '''from si.data.schema import TraceEvent, Outcome

def build_trace_row(task_id, run_id, step, action, observation, arm, seed,
                    decision_point=False, rand_prob=None, branch_id=None):
    """One TraceEvent for one agent step."""
    # TODO: return a TraceEvent with every column filled in.
    # `observation` is the Observation object the env returned -- it carries .text and
    # .admissible_commands, and `action in observation.admissible_commands` tells you
    # whether the action was valid.
    ...


row = build_trace_row(
    task_id=task_id,
    run_id="demo-run",
    step=1,
    action="look",
    observation=obs,
    arm=0,
    seed=0,
)
print(row)'''
        )
    )
    cells.append(
        code(
            """# Check — your row must match the schema exactly.
from dataclasses import asdict

assert row is not None, "build_trace_row returned None -- fill in the TODO above"
assert isinstance(row, TraceEvent), f"expected a TraceEvent, got {type(row).__name__}"

got = tuple(asdict(row))
assert got == TRACE_COLUMNS, (
    f"column mismatch.\\n  expected: {TRACE_COLUMNS}\\n  got     : {got}"
)
assert row.study, "`study` should say which study produced the row"
print("OK — the row matches the schema.")"""
        )
    )

    # ---- Part 4: the store --------------------------------------------------------------
    cells.append(
        md(
            f"""---

## Part 4 — Where your results go, and how to stop halfway

Your set is tens of tasks and a few hours. Laptops sleep, kernels restart, people have class.
So collection is **resumable**: rows are appended to disk one task at a time, and when you come
back it picks up where it stopped.

Two files under `outputs/collections/{label}/`:

| File | What |
|---|---|
| `trace.jsonl` | one line per agent step |
| `outcomes.jsonl` | one line per finished run |

A task counts as done only once its **outcome** row is written. So a task interrupted halfway
gets re-run from the start rather than left in the dataset as half a trajectory."""
        )
    )
    cells.append(
        code(
            """from si.data.collect import CollectionStore

store = CollectionStore.open(partition.label)

print("writing to:", store.dir)
print(store.progress(partition.tasks))"""
        )
    )
    cells.append(
        md(
            """### Your turn

Write the loop body: run one task, build its rows, write them.

The order matters. Trace rows first, **outcome last** — the outcome row is what marks the task
finished, so writing it first would mark a task done whose trace never landed."""
        )
    )
    cells.append(
        code(
            '''def run_one_task(task_id, seed=0, max_steps=300):
    """Play one task to the end. Return (trace_rows, outcome)."""
    # TODO:
    #   1. open the env, reset the agent
    #   2. step until done or max_steps, building a TraceEvent per step
    #   3. build the Outcome row -- success comes from the ENVIRONMENT, never from the model
    #      and never from your own judgement
    ...


rows, outcome = run_one_task(partition.tasks[0], max_steps=30)
print(f"{len(rows)} trace rows, success={outcome.success}")'''
        )
    )
    cells.append(
        code(
            """# Check — rows are well formed, and writing them is resumable.
assert rows, "run_one_task returned no trace rows"
assert isinstance(outcome, Outcome), f"expected an Outcome, got {type(outcome).__name__}"
assert all(r.task_id == partition.tasks[0] for r in rows), "task_id should be the same on every row"
assert [r.step for r in rows] == sorted(r.step for r in rows), "steps should be in order"

n = store.append_trace(rows)
store.finish_task(outcome)
print(f"wrote {n} trace rows + 1 outcome")

left = store.remaining(partition.tasks)
assert partition.tasks[0] not in left, "the finished task should not come back as remaining"
print(store.progress(partition.tasks))
print("OK — resume works: that task will be skipped next time.")"""
        )
    )

    # ---- Part 5: collection -------------------------------------------------------------
    cells.append(
        md(
            """---

## Part 5 — Collect your set

This is the long part. **You do not have to finish it in one sitting.**

Run the cell below. Stop it whenever you like — close the laptop, interrupt the kernel, go to
class. When you come back, run the same cell again and it continues from where it stopped.

Expect roughly a few minutes per task. Watch the W&B page while it runs.

If something looks wrong — every task failing, the same action repeating forever — stop and ask
in the pod channel before burning through the whole set."""
        )
    )
    cells.append(
        code(
            """import time

remaining = store.remaining(partition.tasks)
print(f"{len(remaining)} tasks to go\\n")

for i, task_id in enumerate(remaining, start=1):
    started = time.time()
    rows, outcome = run_one_task(task_id)

    store.append_trace(rows)
    store.finish_task(outcome)           # last: this is what marks the task done

    run.log({
        "tasks_done": len(store.completed_tasks()),
        "success": int(outcome.success),
        "steps_used": outcome.steps_used,
        "tokens_used": outcome.tokens_used,
    })

    print(f"  [{i}/{len(remaining)}] {task_id}  "
          f"success={outcome.success}  steps={outcome.steps_used}  "
          f"({time.time() - started:.0f}s)")

print()
print(store.progress(partition.tasks))"""
        )
    )
    cells.append(
        md(
            """Run this any time to see where you are — it reads the files, so it is
accurate even in a fresh kernel."""
        )
    )
    cells.append(
        code(
            """print(store.progress(partition.tasks))
print(store.counts())"""
        )
    )

    # ---- Part 6: analysis ---------------------------------------------------------------
    cells.append(
        md(
            """---

## Part 6 — Your results

Your set is collected. Now look at what you produced. This part is yours: the numbers below are
from your tasks, nobody else's, and you are the first person to see them.

Load the two files back as dataframes."""
        )
    )
    cells.append(
        code(
            """import pandas as pd

trace = pd.read_json(store.trace_path, lines=True)
outcomes = pd.read_json(store.outcome_path, lines=True)

print(f"trace    : {len(trace):>6,} rows")
print(f"outcomes : {len(outcomes):>6,} rows")
outcomes.head()"""
        )
    )
    cells.append(
        md(
            """### Q1 — How often did the agent succeed?

The pilot aimed for a success rate between **40% and 70%**. Below 40% there is nothing for an
intervention to rescue; above 70% there is nothing to fix. Where did yours land?"""
        )
    )
    cells.append(
        code(
            """# TODO: the success rate across your tasks, and how it compares to the 40-70% window.
..."""
        )
    )
    cells.append(
        md(
            """### Q2 — How long do runs take, and does length relate to success?

Plot the distribution of `steps_used`, split by success. A run that hit the step cap did not
fail the same way as one that ended early."""
        )
    )
    cells.append(
        code(
            """# TODO: a plot of steps_used, successes vs failures.
..."""
        )
    )
    cells.append(
        md(
            """### Q3 — How often did the agent act invalidly?

`valid_action` is False when the action was not in the admissible list. A high rate means the
model is not copying commands exactly, which is a different problem from the agent being stuck.

Does the invalid rate change over the course of a run? A rate that climbs near the end would
suggest the agent is flailing rather than reasoning."""
        )
    )
    cells.append(
        code(
            """# TODO: the invalid-action rate, overall and as a function of step number.
..."""
        )
    )
    cells.append(md(Q4[study]))
    cells.append(
        code(
            """# TODO.
..."""
        )
    )
    cells.append(
        md(
            """### Q5 — What did this cost?

`tokens_in` and `tokens_out` are on every trace row. At DeepInfra's rate for our model
($0.05 per million in, $0.08 per million out), what did your set cost?

Does that match what the lead estimated?"""
        )
    )
    cells.append(
        code(
            """# TODO: total tokens and dollars for your set.
..."""
        )
    )

    # ---- wrap up ------------------------------------------------------------------------
    cells.append(
        md(
            f"""---

## Write up what you found

Put a short note in `pods/{study}/notes/<yourname>-set-{set_index}.md`. Three or four
paragraphs, not a report:

- your success rate, and whether it sits in the 40–70% window
- anything surprising in the trajectories
- one thing you would check if you had more budget
- anything you think is wrong with the data you produced

That last one matters most. You are the only person who watched these runs happen; if something
looked off, you are the only one who can say so.

When the pod meets, the three of you compare notes and put the sets together. That combined
dataset is what the intervention model trains on."""
        )
    )
    cells.append(
        code(
            """run.finish()
print("run closed. Your data is in:", store.dir)"""
        )
    )

    # Stable ids by position, so re-running this script produces no spurious diff.
    for i, cell in enumerate(cells):
        cell["id"] = _cell_id("c" if cell["cell_type"] == "code" else "m", i)

    return {"cells": cells, "metadata": NB_META, "nbformat": 4, "nbformat_minor": 5}


GUIDE_DESIGN = {
    "study-a": (
        "You play a task until a chosen moment, then fork the run into three copies: one "
        "continues untouched (T0), one gets a reflect prompt (T1), one is rolled back a few "
        "steps (T2). All three start from the identical state.\n\n"
        "That identical starting state is the whole design. Any difference in how the three "
        "end is caused by the intervention, because nothing else differs."
    ),
    "study-b": (
        "You play each task once, straight through. Every few steps you roll a die: with "
        "probability `intervene_prob` the agent gets an intervention, otherwise it carries on. "
        "One run yields many small comparisons instead of one big one.\n\n"
        "`rand_prob` -- the probability the arm was drawn with, recorded on every row -- is "
        "what makes this causal. Get it wrong and every estimate is invalid, with no error "
        "raised anywhere."
    ),
}

GUIDE_WATCH = {
    "study-a": (
        "- **Every arm succeeding, or every arm failing.** Then the task is too easy or too "
        "hard and the comparison carries no information. Say so before finishing the set.\n"
        "- **The three arms behaving identically.** They start from the same state, so the "
        "first few steps often match -- but if whole runs are identical, the intervention is "
        "not being applied."
    ),
    "study-b": (
        "- **No interventions firing at all.** Check `intervene_prob` and the decision-point "
        "spacing. A run with zero interventions contributes nothing.\n"
        "- **`rand_prob` coming out as None or 0.** That column is the analysis. If it is "
        "missing, the data cannot be used, and nothing will tell you except this check."
    ),
}


def guide(study: str, set_index: int) -> str:
    label = f"{study}-set-{set_index}"
    pod = "A" if study == "study-a" else "B"
    nb_dir = "pod-a" if study == "study-a" else "pod-b"
    others = [i for i in SETS if i != set_index]

    return f"""# {STUDY_TITLE[study]} — set {set_index}: your guide

You are one of three people collecting data for {STUDY_TITLE[study].split(" — ")[0]}. The three
of you run the **identical code**; the only difference is which tasks you were handed. You have
set {set_index}, the others have sets {others[0]} and {others[1]}.

Everything you need is in one notebook:

```
notebooks/{nb_dir}/collect_set_{set_index}.ipynb
```

## Before you start

You need a `.env` with the model endpoint and your W&B key. The lead gives you these. Check it
works:

```bash
make check-llm
```

Five checks should pass, ending with `All checks passed`. If any fail, stop and ask — nothing
below works without it.

## What you are collecting, and why

{GUIDE_DESIGN[study]}

Your rows join the other five sets to form the benchmark dataset. A lightweight model is then
trained on it to predict *when* intervening is worth it. That is the project's actual output,
and your set is a sixth of it.

## Your tasks

The split is computed, not assigned. The notebook works it out and checks it:

- your set does not overlap the other two
- the three sets together cover every task

Both checks run in Part 1. If either fails, stop and tell the lead — a duplicated task
double-counts in the pooled dataset, and a missed one shrinks it, and neither raises an error
on its own.

Study A set {set_index} and Study B set {set_index} are the **same task ids**. That is
deliberate: the two studies then differ only in design, so they can be compared at the end.

## You can stop whenever you like

Part 5 is the long one — expect a few hours across the whole set. It is built to be
interrupted.

Rows are written to disk one task at a time. A task counts as done only when its outcome row
lands, so a task interrupted halfway is re-run from the start rather than left as half a
trajectory in the dataset.

To resume: open the notebook, run the setup cells, run the collection cell again. It skips what
you already did.

```
outputs/collections/{label}/
  trace.jsonl      one line per agent step
  outcomes.jsonl   one line per finished run
```

Those two files are your deliverable. Do not delete them, and do not edit them by hand.

## Watch for

{GUIDE_WATCH[study]}
- **Every task failing.** Stop after three or four and ask. Something is wrong with the setup,
  and running the full set would waste hours and money.
- **The same action repeating forever.** That is a stall, which is the thing the project
  studies — but if it happens on every task from step one, it is a bug, not a finding.

When something looks wrong, stop and ask in the pod channel. A half-collected set is easy to
resume; a fully-collected broken set has to be thrown away.

## When you finish

Part 6 of the notebook is your own analysis — success rate, run lengths, invalid actions, what
it cost. Work through it; the questions are real ones, not busywork.

Then write up what you found:

```
pods/{study}/notes/<yourname>-set-{set_index}.md
```

Three or four paragraphs. The most valuable thing you can write is anything that looked wrong,
because you are the only person who watched these runs happen.

## Reference

| What | Where |
|---|---|
| Your notebook | `notebooks/{nb_dir}/collect_set_{set_index}.ipynb` |
| The study design | `guide/studies/{study}.md` |
| Row format | `src/si/data/schema.py` |
| Your pod's workspace | `pods/{study}/` |
| Setup help | `guide/member-setup-guide.md` |

Pod {pod} channel for anything else.
"""


def main() -> None:
    written = []
    for study in STUDIES:
        folder = REPO / "notebooks" / ("pod-a" if study == "study-a" else "pod-b")
        folder.mkdir(parents=True, exist_ok=True)
        guide_dir = REPO / "guide" / "collection"
        guide_dir.mkdir(parents=True, exist_ok=True)

        for set_index in SETS:
            nb = build(study, set_index)
            path = folder / f"collect_set_{set_index}.ipynb"
            path.write_text(json.dumps(nb, indent=1) + "\n")
            written.append(path.relative_to(REPO))

            gpath = guide_dir / f"{study}-set-{set_index}.md"
            gpath.write_text(guide(study, set_index))
            written.append(gpath.relative_to(REPO))

    print(f"wrote {len(written)} files:")
    for p in written:
        print("   ", p)


if __name__ == "__main__":
    main()
