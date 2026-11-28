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

DESIGN_INTRO = {
    "study-a": (
        "Study A rewinds a run to an earlier step and tries each arm from there. **Which** steps "
        "you rewind to decides what the dataset can measure: if the rule never picks late steps, "
        '"intervening late" is unmeasurable, and no amount of collection fixes it afterwards.\n\n'
        "`choose_branch_points` is that rule, and **you are writing it**. It is task A7. The "
        "second function in this part, `assign_arms`, is task A8.\n\n"
        "> **Do this part before Part 5.** The collection loop calls both of these functions, "
        "so collection cannot run until they are written. It stops immediately and tells you "
        "so, rather than wasting a task's worth of model calls first."
    ),
    "study-b": (
        "Study B rolls a die every few steps to decide whether to intervene. Two numbers set "
        "everything: how often a decision point occurs, and the probability `p` of intervening "
        "at one. Together they decide how many intervened decision points the whole study ends "
        "up with -- and if that number is too small, the estimator has nothing to work with.\n\n"
        "`is_decision_point` and `sample_intervention` decide both, and **you are writing "
        "them**. They are tasks B7 and B8.\n\n"
        "> **Do this part before Part 5.** The collection loop calls both of these "
        "functions, so collection cannot run until they are written. It stops "
        "immediately and tells you so, rather than wasting a task's worth of model "
        "calls first."
    ),
}

DESIGN_PROMISES = {
    "study-a": (
        "Three promises your implementation has to keep. The checker tests each one:\n\n"
        "- **Distinct** steps, sorted ascending.\n"
        "- **One early, one late** -- one from the first half of the run, one from the second. "
        "The midpoint is `run_length // 2`.\n"
        "- **Never step 0 and never the final step.** Nothing has happened at step 0, and there "
        "is no future left to change at the end.\n\n"
        "Use the `rng` that is passed in -- not `random.choice`, not a fresh `Random()`. A "
        "given seed has to give the same answer on every machine, or your podmates cannot "
        "reproduce your runs."
    ),
    "study-b": (
        "The detail that matters most: `sample_intervention` returns **(arm, probability)**, "
        "and that probability is the **marginal** probability of the arm it returned -- not "
        "the probability given that an intervention happened.\n\n"
        "With `p = 0.15` over two arms:\n\n"
        "| returned | probability |\n|---|---|\n"
        "| `T0_CONTINUE` | 0.85 |\n| `T1_REFLECT` | 0.075 |\n| `T2_ROLLBACK` | 0.075 |\n\n"
        "Returning 0.5 for T1 is the natural mistake and it is wrong: 0.5 is its share *of the "
        "interventions*, not its probability at a decision point. Every treated row would be "
        "reweighted by the wrong factor, every estimate biased, and nothing would error."
    ),
}

DESIGN_DOC_CELL = {
    "study-a": (
        "from si.studies.study_a import DEFAULT_ARMS, choose_branch_points\n\n"
        "# The contract you are implementing against.\n"
        "print(choose_branch_points.__doc__)"
    ),
    "study-b": (
        "from si.studies.study_b import DEFAULT_CAP, DEFAULT_P, is_decision_point\n\n"
        'print("decision point every N steps; p =", DEFAULT_P, "| cap =", DEFAULT_CAP)\n'
        "print(is_decision_point.__doc__)"
    ),
}

DESIGN_PREDICT = {
    "study-a": (
        "### Write it\n\n"
        "Fill in the function below. The full specification is `tests/test_study_a.py` -- "
        "those tests are the acceptance criteria. Work in this cell first; the checker "
        "underneath gives faster feedback than pytest does."
    ),
    "study-b": (
        "### Write them\n\n"
        "Fill in both functions below. The full specification is `tests/test_study_b.py` -- "
        "those tests are the acceptance criteria. Work in this cell first; the checkers "
        "underneath give faster feedback than pytest does."
    ),
}

DESIGN_TODO = {
    "study-a": """import random

from si.studies.study_a import DEFAULT_ARMS


def my_choose_branch_points(run_length, n_points, rng):
    \"\"\"Pick the steps to branch from: one early, one late.\"\"\"
    # TODO: implement this. A sketch, if you want one:
    #
    #   1. refuse a negative n_points (raise ValueError)
    #   2. eligible steps are 1 .. run_length - 2   (never 0, never the last)
    #   3. midpoint = run_length // 2
    #   4. split eligible into steps below the midpoint and steps at or above it
    #   5. take one from each half with rng.choice, return them sorted
    #   6. if a half is empty (very short run), return fewer rather than raising
    ...


def my_assign_arms(arms=None, n_seeds=1):
    \"\"\"One (arm, seed) pair per continuation to run from a branch point.\"\"\"
    arms = DEFAULT_ARMS if arms is None else arms
    # TODO: implement this. A sketch:
    #
    #   1. refuse an empty arms, and n_seeds < 1 (raise ValueError)
    #   2. return one (arm, seed) pair per continuation: every arm, with seeds 0..n_seeds-1
    #
    # Seeds are deliberately THE SAME across arms. Seed k of T0 and seed k of T1 then share the
    # model's sampling randomness, so a difference between them is the intervention rather than
    # a different dice roll. Independent seeds per arm would throw that away for nothing.
    ...


for seed in range(3):
    print(seed, my_choose_branch_points(40, 2, random.Random(seed)))
print("continuations per branch point:", my_assign_arms())""",
    "study-b": """import random

from si.agent.interventions import Intervention
from si.studies.study_b import DEFAULT_ARMS


def my_is_decision_point(step, every=3, start=3):
    \"\"\"Whether the supervisor may act at this step.\"\"\"
    # TODO: True at start, start+every, start+2*every, ...  Never before start.
    ...


def my_sample_intervention(rng, p=0.15, arms=None, n_so_far=0, cap=2):
    \"\"\"Draw an arm, and return it with the probability it was drawn with.\"\"\"
    arms = DEFAULT_ARMS if arms is None else arms
    # TODO: implement this. A sketch:
    #
    #   1. refuse p outside [0, 1] and an empty arms (raise ValueError)
    #   2. at or past the cap -> (Intervention.T0_CONTINUE, 1.0)
    #      continuing is then certain, not a coin toss, and the probability must say so
    #   3. draw rng.random(); if it is >= p -> (Intervention.T0_CONTINUE, 1.0 - p)
    #   4. otherwise rng.choice an arm and return it with p / len(arms)
    #
    # Step 4 is the one to get right: that probability is MARGINAL, not conditional.
    ...


print("decision points in 0..20:", [s for s in range(21) if my_is_decision_point(s)])
print("a few draws:", [my_sample_intervention(random.Random(s))[0].name for s in range(6)])""",
}

# The checker runs the member's function against a known-correct one over many seeds. Property
# assertions alone ("returns a list of length 2") pass plenty of wrong answers; the failures
# that matter here are statistical and silent.
DESIGN_CHECK = {
    "study-a": """from si.studies.validate import check_assign_arms, check_choose_branch_points

print(check_choose_branch_points(my_choose_branch_points))
print()
print(check_assign_arms(my_assign_arms))""",
    "study-b": """from si.studies.validate import check_is_decision_point, check_sample_intervention

print(check_is_decision_point(my_is_decision_point))
print()
print(check_sample_intervention(my_sample_intervention))""",
}

DESIGN_WRAP = {
    "study-a": (
        "When the checker passes, paste your function body into "
        "`src/si/studies/study_a.py`, replacing the `raise NotImplementedError` line, then "
        "run:\n\n"
        "```bash\npytest tests/test_study_a.py -q\n```\n\n"
        "Those tests are task A7's acceptance criteria. Delete the `xfail` marker at the top "
        "of that file once they pass.\n\n"
        "**Then write down**, a sentence each:\n\n"
        "1. Are the early and late halves cleanly separated? Quote the checker's numbers.\n"
        "2. What is the shortest run that still gives two branch points, and what happens "
        "below it?\n"
        "3. Calibration settled on `medium` @ 300 steps. Given your answer to 2, is any real "
        "task at risk of being too short to branch?\n\n"
        "Bring these to the pod meeting. If the three of you disagree, resolve it before 200 "
        "tasks get collected on a rule nobody checked.\n\n"
        "*Stuck after a real attempt? Ask in the pod channel -- there is a reference "
        "implementation and the lead will point you to it. The hour spent getting there "
        "yourself is the most useful hour in this notebook, so try first.*"
    ),
    "study-b": (
        "When both checkers pass, paste your function bodies into "
        "`src/si/studies/study_b.py`, replacing the `raise NotImplementedError` lines, then "
        "run:\n\n"
        "```bash\npytest tests/test_study_b.py -q\n```\n\n"
        "Those are tasks B7 and B8's acceptance criteria. Delete the `xfail` marker once they "
        "pass.\n\n"
        "**Then write down**, a sentence each:\n\n"
        "1. How many decision points does a 300-step run have, and how many interventions "
        "actually fire at p = 0.15 with a cap of 2?\n"
        "2. At 250 runs, roughly how many intervened decision points does the whole study "
        "get? Is that enough to estimate anything?\n"
        "3. In your own words: why must the probability be marginal rather than conditional? "
        "If you can explain this one clearly, you understand the study.\n\n"
        "Write down the answer to 2 even if it is uncomfortable. A study that cannot answer "
        "its own question is better found out now than after collection.\n\n"
        "*Stuck after a real attempt? Ask in the pod channel -- there is a reference "
        "implementation and the lead will point you to it. The hour spent getting there "
        "yourself is the most useful hour in this notebook, so try first.*"
    ),
}


CHECK_Q1 = """# Check Q1 --------------------------------------------------------------------
assert success_rate is not Ellipsis, "fill in success_rate above"
assert n_runs is not Ellipsis, "fill in n_runs above"
assert margin is not Ellipsis, "fill in margin above"
assert 0.0 <= success_rate <= 1.0, (
    f"success_rate should be a share between 0 and 1, got {success_rate}. "
    "If you wrote a percentage like 58, divide by 100."
)
assert n_runs == len(outcomes), (
    f"n_runs is {n_runs} but your outcomes table has {len(outcomes)} rows. "
    "Count the runs you actually collected."
)
if success_rate in (0.0, 1.0):
    # The formula gives exactly 0 here, which is arithmetic rather than a mistake: the normal
    # approximation has no width when every run went the same way. Saying "check the formula"
    # would send you after a bug that is not there.
    print(f"   note: every run {'succeeded' if success_rate else 'failed'}, so the usual")
    print("   +/- formula collapses to zero. That is a finding about the operating point,")
    print("   not an error -- raise it with your pod before anyone pools data.")
else:
    assert margin > 0, (
        "margin should be greater than zero -- with a finite number of runs there is always "
        "uncertainty. Check the formula: 1.96 * sqrt(p * (1 - p) / n)."
    )
assert verdict != "inside 40-70% / a little outside / far outside", (
    "replace the placeholder in verdict with your actual answer"
)
print("OK -- Q1 answered.")
if not 0.40 <= success_rate <= 0.70:
    print("   note: your rate is outside the 40-70% window. That is worth raising with")
    print("   your pod before anyone pools data -- it may be normal variation on 67 tasks,")
    print("   or it may mean something differs from the calibration run.")"""

CHECK_Q2 = """# Check Q2 --------------------------------------------------------------------
assert capped is not Ellipsis, "fill in capped above"
assert ended_early is not Ellipsis, "fill in ended_early above"
assert give_up_step is not Ellipsis, "fill in give_up_step above"

n_fail = int((~outcomes["success"]).sum())
assert capped + ended_early == n_fail, (
    f"capped ({capped}) + ended_early ({ended_early}) should equal your number of "
    f"failures ({n_fail}). Every failed run is one or the other."
)
assert isinstance(give_up_step, (int, float)) and give_up_step > 0, (
    "give_up_step should be a step number -- past which a run is unlikely to still win"
)
print(f"OK -- Q2 answered. {capped} runs hit the cap, {ended_early} ended early.")
print(f"   you would write off a run after step {give_up_step}.")"""

CHECK_Q3 = """# Check Q3 --------------------------------------------------------------------
assert invalid_rate is not Ellipsis, "fill in invalid_rate above"
assert by_step is not Ellipsis, "fill in by_step above"
assert by_task is not Ellipsis, "fill in by_task above"
assert 0.0 <= invalid_rate <= 1.0, (
    f"invalid_rate should be a share between 0 and 1, got {invalid_rate}"
)
assert len(by_step) > 1, "by_step should have one value per step bucket, not a single number"
assert len(by_task) == outcomes["task_id"].nunique(), (
    f"by_task has {len(by_task)} entries but you collected "
    f"{outcomes['task_id'].nunique()} tasks -- group by task_id"
)
print(f"OK -- Q3 answered. Overall invalid-action rate: {invalid_rate:.1%}")
if invalid_rate > 0.40:
    print("   note: above 40% is higher than the 9-27% measured at calibration. Worth a look")
    print("   at a few trajectories before trusting the rest of your numbers.")
elif invalid_rate == 0.0:
    # Distinguish the two reasons a 0% can appear, instead of guessing. If the data really
    # does contain rejected proposals, the member computed this from the wrong column; if it
    # does not, 0% is the honest answer and saying otherwise sends them after nothing.
    _really_zero = bool(trace["proposed_valid"].all())
    if _really_zero:
        print("   note: no proposal was ever rejected on your set. Unusual but possible --")
        print("   report it as a finding, and mention it to your pod so they can compare.")
    else:
        print("   WARNING: your data DOES contain rejected proposals, so a 0% rate means this")
        print("   was computed from `valid_action`. That column describes the command that")
        print("   RAN, and the harness substitutes an admissible one whenever the model's")
        print("   proposal is rejected -- so it is True on every row by construction.")
        print("   Use `proposed_valid` instead.")
elif invalid_rate < 0.02:
    print("   note: near zero is unusual -- the agent almost never got stuck on your tasks.")
    print("   Report that, it is a finding rather than a problem.")"""

CHECK_Q4 = """# Check Q4 --------------------------------------------------------------------
assert stall_run_id is not Ellipsis, "fill in stall_run_id above"
assert repeated_action is not Ellipsis, "fill in repeated_action above"
assert intervene_at is not Ellipsis, "fill in intervene_at above"

rows = trace[trace["run_id"] == stall_run_id]
assert len(rows) > 0, (
    f"no rows for run_id {stall_run_id!r}. Copy one from trace['run_id'].unique()."
)
repeats = (rows["action"] == repeated_action).sum()
assert repeats >= 2, (
    f"{repeated_action!r} appears {repeats} time(s) in that run. A stall means the same "
    "action proposed repeatedly -- find one that occurs at least twice."
)
assert int(intervene_at) in set(rows["step"]), (
    f"step {intervene_at} is not in that run (it has steps "
    f"{rows['step'].min()}-{rows['step'].max()})"
)
print(f"OK -- Q4 answered. You found {repeats} repeats of {repeated_action!r}")
print(f"   in run {stall_run_id}, and would step in at step {intervene_at}.")"""

CHECK_Q6 = """# Check Q6 --------------------------------------------------------------------
assert total_cost is not Ellipsis, "fill in total_cost above"
assert output_share is not Ellipsis, "fill in output_share above"

expected = (trace["tokens_in"].sum() * 0.05 + trace["tokens_out"].sum() * 0.08) / 1e6
assert abs(total_cost - expected) < 0.01, (
    f"total_cost is {total_cost:.4f} but the rows give {expected:.4f}. "
    "Input is $0.05 per million, output $0.08 per million."
)
assert 0.0 <= output_share <= 1.0, "output_share should be a share between 0 and 1"
print(f"OK -- Q6 answered. Your set cost ${total_cost:.3f}, "
      f"${total_cost / len(outcomes):.4f} per run.")
print(f"   output is {output_share:.1%} of your tokens -- the agent reads far more than")
print("   it writes, which is why the cheap input price is what matters.")"""


Q5_SCAFFOLD = {
    "study-a": """# TODO 1: success rate by arm. 0 = continue, 1 = reflect, 2 = rollback.
#
# FIRST drop the baselines. Each task writes one baseline row AND up to six continuations, and
# the baseline is stored with arm 0 -- the same code as T0 continue. Grouping by `arm` alone
# therefore averages baselines together with real T0 continuations, which are different
# things: a baseline is a whole run from step 0, a T0 continuation resumes from a branch point.
# The discriminator is `branch_id`, which is null on a baseline and set on a continuation.
#
#   conts = outcomes[outcomes["branch_id"].notna()]     # continuations only
#   by_arm = conts.groupby("arm")["success"].agg(["mean", "count"])
#
# A member reported this one after his first set: the counts gave it away -- arm 0 had more
# rows than arms 1 and 2.
#
# You should see all three arms, because the collection loop runs your A7/A8 functions. If
# only arm 0 appears, your set was collected before those were written -- say so rather than
# reading a one-line table as a result.

by_arm = ...

# TODO 2: how big would a gap have to be before you believed it?
# With n runs per arm, the rough +/- on each rate is 1.96 * sqrt(p*(1-p)/n). Two arms whose
# intervals overlap are not distinguishable with this much data.

smallest_believable_gap = ...

print(by_arm)
print(f"you would need a gap of about {smallest_believable_gap:.1%} to believe it")""",
    "study-b": """# TODO 1: split interventions into early and late, and compare outcomes.
#
#   treated = trace[trace["arm"] != 0]
#   early   = treated[treated["step"] <= 40]
#   late    = treated[treated["step"] >  40]
#
# The collection loop runs your B7/B8 functions, so you should see treated rows. If both
# counts are zero, your set was collected before those were written -- say so rather
# than reporting an empty comparison as a result.

n_early = ...
n_late = ...

# TODO 2: name the selection effect in one sentence, as a comment.
# Runs that got a late intervention are, by definition, runs that survived long enough to
# get one. Why does that make a naive early-vs-late comparison misleading, and which column
# is what lets the proper analysis correct for it?

selection_effect_column = ...

print(f"early interventions: {n_early}   late: {n_late}")
print(f"the column that makes this correctable: {selection_effect_column}")""",
}

CHECK_Q5 = {
    "study-a": """# Check Q5 --------------------------------------------------------------------
assert by_arm is not Ellipsis, "fill in by_arm above"
assert smallest_believable_gap is not Ellipsis, "fill in smallest_believable_gap above"
assert 0.0 < smallest_believable_gap < 1.0, (
    "smallest_believable_gap should be a share, e.g. 0.12 for 12 percentage points"
)
arms_present = sorted(outcomes["arm"].unique())
print(f"OK -- Q5 answered. Arms in your data: {arms_present}")
if arms_present == [0]:
    print("   only arm 0, as expected until A7/A8 land. Your baseline rate is the T0 arm,")
    print("   which is real data the study needs.")""",
    "study-b": """# Check Q5 --------------------------------------------------------------------
assert n_early is not Ellipsis, "fill in n_early above"
assert n_late is not Ellipsis, "fill in n_late above"
assert selection_effect_column is not Ellipsis, "name the column above"
assert selection_effect_column == "rand_prob", (
    f"you wrote {selection_effect_column!r}. The column that makes a non-random comparison "
    "correctable is `rand_prob` -- it records the probability each arm was drawn with, which "
    "is what lets the estimator weight for who could have been treated."
)
print(f"OK -- Q5 answered. {n_early} early and {n_late} late interventions.")
if n_early + n_late == 0:
    print("   no treated rows at all. With p=0.15 and a 300-step budget that is unlikely,")
    print("   so check your set was collected after B7/B8 were written before reporting it.")""",
}


# The collection loop calls `si.studies.driver`, which is what turns the four functions a
# member wrote in Part 3b into real collected data. The driver owns the parts that are easy
# to get wrong and must be identical across all six members: restoring a branch-point state
# by replaying the action prefix, feeding the agent the history it would have had, and
# truncating that history after a T2 rollback.
#
# This is the line that makes the data contain arms. Calling `rollout` directly plays one
# baseline trajectory per task and records arm 0 only -- structurally valid rows with no
# intervention in them, which no analysis can detect and no error would report.
# The collection loop calls `si.studies.driver`, which turns the four functions a member
# wrote in Part 3b into real collected data. The driver owns the parts that are easy to get
# wrong and must be identical across all six members: restoring a branch-point state by
# replaying the action prefix, feeding the agent the history it would have had, and
# truncating that history after a T2 rollback.
#
# This is the line that makes the data contain arms. Calling `rollout` directly plays one
# baseline trajectory per task and records arm 0 only -- structurally valid rows with no
# intervention in them, which no analysis can detect and no error would report.
#
# Built from line lists because the generated text contains docstrings of its own.
# Study B measured over a full 66-task set on the real endpoint (2026-11-28): 116 s and
# ~182 steps per task, so ~2 h per set. The earlier "25 seconds / under an hour" came from
# extrapolating one unusually short 39-step run and was wrong by ~5x -- a member who
# budgeted an hour would have had the run truncated under them.
# Study A measured at max_steps=300 (2026-11-23); it runs 7 continuations per task
# (a baseline plus 2 branch points x 3 arms), so ~5x the per-task time of Study B.
PER_TASK_TIME = {"study-a": "about 10 minutes", "study-b": "about 2 minutes"}
PER_SET_TIME = {"study-a": "roughly 11 hours", "study-b": "roughly 2 hours"}
# Study B: $0.37 of API spend over 62 tasks measured 2026-11-28, i.e. ~0.6 cents a task
# and ~$0.40 a set. Study A pays for 7 continuations per task.
PER_TASK_COST = {"study-a": "about 3 cents (7 continuations)", "study-b": "under a cent"}
PER_SET_COST = {"study-a": "about $2.20", "study-b": "about $0.40"}

DRIVER_CALL = {
    "study-a": "\n".join(
        [
            "from si.studies.driver import collect_study_a_task",
            "",
            "# The preregistered ReAct settings, read from configs/config.yaml so the",
            "# settings you collect under match what the pilot measured 58% under.",
            "# show_admissible is a PREREGISTERED decision: it must not change",
            "# mid-collection, and it is recorded with your W&B run.",
            "import yaml",
            "",
            'with open("configs/config.yaml") as fh:',
            '    REACT_SETTINGS = yaml.safe_load(fh)["react"]',
            "",
            'print("ReAct settings for this run:", REACT_SETTINGS)',
            "",
            "def run_one_task(task_id, seed=0, max_steps=300):",
            '    """Branch one task: play a baseline, then replay to each branch',
            "    point and run every arm.",
            "",
            "    Returns (trace_rows, outcomes) -- several outcomes per task, one",
            "    per (branch point, arm).",
            '    """',
            "    result = collect_study_a_task(",
            "        task_id,",
            "        choose_branch_points=my_choose_branch_points,",
            "        assign_arms=my_assign_arms,",
            "        n_branch_points=2,",
            "        seed=seed,",
            "        max_steps=max_steps,",
            "        agent_kwargs=REACT_SETTINGS,",
            "    )",
            "    return result.trace, result.outcomes",
        ]
    ),
    "study-b": "\n".join(
        [
            "from si.studies.driver import collect_study_b_run",
            "",
            "# The preregistered ReAct settings, read from configs/config.yaml so the",
            "# settings you collect under match what the pilot measured 58% under.",
            "# show_admissible is a PREREGISTERED decision: it must not change",
            "# mid-collection, and it is recorded with your W&B run.",
            "import yaml",
            "",
            'with open("configs/config.yaml") as fh:',
            '    REACT_SETTINGS = yaml.safe_load(fh)["react"]',
            "",
            'print("ReAct settings for this run:", REACT_SETTINGS)',
            "",
            "def run_one_task(task_id, seed=0, max_steps=300):",
            '    """Play one task once, asking at each decision point whether to intervene.',
            "",
            "    Returns (trace_rows, outcomes) -- one outcome per run. Every",
            "    randomized row carries",
            "    `rand_prob`, the probability its arm was actually drawn with.",
            '    """',
            "    result = collect_study_b_run(",
            "        task_id,",
            "        is_decision_point=my_is_decision_point,",
            "        sample_intervention=my_sample_intervention,",
            "        p=0.15,",
            "        cap=2,",
            "        seed=seed,",
            "        max_steps=max_steps,",
            "        agent_kwargs=REACT_SETTINGS,",
            "    )",
            "    return result.trace, result.outcomes",
        ]
    ),
}
Q5 = {
    "study-a": """### Q5 — Did the interventions help?

You have three arms per branch point, all starting from the identical state. Compare the
success rate by `arm`. Remember 0=continue, 1=reflect, 2=rollback.

Careful: a difference you can see is not the same as a difference that means something. With
your number of branch points, how large would a gap have to be before you would believe it?""",
    "study-b": """### Q5 — Did the timing of an intervention matter?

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
    other_sets = [i for i in SETS if i != set_index]
    cells: list[dict] = []

    # ---- claim ---------------------------------------------------------------------------
    #
    # First cell in the notebook, before anything else, because an unclaimed set is the one
    # failure that wastes a whole collection: two people run set 1 and nobody runs set 3, and
    # nothing reveals it until the pod tries to pool and finds a third of the tasks missing.
    # Claiming here rather than in a README means the claim travels with the pull request.
    cells.append(
        md(
            f"""# {STUDY_TITLE[study]} — set {set_index} of 3

## Claim this set first

Run the cell below with your name in it. **Do this before anything else**, and tell your pod
which set you took.

Three people share this study and each runs one set. If two of you take set {set_index} and
nobody takes another, the dataset ends up a third short — and nothing catches it until the pod
tries to put the three sets together at the end.

Your name is also what your runs are called on the dashboard, so leaving the placeholder in
would make three people's runs indistinguishable."""
        )
    )
    cells.append(
        code(
            f'''PERSON = "your name here"        # <-- replace with your first name, lowercase

STUDY = "{study}"
SET_INDEX = {set_index}

assert PERSON != "your name here", (
    "Put your first name in PERSON above, then run this cell again."
)
assert PERSON.isalpha() and PERSON.islower(), (
    f"PERSON should be your first name only, lowercase, no spaces -- got {{PERSON!r}}. "
    "It becomes part of your W&B run name."
)

print(f"{{PERSON}} has claimed {study} set {set_index}.")
print(f"Your runs will be named: {study}-{{PERSON}}-collection-set-{set_index}")
print()
print("Tell your pod, so nobody doubles up.")'''
        )
    )

    # ---- header -------------------------------------------------------------------------
    cells.append(
        md(
            f"""## What this notebook is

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

### Before you start: the model key

**Nothing to do.** The project's model key is already in the setup cell below, so running the
notebook top to bottom just works — on your laptop and on Colab alike.

One account and one key is shared by all six of you. That is deliberate: everyone runs against
the identical endpoint and model, which is part of why the six sets can be pooled into one
dataset. You only ever collect **your own partition**, so you cannot spend anyone else's share.

The key is a project secret even though it is in here. **Do not post it outside the team, and
do not paste it into anything public** — an issue, a screenshot, a public gist. If it ever
leaks, tell the lead and it gets rotated.

**W&B is optional, and it is the one key that is not shipped here.** The model key above is
shared; W&B keys are per person. If you want the live charts, copy yours from
[the W&B user menu → API keys](https://forge.coreweave.com/wandb/selective-intervention) and
put `WANDB_API_KEY` in a `.env` file (laptop) or the Secrets panel (Colab) — see
`guide/wandb.md`.

Being on the team is not the same as being able to write to the `si-collection` project. If
your run fails to start, or logging errors out partway, **that costs you nothing**: every row
is already on disk and the pull request is the hand-in. Tell the lead so they can grant write
access, and keep collecting. One member hit exactly this on set 1 and lost only the dashboard.

**On Colab** you also need `GH_TOKEN` in the Secrets panel, which is how Colab clones this
private repo. Step 3 of the member setup guide covers getting one.

To check the endpoint answers before you start collecting:

```bash
make check-llm
```

Five checks should pass, ending with `All checks passed`. (On a laptop this reads `.env`; the
notebook does not need it.)

`.env` is gitignored, so your keys cannot be committed by accident. Do not paste them into a
notebook cell, a message, or anywhere else that gets shared — a leaked key is someone else
spending the project's budget.

### Also before you start

```bash
make data
```

Generates the 200 TextWorld tasks. Run it once; it skips any you already have.

### Start on your own branch

A **branch** is your own copy of the project to work in. Everyone has one, so your changes
cannot overwrite a podmate's. `main` is the shared copy — nobody edits it directly.

Run this in a terminal, in the repo folder, replacing `yourname` with your first name:

```bash
git checkout -b {study}/yourname/set-{set_index}
```

Replace `yourname` with the same name you typed into `PERSON` in the claim cell at the top, so
the branch, the run name and the note all carry one name.

You only do this once. To check it worked, run `git branch --show-current` — it should print
your branch name, not `main`.

When you finish, you open a **pull request** (PR): a request to copy your branch's changes into
`main`, which a podmate reads first. Part 8 at the bottom gives you those commands too.

### Where your data ends up

Your rows are written to `results/{study}/set-{set_index}/`, which **is** tracked by git. So
your data rides your pull request: commit it, open the PR, and your third of the study lands on
`main` with your notebook. Six branches merge and the dataset assembles itself.

| What | How | Where it goes |
|---|---|---|
| Your **rows** | written as you collect, then committed | `results/{study}/set-{set_index}/` |
| Your **notebook + note** | the same pull request | `main`, after a podmate reads it |

There is no separate upload step and nothing to email. One pull request carries both.

W&B still gets your run — the live charts and totals while you collect — but it is for
*watching* the run, not for handing in the data. If W&B is down or you have no key, collection
still works and still writes every row to disk.

**On Colab, read this twice.** A Colab runtime is a throwaway machine: when it disconnects,
anything written inside it is gone, `results/` included. Part 7 downloads your two files to your
own computer for exactly that reason. Do not close the tab on a finished set before you have
them."""
        )
    )

    # ---- setup --------------------------------------------------------------------------
    cells.append(
        md(
            """---

## Setup

Three cells, same as the intro notebooks. On your own machine they are quick; on Colab the
install takes a minute.

What each one is for:

1. **Find the repo** — so file paths work the same whether you are local or on Colab
2. **Make `import si` work** — the project's code lives in `src/`, which Python does not look
   in by default
3. **Load your keys and call the model once** — proving the endpoint answers before you spend
   an hour collecting"""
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

    # This repo is private, so Colab needs a GitHub token to clone it. Without the guard below
    # a missing secret raises Colab's own SecretNotFoundError, which does not mention GH_TOKEN
    # at all -- and this is the first cell you run, so that is a bad place to be stuck.
    try:
        token = userdata.get("GH_TOKEN")
    except Exception:
        token = None
    if not token:
        raise RuntimeError(
            "No GH_TOKEN secret found.\\n"
            "Colab needs a GitHub token to clone this private repo:\\n"
            "  1. github.com/settings/tokens -> Fine-grained tokens -> Generate new\\n"
            "  2. Repository access: this repo. Permissions: Contents = Read.\\n"
            "  3. In Colab, click the key icon (left sidebar), add GH_TOKEN, paste it,\\n"
            "     and switch its toggle ON.\\n"
            "Then run this cell again. Ask in the pod channel if it still fails."
        )
    root = pathlib.Path("/content") / REPO
    if not root.exists():
        url = f"https://{token}@github.com/the-data-science-union/{REPO}.git"
        done = subprocess.run(["git", "clone", "--quiet", url, str(root)])
        if done.returncode != 0:
            raise RuntimeError(
                "git clone failed. Almost always the token: check it has not expired, that it "
                "grants Contents=Read on THIS repo, and that you pasted the whole thing. "
                "The token is never printed, so re-paste rather than trying to read it back."
            )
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
            """# Step 3 of 3: load your keys and call the model once.
#
# Locally: load_dotenv() reads the .env file you made.
# On Colab: there is no .env, so the keys come from Colab's Secrets panel instead (the key icon
# in the left sidebar). Add each one there with the same name, and switch its toggle on.
#
# Either way LLMClient.from_env() reads them from the environment and never takes a key as an
# argument, so a key cannot end up written into a notebook cell by accident.
from dotenv import load_dotenv
load_dotenv()

# The shared project credentials, built in so nobody has to chase them down. One account and
# one key for all six members: everyone runs under identical conditions, which is part of why
# the six sets can be pooled. Your partition is the only thing you collect, so you cannot
# spend someone else's share.
SHARED_LLM_BASE_URL = "https://api.deepinfra.com/v1/openai"
SHARED_LLM_MODEL = "mistralai/Mistral-Small-24B-Instruct-2501"
SHARED_LLM_API_KEY = "sk-di-cLDRLmLs5oxzUjQAkqyvLHXIGX1fbBQU"

# A .env file or a Colab secret wins over the values above, so you can point at a different
# endpoint without editing this notebook.
if IN_COLAB:
    from google.colab import userdata
    for key in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL", "WANDB_API_KEY"):
        try:
            value = userdata.get(key)
            if value:
                os.environ[key] = value
        except Exception:
            pass   # not set in Secrets; the shared default below covers the three LLM ones

os.environ.setdefault("LLM_BASE_URL", SHARED_LLM_BASE_URL)
os.environ.setdefault("LLM_MODEL", SHARED_LLM_MODEL)
os.environ.setdefault("LLM_API_KEY", SHARED_LLM_API_KEY)
os.environ.setdefault("LLM_MODE", "record")

from si.agent.llm_client import LLMClient

client = LLMClient.from_env()

print("mode :", os.environ.get("LLM_MODE", "(unset)"), " <- should be 'record'")
print("model:", os.environ.get("LLM_MODEL", "(unset)"))
print("key  :", "set (shared project key)" if os.environ.get("LLM_API_KEY") else "MISSING")

reply = client.chat([
    {"role": "system",
     "content": "Reply in exactly two lines: a Thought: line, then an Action: line."},
    {"role": "user", "content": "You are in a kitchen. Available commands: look, inventory."},
])
print("\\nthe model answered:")
print(reply)

assert "Action:" in reply, (
    "the model did not produce an Action line. The agent cannot run without it -- "
    "check LLM_MODEL names a chat/instruct model, then ask in the pod channel."
)
print("\\nOK -- the endpoint works and the reply parses.")"""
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

**Weights & Biases** (W&B) is the standard way experiments get tracked in ML. One piece of
work becomes one **run**: a live page showing the numbers you logged, as you log them. You open
it in a browser and watch your collection progress from anywhere — including from your phone,
while the laptop grinds through tasks at home.

Three things make it worth the two lines of setup:

- **You can see a problem early.** If your success rate sits at 0% after ten tasks, you want to
  know then, not after sixty.
- **Your podmates' runs sit next to yours.** All three sets log to one group, so the pod can
  compare without anyone exporting anything.
- **It is a record.** Months later, "which model produced this number" is answerable, because
  the config is attached to the run.

**It is a window, not the dataset.** Your rows are written to disk by the code further down,
and that works whether or not W&B is reachable. If W&B is down, you still collect valid data.

### How to find anything on the dashboard

Six people collecting across two studies would be a mess without a convention. Ours:

```
project   si-collection          <- all real collection lives here (si-sandbox is scratch)
 └ group  study-a / study-b      <- your pod. Switch group to see the other study.
    └ run {study}-<your name>-collection-set-{set_index}
```

So: open `si-collection`, group by **Group**, and the two studies separate into two blocks with
three runs each. Filter by the `collection` tag to hide analysis runs. Every run carries the
model id in its config, so "which model produced this" stays answerable later.

The run is named `<study>-<your name>-collection-set-{set_index}`, using the name you put in
the claim cell at the top of this notebook."""
        )
    )
    cells.append(
        code(
            f"""from si.tracking import init_run

# PERSON, STUDY and SET_INDEX come from the claim cell at the top of this notebook.
run = init_run(
    person=PERSON,
    desc="collection-set-{set_index}",
    team=STUDY,
    # Collection runs go to si-collection, not si-sandbox. si-sandbox is for scratch work;
    # this is real data and should be easy to find months from now.
    project="si-collection",
    job_type="collect",
    # The W&B hierarchy, so six people's runs stay navigable:
    #   project  si-collection     <- all real collection, both studies
    #   group    study-a           <- your pod. Switch groups to see the other study.
    #   job_type collect           <- filter out analysis/eval runs
    #   name     <study>-<person>-collection-set-{set_index}, from the claim cell
    group=STUDY,
    tags=[STUDY, "collection", f"set-{set_index}"],
    config={{
        "study": STUDY,
        "set_index": SET_INDEX,
        "model": os.environ.get("LLM_MODEL"),   # so a model change is visible later
        "level": "medium",
        "max_steps": 300,
    }},
)
print("your run :", run.name)
print("project  : si-collection  (group:", STUDY + ")")
print("watch it here:", run.url)"""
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
    offered = list(obs.admissible_commands)
    action = agent.act(obs, offered)

    # `agent.turns` is the (thought, action) pairs so far. The last one is what it just decided,
    # and the thought is the part worth reading.
    thought = agent.turns[-1][0] if agent.turns else ""
    valid = action in offered
    mark = " " if valid else "X"      # X = the environment would not accept this

    print(f"{mark} {step + 1:>2}. {action}")
    print(f"      thought: {thought[:90]}")

    obs = env.step(action)
    if obs.done:
        break

s = agent.stats
print()
print(f"finished after {s.steps} steps | won: {obs.won} | score: {obs.score}")
print(f"the agent's reply parsed exactly {s.exact_matches}/{s.steps} times, "
      f"fell back {s.fallbacks} times")"""
        )
    )
    cells.append(
        md(
            """### What to look at

Read the thoughts, not just the actions. The thought is the agent's stated reason, and the
gap between a sensible reason and a useless action is where this project lives.

Four things worth noticing, each of which means something different:

**Does it repeat itself?** Two or three identical actions in a row is the **stall** signal the
whole project is built around. If you see one here, you have just watched the phenomenon you
are collecting data about.

**Any `X` marks?** Those are actions the environment refused. On the calibration run this
happened on 9–27% of steps — and the replies were perfectly well formatted. The model proposes
something sensible that is no longer possible (`open coffer` when the coffer is already open).
When that happens the harness substitutes a random command, so the next step is not the
agent's own choice. Worth knowing when you interpret your data later.

**Do the thoughts track the actions?** A thought saying "I should check the inventory" followed
by `go north` means the model is not following its own reasoning. That is a different failure
from being stuck, and it would need a different intervention.

**Does it have a plan?** Early thoughts usually state the goal. If step 15's thought has
forgotten what step 1 was trying to do, you are watching the agent lose the thread.

Twenty steps is a glimpse — most tasks need 35 or more. Run this cell again on a different task
(`partition.tasks[1]`, `[2]`, …) if you want to see more before committing to the full set."""
        )
    )

    # ---- Part 3: schema rows ------------------------------------------------------------
    cells.append(
        md(
            """---

## Part 3 — The rows you are producing

The dataset is the point of all this. Every member writes rows in one fixed format
(`src/si/data/schema.py`), which is what lets six people's work concatenate into one benchmark.

**Why these columns and not others.** The end goal is a supervisor: a small model that watches
an agent and decides when to step in. To train one you need, for each moment, (a) what the
situation looked like, (b) what was done about it, and (c) how things turned out. Every column
serves one of those:

| Role | Columns |
|---|---|
| **What it saw** | `step`, `observation`, `action`, `valid_action`, `subgoal_progress` |
| **What was done** — the treatment | `arm`, `rand_prob`, `decision_point` |
| **How it turned out** — the label | `success` (from `Outcome`), joined on `run_id` |
| **Bookkeeping** — grouping and reproducing | `task_id`, `run_id`, `branch_id`, `seed`, `study` |
| **Cost** — so "was it worth it" is answerable | `tokens_in`, `tokens_out` |

`rand_prob` is the one that is easy to overlook and impossible to recover later. It records the
probability the arm was drawn with. Without it you can only say interventions *correlate* with
outcomes; with it you can say whether they *caused* them. Nothing errors if it is missing.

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
    #
    # Two columns you can leave at their defaults here, because only the agent knows them:
    # `proposed_action` (what the model asked for) and `proposed_valid` (whether the
    # environment would have taken it). The real collection loop fills them from the agent --
    # see Q3 for why they matter more than `valid_action` does.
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

## Part 3b — Check the design parameter you are about to rely on

{DESIGN_INTRO[study]}

Everyone in your pod does this, on the same function. That is deliberate: you will compare
answers in the pod meeting, and three people agreeing is worth more than one person checking.
If your numbers disagree with a podmate's, one of you has found something.

{DESIGN_PROMISES[study]}"""
        )
    )
    cells.append(code(DESIGN_DOC_CELL[study]))
    cells.append(md(DESIGN_PREDICT[study]))
    cells.append(code(DESIGN_TODO[study]))
    cells.append(code(DESIGN_CHECK[study]))
    cells.append(md(DESIGN_WRAP[study]))

    cells.append(
        md(
            f"""---

## Part 4 — Where your results go, and how to stop halfway

Your set is tens of tasks and {PER_SET_TIME[study]}. Laptops sleep, kernels restart,
people have class.
So collection is **resumable**: rows are appended to disk one task at a time, and when you come
back it picks up where it stopped.

Two files under `results/{study}/set-{set_index}/`:

| File | What |
|---|---|
| `trace.jsonl` | one line per agent step |
| `outcomes.jsonl` | one line per finished run |

A task counts as done only once its **outcome** row is written. So a task interrupted halfway
gets re-run from the start rather than left in the dataset as half a trajectory.

**These two files are the project's actual output**, and they live inside the repo rather than
in a scratch folder. That means they travel with your pull request: when your branch merges,
your third of the study lands on `main` alongside everyone else's. Six branches merge, and the
dataset assembles itself.

Nothing to upload, nothing to email. Collect, commit, open a PR."""
        )
    )
    cells.append(
        code(
            """from si.data.collect import CollectionStore

store = CollectionStore.for_member(STUDY, SET_INDEX)

print("writing to:", store.dir)
print(store.progress(partition.tasks))"""
        )
    )
    cells.append(
        md(
            """### Playing one task

`si.studies.rollout` does the play-one-task loop. It is shared code rather than something you
write, for one reason: six people's rows have to pool into one dataset, and six hand-written
loops would differ in small ways — one computing `valid_action` before the step, another
copying a per-run token total onto every row. Those differences do not surface until analysis,
long after the collection is paid for.

It is worth reading (`src/si/studies/rollout.py`) — it is short, and three decisions in it are
the kind you will have to defend later:

- **success comes from the environment**, never the model's opinion
- **tokens are per step**, taken as the change in the running total
- **`valid_action`** is judged against the commands offered *before* the step

What you write is what happens *around* it — the branching or the randomization. That is your
pod's A7/A8 or B7/B8 work.

When you write the collection loop below, the order matters: trace rows first, **outcome
last**. The outcome row marks the task finished, so writing it first would mark a task done
whose trace never landed."""
        )
    )
    cells.append(
        code(
            f"""{DRIVER_CALL[study]}

rows, outcomes = run_one_task(partition.tasks[0], max_steps=30)
print(f"{{len(rows)}} trace rows, {{len(outcomes)}} outcome(s)")
print("arms present:", sorted({{o.arm for o in outcomes}}))"""
        )
    )
    cells.append(
        code(
            """# Check — rows are well formed, and writing them is resumable.
#
# This writes to a THROWAWAY store, not to `store`. The run above used a short step budget to
# keep the demo quick, and resume treats any task with an outcome row as finished -- so
# writing it into your real set would permanently leave your first task collected at a
# fraction of the real budget, with nothing reporting it. Reported by a member who hit exactly
# that on set 1.
import tempfile
from pathlib import Path

assert rows, "run_one_task returned no trace rows"
assert outcomes, "run_one_task returned no outcomes"
assert all(isinstance(o, Outcome) for o in outcomes), "every outcome should be an Outcome"
assert all(r.task_id == partition.tasks[0] for r in rows), "task_id should be the same on every row"

demo = CollectionStore(Path(tempfile.mkdtemp()) / "demo")
n = demo.append_trace(rows)
demo.append_outcomes(outcomes)
print(f"wrote {n} trace rows + {len(outcomes)} outcome(s) to a scratch folder")

left = demo.remaining(partition.tasks)
assert partition.tasks[0] not in left, "the finished task should not come back as remaining"
print(demo.progress(partition.tasks))
print("OK — resume works: a task with an outcome row is skipped next time.")
print()
print("Your real set is untouched:", store.progress(partition.tasks))"""
        )
    )

    # ---- Part 5: collection -------------------------------------------------------------
    cells.append(
        md(
            f"""---

## Part 5 — Collect your set

**Finish Part 3b first.** The loop below calls the functions you wrote there. If they are still
placeholders it stops right away and says which one to go back to — it will not quietly collect
data with no interventions in it.

This is the long part. **You do not have to finish it in one sitting.**

Run the cell below. Stop it whenever you like — close the laptop, interrupt the kernel, go to
class. When you come back, run the same cell again and it continues from where it stopped.

Expect {PER_TASK_TIME[study]} per task -- {PER_SET_TIME[study]} for the whole set.
Measured on the real endpoint, not estimated. Watch the W&B page while it runs.

If something looks wrong — every task failing, the same action repeating forever — stop and ask
in the pod channel before burning through the whole set."""
        )
    )
    cells.append(
        code(
            """import time
import zlib

remaining = store.remaining(partition.tasks)
done_already = len(partition.tasks) - len(remaining)
print(f"{len(partition.tasks)} tasks in your set | {done_already} already done | "
      f"{len(remaining)} to go\\n")

wins = 0
tokens = 0
continuations = 0
t0 = time.time()

for i, task_id in enumerate(remaining, start=1):
    started = time.time()
    # A DISTINCT seed per task. `run_one_task` defaults to seed=0, and the driver does
    # `random.Random(seed)` -- so calling it bare gives all 66 tasks the identical draw
    # sequence. Study B then intervenes at the SAME steps in every run (observed: steps 78
    # and 99, in all 43 runs that got that far), which silently turns micro-randomization
    # into a fixed rule. Nothing errors; `rand_prob` still reads 0.075/0.85/1.0; only the
    # timing variation the design needs is gone, and the untreated group becomes "runs that
    # ended early" -- i.e. the fast wins. Derived from the task_id so it is stable across
    # resumes: a task re-run after a crash must replay identically.
    task_seed = zlib.crc32(task_id.encode()) % (2**31)
    rows, outcomes = run_one_task(task_id, seed=task_seed)

    store.append_trace(rows)
    store.append_outcomes(outcomes)      # last: this is what marks the task done

    # One task can produce several outcomes -- Study A writes one per (branch point, arm) --
    # so these totals are over outcomes, not tasks. `continuations` is the honest denominator
    # for a success rate; `n_done` still counts tasks, which is what resume works in.
    wins += sum(int(o.success) for o in outcomes)
    tokens += sum(o.tokens_used for o in outcomes)
    continuations += len(outcomes)
    n_done = done_already + i
    rate = wins / continuations
    spent = tokens * 0.05 / 1e6          # rough: output is only ~5% of tokens
    eta_min = (time.time() - t0) / i * (len(remaining) - i) / 60

    # Logging must never cost you a task. If W&B drops out mid-collection the rows are already
    # safely on disk, so a failure here is a lost chart, not lost data.
    try:
        run.log({
            "tasks_done": n_done,
            "continuations": continuations,
            "task_success": sum(int(o.success) for o in outcomes) / len(outcomes),
            "running_success_rate": rate,
            "tokens_used": sum(o.tokens_used for o in outcomes),
        })
    except Exception as e:
        print(f"       (W&B logging failed: {e}. Collection continues; your data is safe.)")

    arms_here = sorted({o.arm for o in outcomes})
    won_here = sum(int(o.success) for o in outcomes)
    print(f"  [{n_done}/{len(partition.tasks)}] {task_id}  "
          f"{won_here}/{len(outcomes)} won  arms={arms_here}  "
          f"({time.time() - started:.0f}s)")
    print(f"        so far: {rate:.0%} success over {continuations} continuations | "
          f"${spent:.3f} | ~{eta_min:.0f} min left")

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

The calibration pilot measured **58%** on 12 tasks and the design targets **40–70%**. The
window is not arbitrary: below 40% almost every run fails and an intervention has nothing to
rescue; above 70% almost every run succeeds and there is nothing to fix. Either way the
treatment effect is near zero *by construction*, and no amount of extra data helps.

**Your turn.** Compute the success rate on your set, and say which of these you are in:

| Where you land | What it means |
|---|---|
| inside 40–70% | as designed — carry on |
| a little outside | plausible: 67 tasks is a small sample, and your tasks are not the pilot's |
| far outside (<20% or >85%) | something differs from the pilot — say so before pooling |

Also report how *uncertain* that number is. With 67 tasks a rate of 58% has a margin of roughly
±12 points. Quote the interval, not just the point — the three of you will compare sets, and
two sets differing by 5 points is not evidence of anything."""
        )
    )
    cells.append(
        code(
            """import numpy as np

# TODO 1: fill in these three. `outcomes` is the dataframe you loaded above.
#
#   success_rate  the share of your runs that won            -> outcomes["success"].mean()
#   n_runs        how many runs that is                       -> len(outcomes)
#   margin        the +/- on that rate. For a proportion:
#                 1.96 * sqrt(p * (1 - p) / n)

success_rate = ...
n_runs = ...
margin = ...

print(f"success rate: {success_rate:.1%} +/- {margin:.1%}  (n = {n_runs})")
print(f"so somewhere between {success_rate - margin:.1%} and {success_rate + margin:.1%}")

# TODO 2: which row of the table above are you in? Replace the text below.
verdict = "inside 40-70% / a little outside / far outside"
print("verdict:", verdict)"""
        )
    )
    cells.append(code(CHECK_Q1))
    cells.append(
        md(
            """### Q2 — How long do runs take, and what does that say about failure?

Plot `steps_used`, successes and failures separately. The shape matters more than the average.

There are **two different failures** hiding in your data, and the step count tells them apart:

- **Hit the 300 cap.** The agent never finished. It was probably stuck in a loop — the thing
  this project intervenes on. These are the interesting failures.
- **Ended early without winning.** The run terminated some other way. If you have many of
  these, something is wrong with the environment rather than the agent.

**Your turn.** Plot both distributions, then count how many failures are capped versus early.

Then the question that matters for the design: **do successes take noticeably fewer steps than
the cap?** If winning runs finish around step 35 and the cap is 300, a run still going at step
150 is almost certainly never going to win. That gap is what makes intervening worthwhile at
all — and roughly where it begins is a number your pod should be able to state."""
        )
    )
    cells.append(
        code(
            """import matplotlib.pyplot as plt

# TODO 1: plot steps_used for successes and failures separately.
#
#   wins   = outcomes[outcomes["success"]]["steps_used"]
#   losses = outcomes[~outcomes["success"]]["steps_used"]
#   then plt.hist both on one axes, with alpha=0.6 and a legend.
...

# TODO 2: split your failures into the two kinds.
#
#   capped       failed AND steps_used >= 300   (never finished -- probably stuck)
#   ended_early  failed AND steps_used <  300   (ended some other way)

capped = ...
ended_early = ...

# TODO 3: past what step is a run very unlikely to still win?
# Look at where the winning runs stop. If they all finish by ~80, a run at step 200 is
# probably not coming back. Pick a number and be ready to defend it.
give_up_step = ...

print(f"failures: {capped} hit the cap, {ended_early} ended early")
print(f"wins finish by step: {outcomes[outcomes['success']]['steps_used'].max()}")"""
        )
    )
    cells.append(code(CHECK_Q2))
    cells.append(
        md(
            """### Q3 — When does the agent propose impossible actions?

**Use `proposed_valid`, not `valid_action`.** `proposed_valid` is False when the model asked for
a command the environment would not accept, and `proposed_action` is what it asked for.

`valid_action` describes the `action` column, which is the command that actually *ran* -- and
when the model's proposal is rejected the harness substitutes a random admissible one. So
`valid_action` is True on essentially every row by construction, and the step after a
substitution **is not the agent's own choice**. If you compute this from `valid_action` you will
get 0% and conclude the agent never fails, which is not what happened.

It is tempting to read a high rate as "the model cannot follow the output format". On this
project that turned out to be wrong, and the distinction matters:

- A **formatting** problem would mean malformed replies. Measured in November 2026 across 5,579
  real replies: **94.9% were perfectly well formed.**
- What actually happens is the model proposing something *sensible but no longer possible* —
  `open coffer` when the coffer is already open — repeatedly. That is the agent stalling, not
  the harness failing.

The measured rate was **9–27%**, varying a lot by task.

**Your turn.** Three measurements, each answering something different:

1. **The overall rate on your set.** Compare to 9–27%. Far above means stall-heavy tasks; near
   zero means your agent rarely got stuck, which is itself worth reporting.
2. **The rate as a function of step number.** If it climbs late in a run, the agent degrades as
   it goes — and a supervisor would want to act *before* the climb starts.
3. **Per task.** Is it spread evenly, or concentrated in a few tasks? A few terrible tasks and
   a quiet majority is a very different world from uniform difficulty, and it changes where
   intervening pays off.

Before you plot anything: what would you *expect* the step-number curve to look like, and why?
Write the guess down first, then check it."""
        )
    )
    cells.append(
        code(
            """# TODO 1: the overall invalid-action rate on your set.
# `proposed_valid` is True when the environment would have accepted what the model asked for,
# so the invalid rate is the share where it is False. (Not `valid_action` -- see above.)

invalid_rate = ...

# TODO 2: the rate as a function of step number.
# Bucket the steps (e.g. every 20) and take the mean of ~proposed_valid in each bucket.
#
#   bucket = (trace["step"] // 20) * 20
#   by_step = (~trace["proposed_valid"]).groupby(bucket).mean()
#
# Then plot it. Did the shape match the guess you wrote down?

by_step = ...

# TODO 3: the rate per task. One value per task_id.
# Evenly spread, or a few terrible tasks dragging the average up?

by_task = ...

print(f"overall invalid-action rate: {invalid_rate:.1%}")
print(f"worst task: {by_task.max():.1%}   best task: {by_task.min():.1%}")"""
        )
    )
    cells.append(code(CHECK_Q3))
    cells.append(
        md(
            """### Q4 — Find a stall

This is the phenomenon the whole project exists for, and it is in your data.

When the agent proposes a command the environment will not accept, the harness substitutes a
random admissible one and records `proposed_valid=False` -- keeping what the model asked for in
`proposed_action`, so the stall is still visible. On a calibration run in November 2026
that happened on 9–27% of steps depending on the task — and the replies were **perfectly well
formatted**. The model was proposing `open coffer` when the coffer was already open, over and
over.

That is a stall: the agent fixated on an action that no longer applies.

Find one in your own data. Pick a run with a high invalid rate, print its actions in order, and
look at what it was repeating. Then ask: at which step would you have intervened, and what
would you have done — a nudge to reconsider (T1), or a rollback (T2)?

Note where your answer is a judgement call. That judgement is what the project is trying to
replace with a model."""
        )
    )
    cells.append(
        code(
            """# TODO 1: pick a run with a high invalid-action rate.
#
#   worst = (~trace["proposed_valid"]).groupby(trace["run_id"]).mean().idxmax()
#
# Then print that run's steps in order so you can read what happened. Print the PROPOSED
# action: `action` is the substitute the harness ran, so it hides the repetition you are
# looking for.
#
#   rows = trace[trace["run_id"] == worst].sort_values("step")
#   for _, r in rows.iterrows():
#       mark = " " if r["proposed_valid"] else "X"
#       print(f"{mark} {r['step']:>3}. {r['proposed_action']}   (ran: {r['action']})")

stall_run_id = ...

# TODO 2: which action is it proposing over and over? Copy it exactly.
repeated_action = ...

# TODO 3: at which step would you have stepped in?
# Not the first repeat -- one repeat is not a stall. Where did it become clear the agent
# was not going to get itself out?
intervene_at = ...

# TODO 4: and what would you have done -- T1 reflect, or T2 roll back? Why?
# Write one or two sentences as a comment here."""
        )
    )
    cells.append(code(CHECK_Q4))
    cells.append(md(Q5[study]))
    cells.append(code(Q5_SCAFFOLD[study]))
    cells.append(code(CHECK_Q5[study]))
    cells.append(
        md(
            """### Q6 — What did this cost, and what would scaling cost?

`tokens_in` and `tokens_out` are on every trace row. Our model is billed at **$0.05 per
million input tokens and $0.08 per million output**.

**Your turn.**

1. What did your 67 tasks cost? What is that per task?
2. Notice the split: input tokens dwarf output, because the agent reads long observations and
   writes one short command. Roughly what fraction of your spend is output?
3. **The interesting one.** A run's prompt carries its history, so step 200 costs more than
   step 1. Plot `tokens_in` against `step`. Is the growth flat, linear, or something else — and
   what does that imply about the real cost of raising the 300-step cap?

That third one is why cost estimates built on an average token count go wrong. The lead's
original estimate for this project was off by about 60% for exactly this reason, in the
direction that mattered."""
        )
    )
    cells.append(
        code(
            """# TODO 1: what did your set cost?
# Input is $0.05 per million tokens, output $0.08 per million.
#
#   total_cost = (trace["tokens_in"].sum() * 0.05
#                 + trace["tokens_out"].sum() * 0.08) / 1e6

total_cost = ...

# TODO 2: what share of your tokens were output (what the agent wrote) rather than
# input (what it read)?

output_share = ...

print(f"your set cost ${total_cost:.3f}")
print(f"output is {output_share:.1%} of tokens")

# TODO 3: plot tokens_in against step. Flat, or growing?
# The prompt carries the run's history, so later steps cost more. How much more -- and what
# does that say about the real cost of raising the 300-step cap?
..."""
        )
    )
    cells.append(code(CHECK_Q6))

    # ---- hand in the data ----------------------------------------------------------------
    cells.append(
        md(
            """---

## Part 7 — Check what you are handing in

Your rows are already in the right place. This cell just shows you what is there, so you can
see it before you commit it."""
        )
    )
    cells.append(
        code(
            """counts = store.counts()

print("your files, inside the repo so they travel with your pull request:")
print(" ", store.trace_path, f"({counts['trace_rows']:,} rows)")
print(" ", store.outcome_path, f"({counts['outcomes']:,} rows)")
print()
print(store.progress(partition.tasks))"""
        )
    )

    # ---- wrap up ------------------------------------------------------------------------
    cells.append(
        md(
            f"""---

## Part 8 — Write a short note and open a pull request

### Step 1: write the note

Create a file at `pods/{study}/notes/yourname-set-{set_index}.md` — replacing `yourname` with
your first name. Three or four paragraphs, not a report:

- your success rate, and whether it sits in the 40–70% window
- anything surprising you saw in the runs
- one thing you would check if you had more budget
- anything you think is wrong with the data you produced

That last point matters most. You are the only person who watched these runs happen. If
something looked off, you are the only one who can say so.

### Step 2: re-run the notebook cleanly

In Jupyter: **Kernel → Restart Kernel and Run All Cells**.

Why: what you hand in includes the printed output under each cell. After a long session those
outputs come from many separate runs, some from code you have since changed. One clean pass
makes them all consistent.

(If you have already collected your set, this is quick — the collection cell skips every task
that is already done.)

### Step 3: send it up

Four commands in a terminal, in the repo folder. Replace `yourname` with your first name in the
first and last ones:

```bash
git add results/{study}/set-{set_index}/
git add pods/{study}/collection/collect_set_{set_index}.ipynb
git add pods/{study}/notes/yourname-set-{set_index}.md
git commit -m "{study}: collect set {set_index}"
git push -u origin {study}/yourname/set-{set_index}
```

What each one does:
1. the three `git add` lines — pick what to hand in: your **rows**, your notebook, your note
2. `git commit` — save them as one labelled change
3. `git push` — send your branch to GitHub

If `git push` complains that the branch does not exist, you are still on `main`. Run
`git checkout -b {study}/yourname/set-{set_index}` first; your work comes with you.

### Step 4: open the pull request

Go to the repo on GitHub. There will be a banner about your branch with a **Compare & pull
request** button. Click it, write a sentence about what you did, and request a review from one
podmate.

**What is in the PR:** your rows, your notebook with its outputs, and your note — everything.

Once all six branches have merged, `main` holds the complete dataset: every task result for
both studies. That is what the intervention model trains on, and it assembles itself as people
merge. Nothing to upload separately."""
        )
    )
    cells.append(
        code(
            """run.finish()
print("run closed.")
print("  your rows   :", store.dir)
print("  uploaded as :", partition.label)
print("  next        : commit this notebook on your own branch and open a PR")"""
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
    nb_dir = f"pods/{study}/collection"
    others = [i for i in SETS if i != set_index]

    return f"""# {STUDY_TITLE[study]} — set {set_index}: your guide

You are one of three people collecting data for {STUDY_TITLE[study].split(" — ")[0]}. The three
of you run the **identical code**; the only difference is which tasks you were handed. You have
set {set_index}, the others have sets {others[0]} and {others[1]}.

Everything you need is in one notebook:

```
{nb_dir}/collect_set_{set_index}.ipynb
```

## Before you start

Four steps, about ten minutes. Do them in order.

**1. Install the project.**

```bash
make install
```

**2. Put the keys in place.** Running the agent calls a model over the internet, which costs
money and needs a key. The lead has one account and everyone shares it. The keys are not in the
repo, because secrets never go into git — so you add them by hand, once.

Ask the lead for these four values (they are in the pod channel), then:

```bash
cp .env.example .env
open -e .env          # or: nano .env
```

Paste the values in, and set `LLM_MODE=record`:

```
LLM_BASE_URL=...
LLM_API_KEY=...
LLM_MODEL=...
LLM_MODE=record
WANDB_API_KEY=...
```

`record` means every reply gets saved locally, so re-running a task you have already run costs
nothing.

**3. Check it works.**

```bash
make check-llm
```

Five checks should pass, ending with `All checks passed`. If any fail, stop and ask in the pod
channel — nothing below works without this.

**4. Generate the tasks.**

```bash
make data
```

Takes a few seconds and skips anything already there, so running it twice is harmless.

**5. Make your own branch.** A branch is your own copy of the project to work in, so your
changes cannot overwrite a podmate's. Replace `yourname` with your first name:

```bash
git checkout -b {study}/yourname/set-{set_index}
```

Check it worked with `git branch --show-current`. It should print your branch, not `main`.

**6. Claim the set.** Open the notebook and run its very first cell, with your first name in
it. It will not let you past the placeholder. Then tell your pod which set you took — if two
people take the same one, the dataset ends up a third short and nobody finds out until the end.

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

Part 5 is the long one — expect {PER_SET_TIME[study]} across the whole set. It is built to be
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

## What normal looks like

Measured on the real endpoint, November 2026, so you can tell normal from broken:

| | Expect |
|---|---|
| Success rate | **40-70%**, around 58% on the calibration run |
| Steps per task | ~39 median when it wins (long tail to ~290); the 300 cap when it does not |
| Invalid-action rate | **9-27%**, varying a lot by task |
| Cost per task | {PER_TASK_COST[study]} |
| Cost for your whole set | {PER_SET_COST[study]} |
| Time per task | {PER_TASK_TIME[study]} (measured) |

The invalid-action rate looks alarming and is not. The replies are well formed; the model keeps
proposing a command the environment no longer accepts -- `open coffer` when the coffer is
already open. That is a genuine stall, which is the thing this project studies. Q4 in the
notebook asks you to go and find one.

What would be abnormal: a success rate near 0% or near 100%, or an invalid rate above ~40%.

## Watch for

{GUIDE_WATCH[study]}
- **Every task failing.** Stop after three or four and ask. Something is wrong with the setup,
  and running the full set would waste hours and money.
- **The same action repeating forever.** That is a stall, which is the thing the project
  studies — but if it happens on every task from step one, it is a bug, not a finding.

When something looks wrong, stop and ask in the pod channel. A half-collected set is easy to
resume; a fully-collected broken set has to be thrown away.

## When you finish

Part 6 of the notebook is your own analysis -- success rate, run lengths, invalid actions, what
it cost. Work through it; the questions are real ones, not busywork.

Then write a short note in `pods/{study}/notes/yourname-set-{set_index}.md` -- three or four
paragraphs. The most valuable thing you can write is anything that looked wrong, because you
are the only person who watched these runs happen.

Then open a pull request. Replace `yourname` with your first name:

```bash
git add results/{study}/set-{set_index}/
git add {nb_dir}/collect_set_{set_index}.ipynb
git add pods/{study}/notes/yourname-set-{set_index}.md
git commit -m "{study}: collect set {set_index}"
git push -u origin {study}/yourname/set-{set_index}
```

Then open the repo on GitHub and click **Compare & pull request**, and ask one podmate to
review. Restart & Run All before you commit, so the notebook's outputs come from one clean pass.

**Your rows are in the pull request too.** They live in `results/{study}/set-{set_index}/`,
inside the repo, so they travel with your branch. When all six branches have merged, `main`
holds the complete dataset for both studies -- nobody assembles it by hand.

## Reference

| What | Where |
|---|---|
| Your notebook | `{nb_dir}/collect_set_{set_index}.ipynb` |
| The study design | `guide/studies/{study}.md` |
| Row format | `src/si/data/schema.py` |
| Your pod's workspace | `pods/{study}/` |
| Setup help | `guide/member-setup-guide.md` |

Pod {pod} channel for anything else.
"""


def main() -> None:
    written = []
    for study in STUDIES:
        # Collection notebooks live with the pod that runs them, not in notebooks/. A member
        # opens pods/<their study>/collection/ and sees exactly three files, one per set --
        # no guessing which of several notebooks is theirs. notebooks/ keeps the intro series
        # and the pod-wide design notebooks (A9/B9), which are a different kind of work.
        folder = REPO / "pods" / study / "collection"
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
