"""The one way every supervisor notebook builds its features.

Six members train supervisor models in six notebooks. A supervisor here is not an LLM and not
an agent: it is a small fast model that reads the agent's trace at a checkpoint and decides
continue vs intervene. If each notebook hand-rolls its own feature code, the six results stop
being comparable and the pod's leaderboard means nothing. So every notebook imports this
module, and nothing here depends on lightgbm, torch or econml -- pandas, numpy and sklearn
only, so it imports in under a second and cannot break a member's notebook.

The features are the hand-built ones from the plan's section 6.1. Two of that section's items
cannot be computed from the columns we actually collected; `UNAVAILABLE_FEATURES` says which
and why, rather than quietly substituting something else.

Three traps live in this data. Each one produces a plausible-looking frame full of wrong
numbers, and none of them raises an error, so each is handled here once instead of six times:

1.  **`valid_action` is not the invalid-action signal.** It is `True` on 100% of rows, because
    the harness substitutes an admissible command whenever the model's proposal is refused. The
    signal is `proposed_valid`, which is `False` on about 9.5% of rows. A feature built from
    `valid_action` is a constant, and a constant feature trains without complaint.

2.  **`arm` is stamped on every row of a branch, not just the decision point.** So any feature
    averaged over a branch's rows leaks the treatment label into the covariates, and the model
    scores brilliantly on a quantity it could never see at decision time. Everything here is
    built from the *baseline prefix* only -- the rows where `branch_id` is null, up to and
    including the branch step. `build_features` enforces this and
    `tests/test_features.py` asserts it.

3.  **The branch step is not a column.** It is encoded in the branch id
    (`medium-task_2000-s14-T1_REFLECT-0` branched after baseline step 14) and has to be parsed
    out. It is also the dominant covariate -- success runs about 79% at steps 1-50 and about 4%
    at steps 201-400 -- so a model that omits it is mostly predicting noise.

Owner: P3 Modeling.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from si.paths import get_paths

# Section 6.1 asks for these two and the collected trace cannot supply them. Named here rather
# than approximated, so nobody reports a substitute as the real thing.
UNAVAILABLE_FEATURES = {
    "plan_changes": (
        "The trace has no plan or scratchpad column -- only `action`, `proposed_action` and "
        "`observation`. The ReAct agent's plan text was never written to the trace, so a plan "
        "change cannot be detected. Collecting it would need a schema change, which is out of "
        "scope here. `repeat_ratio` and `max_repeat` are the nearest *behavioural* stand-ins, "
        "but they measure repetition, not replanning; do not report them as plan changes."
    ),
    "step_embeddings": (
        "Sentence embeddings of recent steps are a section 6.1 feature, but they need "
        "sentence-transformers plus a model download, which would make this module slow to "
        "import and able to fail inside a member's notebook. `recent_text` is returned so a "
        "notebook that wants embeddings can encode that column itself; the join key is "
        "(task_id, branch_step)."
    ),
}

# The hand-built features, each with what it measures and why a supervisor might care. Order is
# the column order of `build_features`, so every member's design matrix has identical columns in
# identical positions.
FEATURE_DOCS = {
    "branch_step": (
        "Step index: how deep into the run the checkpoint is. The single strongest covariate in "
        "Study A -- late checkpoints almost never succeed, so the same trace features mean "
        "something different at step 10 and step 250."
    ),
    "steps_so_far": (
        "Number of trace rows actually observed in the prefix. Equals branch_step whenever the "
        "trace is complete, and differs if a step is missing, so it is kept separately rather "
        "than assumed."
    ),
    "invalid_rate": (
        "Fraction of the prefix where the agent's *proposed* action was refused "
        "(`proposed_valid` is False). A rising rate means the agent is guessing at commands the "
        "environment does not accept, which is the classic pre-stall signature."
    ),
    "invalid_rate_recent": (
        "The same rate over the last `recent_window` steps only. Separates an agent that "
        "floundered early and recovered from one that is failing right now -- the second is the "
        "one worth interrupting."
    ),
    "n_invalid": (
        "Raw count of refused proposals. Keeps the magnitude that `invalid_rate` divides away: "
        "two refusals in four steps is noise, fifty in a hundred is a stuck agent."
    ),
    "distinct_actions": (
        "Number of distinct executed actions in the prefix. Low variety over many steps means "
        "the agent is cycling through a few commands instead of exploring."
    ),
    "max_repeat": (
        "Largest number of times any single action was executed. The blunt repeated-action "
        "signal: an agent that has run `go north` eleven times is looping."
    ),
    "repeat_ratio": (
        "1 - distinct_actions / steps_so_far. Scale-free version of the above, so it is "
        "comparable between a 10-step and a 200-step prefix."
    ),
    "max_repeat_recent": (
        "Largest repeat count within the last `recent_window` steps. Catches a loop that just "
        "started, which the whole-prefix count dilutes."
    ),
    "repeated_bigram": (
        "Count of adjacent action pairs (n-gram, n=2) that occur more than once. Detects "
        "two-step oscillation such as north/south, which `max_repeat` alone treats as ordinary "
        "variety."
    ),
    "progress": (
        "The TextWorld score at the end of the prefix. `subgoal_progress` is live, not dead: it "
        "takes 3 distinct values and changes within-run on 46% of Study A branches. Its low "
        "mean (0.078) is reward sparsity, not a broken column."
    ),
    "steps_since_progress": (
        "Steps since `subgoal_progress` last increased (the whole prefix length if it never "
        "did). The plan's 'steps since last progress': the most direct measure of a stall, and "
        "the quantity a human supervisor watches."
    ),
    "progress_rate": (
        "progress / steps_so_far. Separates slow-but-moving from fast-and-stuck, which "
        "`progress` and `steps_since_progress` each miss on their own."
    ),
    "tokens_so_far": (
        "Total tokens (in + out) spent in the prefix. The plan's 'tokens used': the budget "
        "already sunk, which is what an intervention's token cost has to be weighed against."
    ),
    "tokens_per_step": (
        "Mean tokens per step in the prefix. Rising cost per step means growing context or "
        "longer deliberation, often as the agent re-reads a history it is not using."
    ),
    "obs_len_mean": (
        "Mean observation length in characters. Short, repetitive observations ('You can't go "
        "that way.') indicate the agent is bouncing off the environment."
    ),
    "obs_len_last": (
        "Length of the final observation before the checkpoint. The most recent evidence the "
        "supervisor would actually have in hand."
    ),
}

FEATURE_COLUMNS = tuple(FEATURE_DOCS)

# A Study A branch id: medium-task_2000-s14-T1_REFLECT-0 -> branch step 14. The branch's own
# first row is step 15, so the prefix is steps 1..14 inclusive.
_BRANCH_STEP_RE = re.compile(r"-s(\d+)-")

# Study B logs the probability that *continuing* was drawn, so P(treat) = 1 - rand_prob. At
# rand_prob == 1.0 continuing was certain, the row carries no counterfactual information, and
# any IPW or DR weight would divide by zero.
CONTINUE_PROB_CAP = 1.0


def branch_step_from_id(branch_id: str) -> int:
    """Parse the baseline step a Study A branch forked after, out of its id.

    `medium-task_2000-s14-T1_REFLECT-0` -> 14. The branch's first new row is step 15, so a
    prefix of steps 1..14 is everything the supervisor could have seen at the checkpoint.

    Args:
        branch_id: a Study A branch id.

    Returns:
        The baseline step the branch forked after.

    Raises:
        ValueError: if the id carries no `-s<N>-` segment. This is deliberately loud: a silent
            fallback would drop the dataset's strongest covariate.
    """
    match = _BRANCH_STEP_RE.search(str(branch_id))
    if match is None:
        raise ValueError(
            f"no branch step in branch_id {branch_id!r}: expected a '-s<N>-' segment, as in "
            "'medium-task_2000-s14-T1_REFLECT-0'"
        )
    return int(match.group(1))


def pooled_dir(study: str, pooled_dir: Path | str | None = None) -> Path:
    """Locate a pooled study directory from anywhere.

    Resolved through `si.paths`, the only module allowed to know a directory layout, so this
    works whether the notebook's cwd is the repo root, `pods/study-a/training/`, or
    `/content/<repo>` on Colab -- `paths.repo_root()` walks up from the installed package
    rather than from the working directory. On Colab, where the data lives on Drive instead of
    in the checkout, set `SI_DATA_DIR` and everything here follows it.

    Args:
        study: `"study-a"` or `"study-b"`.
        pooled_dir: an explicit directory, which wins over everything else.

    Returns:
        The directory holding `outcomes.jsonl` and `trace.jsonl`.

    Raises:
        FileNotFoundError: if the directory or either file is missing, naming what it looked
            for and how to override it.
    """
    directory = Path(pooled_dir) if pooled_dir is not None else get_paths().data_dir / "pooled"
    # An explicit path may point either at data/pooled or straight at data/pooled/study-a.
    candidate = directory if directory.name == study else directory / study
    missing = [n for n in ("trace.jsonl", "outcomes.jsonl") if not (candidate / n).is_file()]
    if missing:
        # `data/` is gitignored, so a fresh clone has the per-set files under results/ but not
        # the pooled ones. Build them rather than making every member read an error and go
        # hunting: pooling is deterministic, takes seconds, and the inputs are committed.
        _pool_from_results(study)
        missing = [n for n in ("trace.jsonl", "outcomes.jsonl") if not (candidate / n).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{study}: missing {', '.join(missing)} under {candidate}, and pooling from "
            "results/ did not produce them. Run `make pool` and read its output -- most "
            "likely a set is missing from results/<study>/set-<n>/. You can also point "
            "SI_DATA_DIR at a data directory that already has data/pooled/<study>/."
        )
    return candidate


def _pool_from_results(study: str) -> None:
    """Build data/pooled/<study>/ from the committed per-set files, if they are there.

    Deliberately quiet on failure: the caller raises a better-worded error with the paths it
    actually looked for. This only tries to remove the most common first-run stumble, which is
    cloning the repo and finding `data/` empty because it is gitignored.
    """
    import subprocess
    import sys

    script = get_paths().repo_root / "scripts" / "pool_collections.py"
    if not script.is_file():
        return
    print(f"data/pooled/{study}/ is empty -- pooling from results/ (one-off, ~5s)...")
    try:
        done = subprocess.run(
            [sys.executable, str(script), "--study", study],
            cwd=get_paths().repo_root,
            capture_output=True,
            text=True,
            timeout=300,
        )
        # Surface the pooler's own report: it names any missing or overlapping set.
        for line in done.stdout.splitlines():
            if line.strip():
                print(f"  {line}")
    except Exception as exc:  # noqa: BLE001 - the caller raises the actionable error
        print(f"  pooling failed: {type(exc).__name__}: {exc}")


def _read_jsonl(path: Path) -> pd.DataFrame:
    """Read one jsonl file. Kept in one place so both studies arrive the same way."""
    return pd.read_json(path, lines=True)


def load_study_a(pooled_dir_path: Path | str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load Study A as one row per branch point, plus the raw trace.

    Study A branched each run at a random step and ran all three arms from that exact state, so
    a branch point has all three potential outcomes observed at once: y_t0 (continue), y_t1
    (reflect), y_t2 (rollback). That makes tau_t1 and tau_t2 *measured* effects for that state,
    not estimates -- which is what the ground truth in this dataset is.

    Args:
        pooled_dir_path: an explicit pooled directory; otherwise resolved via `si.paths`.

    Returns:
        `(branch_points, trace)`.

        `branch_points` has one row per (task_id, branch_step) with: task_id, branch_step,
        y_t0/y_t1/y_t2 (success per arm, float 0/1), tau_t1/tau_t2 (y_tN - y_t0),
        tokens_t0/tokens_t1/tokens_t2, steps_t0/steps_t1/steps_t2, and the three branch ids.
        Sorted by (task_id, branch_step), index reset.

        `trace` is every trace row, unchanged apart from an added integer `branch_step` column
        (null on baseline rows).

    Raises:
        FileNotFoundError: if the pooled files are missing.
    """
    directory = pooled_dir("study-a", pooled_dir_path)
    trace = _read_jsonl(directory / "trace.jsonl")
    outcomes = _read_jsonl(directory / "outcomes.jsonl")

    trace = trace.copy()
    has_branch = trace["branch_id"].notna()
    trace["branch_step"] = pd.Series(pd.NA, index=trace.index, dtype="Int64")
    trace.loc[has_branch, "branch_step"] = (
        trace.loc[has_branch, "branch_id"].map(branch_step_from_id).astype("Int64")
    )

    branches = outcomes[outcomes["branch_id"].notna()].copy()
    branches["branch_step"] = branches["branch_id"].map(branch_step_from_id).astype(int)
    branches["success"] = branches["success"].astype(float)

    wide = branches.pivot_table(
        index=["task_id", "branch_step"],
        columns="arm",
        values=["success", "tokens_used", "steps_used"],
        aggfunc="mean",
    )
    ids = branches.pivot_table(
        index=["task_id", "branch_step"], columns="arm", values="branch_id", aggfunc="first"
    )
    names = {"success": "y_t", "tokens_used": "tokens_t", "steps_used": "steps_t"}
    wide.columns = [f"{names[value]}{arm}" for value, arm in wide.columns]
    ids.columns = [f"branch_id_t{arm}" for arm in ids.columns]

    points = wide.join(ids).reset_index()
    for arm in (1, 2):
        points[f"tau_t{arm}"] = points[f"y_t{arm}"] - points["y_t0"]

    ordered = [
        "task_id",
        "branch_step",
        "y_t0",
        "y_t1",
        "y_t2",
        "tau_t1",
        "tau_t2",
        "tokens_t0",
        "tokens_t1",
        "tokens_t2",
        "steps_t0",
        "steps_t1",
        "steps_t2",
        "branch_id_t0",
        "branch_id_t1",
        "branch_id_t2",
    ]
    present = [c for c in ordered if c in points.columns]
    points = points[present].sort_values(["task_id", "branch_step"]).reset_index(drop=True)
    return points, trace


def baseline_prefix(trace: pd.DataFrame, task_id: str, branch_step: int) -> pd.DataFrame:
    """The rows a supervisor could legitimately have seen at one checkpoint.

    That is the task's baseline run (`branch_id` null) at steps 1..branch_step. Branch rows are
    excluded on purpose: every one of them carries the `arm` that was applied, so including any
    of them leaks the treatment into the covariates.

    Args:
        trace: Study A trace rows.
        task_id: the task.
        branch_step: the step the branch forked after, inclusive.

    Returns:
        The prefix rows, sorted by step.
    """
    rows = trace[
        (trace["task_id"] == task_id) & (trace["branch_id"].isna()) & (trace["step"] <= branch_step)
    ]
    return rows.sort_values("step")


def _repeated_bigrams(actions: list[str]) -> int:
    """How many adjacent action pairs occur more than once (the n=2 repeated n-gram)."""
    if len(actions) < 2:
        return 0
    pairs = pd.Series(list(zip(actions[:-1], actions[1:], strict=True)))
    counts = pairs.value_counts()
    return int((counts > 1).sum())


def _steps_since_progress(progress: np.ndarray) -> int:
    """Steps since `subgoal_progress` last increased; the full length if it never did.

    `subgoal_progress` is non-decreasing within a run in this dataset, but this is written as
    "last increase" rather than "last change" so a future decrease cannot read as progress.
    """
    if len(progress) == 0:
        return 0
    increases = np.flatnonzero(np.diff(progress, prepend=progress[0]) > 0)
    if len(increases) == 0:
        return int(len(progress))
    return int(len(progress) - 1 - increases[-1])


def _features_from_prefix(prefix: pd.DataFrame, branch_step: int, recent_window: int) -> dict:
    """Compute every FEATURE_COLUMNS value from one prefix. See FEATURE_DOCS for each."""
    steps_so_far = len(prefix)
    actions = [str(a) for a in prefix["action"].tolist()]
    proposed_valid = prefix["proposed_valid"].astype(bool).to_numpy()
    progress = prefix["subgoal_progress"].astype(float).to_numpy()
    tokens = (prefix["tokens_in"].fillna(0) + prefix["tokens_out"].fillna(0)).to_numpy()
    obs_len = prefix["observation"].fillna("").astype(str).str.len().to_numpy()

    recent = slice(max(0, steps_so_far - recent_window), steps_so_far)
    recent_actions = actions[recent]
    recent_valid = proposed_valid[recent]
    counts = pd.Series(actions, dtype="object").value_counts()
    recent_counts = pd.Series(recent_actions, dtype="object").value_counts()

    def safe_div(numerator: float, denominator: float) -> float:
        return float(numerator) / float(denominator) if denominator else 0.0

    return {
        "branch_step": int(branch_step),
        "steps_so_far": int(steps_so_far),
        "invalid_rate": safe_div((~proposed_valid).sum(), steps_so_far),
        "invalid_rate_recent": safe_div((~recent_valid).sum(), len(recent_valid)),
        "n_invalid": int((~proposed_valid).sum()),
        "distinct_actions": int(len(counts)),
        "max_repeat": int(counts.max()) if len(counts) else 0,
        "repeat_ratio": 1.0 - safe_div(len(counts), steps_so_far),
        "max_repeat_recent": int(recent_counts.max()) if len(recent_counts) else 0,
        "repeated_bigram": _repeated_bigrams(actions),
        "progress": float(progress[-1]) if steps_so_far else 0.0,
        "steps_since_progress": _steps_since_progress(progress),
        "progress_rate": safe_div(progress[-1] if steps_so_far else 0.0, steps_so_far),
        "tokens_so_far": float(tokens.sum()),
        "tokens_per_step": safe_div(tokens.sum(), steps_so_far),
        "obs_len_mean": safe_div(obs_len.sum(), steps_so_far),
        "obs_len_last": float(obs_len[-1]) if steps_so_far else 0.0,
    }


def build_features(
    trace: pd.DataFrame,
    branch_points: pd.DataFrame,
    recent_window: int = 10,
    with_text: bool = False,
    recent_text_steps: int = 3,
) -> pd.DataFrame:
    """Build the section 6.1 hand-built features for every branch point.

    Every value comes from the pre-branch baseline prefix only -- the task's `-base-` run at
    steps 1..branch_step. Nothing is read from the branch rows, because `arm` is stamped on all
    of them and reading any one would leak the label. The practical form of that guarantee:
    deleting every trace row after a branch point's step does not change that branch point's
    features, which `tests/test_features.py` asserts directly.

    Args:
        trace: Study A trace rows (as returned by `load_study_a`).
        branch_points: the branch-point frame; needs task_id and branch_step.
        recent_window: how many trailing steps the `*_recent` features look at.
        with_text: also return `recent_text`, the last `recent_text_steps` action/observation
            pairs joined -- the input for the section 6.1 sentence embeddings, which this
            module does not compute (see `UNAVAILABLE_FEATURES`).
        recent_text_steps: how many trailing steps `recent_text` covers.

    Returns:
        One row per branch point: task_id, branch_step, then FEATURE_COLUMNS in order, plus
        `recent_text` when `with_text`. Same row order as `branch_points`.

    Raises:
        KeyError: if `branch_points` lacks task_id or branch_step.
        ValueError: if a branch point has no baseline prefix at all, which would otherwise
            become a row of silent zeros.
    """
    for column in ("task_id", "branch_step"):
        if column not in branch_points.columns:
            raise KeyError(f"branch_points needs a {column!r} column")

    baseline = trace[trace["branch_id"].isna()]
    by_task = {task: frame.sort_values("step") for task, frame in baseline.groupby("task_id")}

    rows = []
    for task_id, branch_step in zip(
        branch_points["task_id"], branch_points["branch_step"], strict=True
    ):
        step = int(branch_step)
        task_rows = by_task.get(task_id)
        prefix = (
            task_rows[task_rows["step"] <= step] if task_rows is not None else baseline.iloc[:0]
        )
        if len(prefix) == 0:
            raise ValueError(
                f"no baseline prefix for task {task_id!r} at branch step {step}: the pooled "
                "trace is missing that task's '-base-' run, so its features would be zeros"
            )
        row = {"task_id": task_id, "branch_step": step}
        row.update(_features_from_prefix(prefix, step, recent_window))
        if with_text:
            tail = prefix.tail(recent_text_steps)
            row["recent_text"] = " ".join(
                f"{a} -> {o}"
                for a, o in zip(
                    tail["action"].fillna("").astype(str),
                    tail["observation"].fillna("").astype(str),
                    strict=True,
                )
            )
        rows.append(row)

    columns = ["task_id", *FEATURE_COLUMNS] + (["recent_text"] if with_text else [])
    return pd.DataFrame(rows, columns=columns)


def load_study_b(
    pooled_dir_path: Path | str | None = None,
    recent_window: int = 10,
) -> pd.DataFrame:
    """Load Study B as one row per decision point, with features and the run's outcome.

    Study B randomized interventions throughout full runs, so the unit is a decision point
    inside one run rather than a branch with all arms observed.

    Features are built from the rows **strictly before** the decision point, because Study B
    applies the intervention at step S and the step-S row already reflects it. (Study A's
    prefix includes its branch step, whose intervention lands on the following step. The two
    conventions differ by one row; `branch_step` means "the last step the supervisor saw" in
    both, so a model trained on one applies to the other.)

    The trap here is `rand_prob`, which logs the probability that *continuing* was drawn, so
    P(treat) = 1 - rand_prob. On 81.7% of decision points (10387 of 12706) rand_prob is 1.0:
    the intervention cap, where continuing was certain and treating was impossible. Those rows
    carry no counterfactual information and any IPW or DR weight on them divides by zero. They
    are **flagged, not dropped** -- `treatable` is False -- because dropping them silently
    would also hide them from the descriptive statistics that show when the cap binds. Filter
    on `treatable` before any weighted analysis: that leaves 2319 decision points, 342 treated.

    One more trap, measured: `success` is a *run-level* label repeated on every decision point
    of that run, and the number of decision points is not independent of it. A failing run
    reaches the 100-decision-point cap; a successful one ends after about 28. So the run-level
    success rate is 0.5025 while the mean of this frame's `success` column is 0.221. Group by
    run_id before quoting a success rate.

    Args:
        pooled_dir_path: an explicit pooled directory; otherwise resolved via `si.paths`.
        recent_window: how many trailing steps the `*_recent` features look at.

    Returns:
        One row per decision point: task_id, run_id, step, arm, treated (arm > 0), rand_prob,
        p_treat (1 - rand_prob), treatable (rand_prob < 1.0), success (the run's outcome,
        joined on run_id), tokens_used, steps_used, then FEATURE_COLUMNS. `branch_step` holds
        the decision point's own step, so a model trained on Study A features applies
        unchanged. Sorted by (run_id, step), index reset.

    Raises:
        FileNotFoundError: if the pooled files are missing.
    """
    directory = pooled_dir("study-b", pooled_dir_path)
    trace = _read_jsonl(directory / "trace.jsonl")
    outcomes = _read_jsonl(directory / "outcomes.jsonl")

    points = trace[trace["decision_point"].astype(bool)].copy()
    rows = []
    for run_id, run_rows in trace.sort_values("step").groupby("run_id"):
        run_points = points[points["run_id"] == run_id]
        if len(run_points) == 0:
            continue
        steps = run_rows["step"].to_numpy()
        for step in run_points["step"]:
            # Strictly before the decision point. In Study B the intervention is applied *at*
            # step S, and that row already shows it -- on a treated row `action` can differ
            # from `proposed_action` (arm 2 at step 12 of one run executes "insert passkey into
            # safe" where the model proposed "take latchkey from safe"). Including row S would
            # therefore leak the treatment into the covariates. Study A differs: there `-s14-`
            # means the branch's first new row is step 15, so its prefix *includes* step 14.
            prefix = run_rows[steps < int(step)]
            if len(prefix) == 0:
                continue
            rows.append(
                {
                    "run_id": run_id,
                    "step": int(step),
                    **_features_from_prefix(prefix, int(step), recent_window),
                }
            )
    features = pd.DataFrame(rows, columns=["run_id", "step", *FEATURE_COLUMNS])

    keep = ["task_id", "run_id", "step", "arm", "rand_prob"]
    frame = points[keep].merge(features, on=["run_id", "step"], how="left")
    frame["treated"] = frame["arm"].fillna(0).astype(int) > 0
    frame["p_treat"] = 1.0 - frame["rand_prob"].astype(float)
    frame["treatable"] = frame["rand_prob"].astype(float) < CONTINUE_PROB_CAP

    run_outcomes = outcomes[["run_id", "success", "tokens_used", "steps_used"]].copy()
    run_outcomes["success"] = run_outcomes["success"].astype(float)
    frame = frame.merge(run_outcomes, on="run_id", how="left")

    ordered = [
        "task_id",
        "run_id",
        "step",
        "arm",
        "treated",
        "rand_prob",
        "p_treat",
        "treatable",
        "success",
        "tokens_used",
        "steps_used",
        *FEATURE_COLUMNS,
    ]
    return frame[ordered].sort_values(["run_id", "step"]).reset_index(drop=True)


def task_level_split(df: pd.DataFrame, n_splits: int = 5, seed: int = 0) -> list[tuple]:
    """Cross-validation folds that never split a task across the train/test boundary.

    Why task level, and not row level: two branch points from the same task share the same
    baseline prefix, so their features are built from overlapping rows and are strongly
    correlated. Put one in train and the other in test and the model is scored partly on
    history it already fitted -- the held-out score comes out too high and the member with the
    leakiest split "wins" the leaderboard. Grouping by task_id removes that channel. It also
    matches `models/base.py`, whose `fit` documents `groups` as the task id, so the same column
    serves cross-fitting and clustered standard errors.

    Grouped, not stratified: sklearn has no grouped-and-stratified splitter, and keeping the
    group constraint matters more here than balancing the success rate, which is already near
    0.5. Task order is shuffled with `seed` so the folds do not follow the task naming, and the
    same seed always gives the same folds -- six members must not each be scoring on a
    different split.

    Args:
        df: any frame with a task_id column (branch points, Study B decision points, features).
        n_splits: number of folds; must be at least 2 and at most the number of tasks.
        seed: shuffle seed for the task-to-fold assignment.

    Returns:
        A list of `(train_index, test_index)` numpy arrays of positional indices, as
        sklearn's splitters return, so it drops into `cross_val_score(..., cv=folds)`.

    Raises:
        KeyError: if there is no task_id column.
        ValueError: if `n_splits` is below 2 or above the number of distinct tasks.
    """
    if "task_id" not in df.columns:
        raise KeyError("task_level_split needs a 'task_id' column (see models/base.py: groups)")
    tasks = pd.unique(df["task_id"])
    if n_splits < 2:
        raise ValueError(f"n_splits must be at least 2, got {n_splits}")
    if n_splits > len(tasks):
        raise ValueError(f"n_splits={n_splits} exceeds the {len(tasks)} distinct tasks")

    shuffled = np.asarray(tasks, dtype=object)
    np.random.default_rng(seed).shuffle(shuffled)
    # Round-robin, so folds stay within one task of each other in size.
    fold_of_task = {task: index % n_splits for index, task in enumerate(shuffled)}
    fold = df["task_id"].map(fold_of_task).to_numpy()

    positions = np.arange(len(df))
    return [(positions[fold != k], positions[fold == k]) for k in range(n_splits)]


def feature_report(features: pd.DataFrame) -> pd.DataFrame:
    """A per-feature sanity table: what it measures, and whether it actually varies.

    Worth printing once in every notebook. A constant feature is the failure this dataset
    invites -- `valid_action` is True everywhere, so building the invalid-action rate from it
    yields a column of zeros that trains without error and contributes nothing.

    Args:
        features: the frame from `build_features` or `load_study_b`.

    Returns:
        One row per feature present: feature, n_unique, mean, std, min, max, constant, measures.
    """
    rows = []
    for name in FEATURE_COLUMNS:
        if name not in features.columns:
            continue
        values = pd.to_numeric(features[name], errors="coerce")
        rows.append(
            {
                "feature": name,
                "n_unique": int(values.nunique(dropna=True)),
                "mean": float(values.mean()),
                "std": float(values.std()),
                "min": float(values.min()),
                "max": float(values.max()),
                "constant": bool(values.nunique(dropna=True) <= 1),
                "measures": FEATURE_DOCS[name].split(".")[0],
            }
        )
    return pd.DataFrame(rows)
