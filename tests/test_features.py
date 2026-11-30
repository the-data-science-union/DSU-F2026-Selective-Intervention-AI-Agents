"""The shared feature module's output has to be *correct*, not merely produced.

Six notebooks import `si.models.features`, so a wrong number here is wrong in six members'
results at once and the leaderboard compares nothing. This project has shipped
structurally-perfect rows with every value wrong before, so these tests assert values and
properties, never "it ran without raising".

The four that matter most, and what each one would catch:

* `test_features_do_not_change_when_post_branch_rows_are_deleted` -- the no-leakage property.
  `arm` is stamped on every row of a branch, so a feature that reads even one branch row leaks
  the treatment label. Deleting everything after the branch step must not move a single value.
* `test_invalid_rate_comes_from_proposed_valid_not_valid_action` -- `valid_action` is True on
  100% of real rows, so an invalid-action rate built from it is a silent constant. These
  fixtures make the two columns disagree, so a feature reading the wrong one is caught.
* `test_branch_step_parsing_round_trips` -- the branch step is not a column; it lives in the
  branch id and is the dataset's strongest covariate.
* `test_folds_never_split_a_task` -- two branch points from one task share a baseline prefix,
  so splitting them across folds leaks history into the held-out score.

The fixtures are small hand-built frames with values chosen so every expected number can be
computed by hand in the assertion, rather than read back from the code under test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from si.models.features import (
    FEATURE_COLUMNS,
    FEATURE_DOCS,
    UNAVAILABLE_FEATURES,
    baseline_prefix,
    branch_step_from_id,
    build_features,
    feature_report,
    load_study_a,
    load_study_b,
    pooled_dir,
    task_level_split,
)

# --- fixtures -----------------------------------------------------------------------------


def _trace_row(**kwargs):
    """One trace row with the real schema's columns, defaults chosen to be unremarkable."""
    row = {
        "task_id": "t/a",
        "run_id": "t-a-base-0",
        "branch_id": None,
        "study": "study-a",
        "step": 1,
        "decision_point": False,
        "arm": 0,
        "rand_prob": None,
        "seed": 0,
        "action": "look",
        "observation": "x" * 10,
        # Mirrors the real data: the harness substitutes an admissible command, so
        # valid_action is True even where the model's proposal was refused.
        "valid_action": True,
        "proposed_action": "look",
        "proposed_valid": True,
        "subgoal_progress": 0.0,
        "tokens_in": 100,
        "tokens_out": 10,
    }
    row.update(kwargs)
    return row


@pytest.fixture
def toy_trace():
    """A six-step baseline prefix plus post-branch rows, with hand-checkable values.

    Baseline steps 1..6, branch at step 4. Steps 1..4 (the prefix):
        step 1: action "look",     proposed_valid True,  progress 0
        step 2: action "go north", proposed_valid False, progress 0
        step 3: action "look",     proposed_valid True,  progress 1   <- progress increases
        step 4: action "look",     proposed_valid True,  progress 1

    So over the prefix: 4 steps, 1 refused proposal (rate 0.25), 2 distinct actions,
    max_repeat 3 ("look"), steps_since_progress 1, tokens 4 * 110 = 440.

    Steps 5..6 are deliberately extreme (all refused, a brand-new action) so that any feature
    which reads past the branch step must change visibly.
    """
    rows = [
        _trace_row(step=1, action="look", proposed_valid=True, subgoal_progress=0.0),
        _trace_row(step=2, action="go north", proposed_valid=False, subgoal_progress=0.0),
        _trace_row(step=3, action="look", proposed_valid=True, subgoal_progress=1.0),
        _trace_row(step=4, action="look", proposed_valid=True, subgoal_progress=1.0),
        _trace_row(step=5, action="zzz", proposed_valid=False, subgoal_progress=1.0),
        _trace_row(step=6, action="zzz", proposed_valid=False, subgoal_progress=2.0),
    ]
    # Branch rows for the step-4 branch point, one per arm. Every one carries `arm`, which is
    # exactly why no feature may read them.
    for arm, name in ((0, "T0_CONTINUE"), (1, "T1_REFLECT"), (2, "T2_ROLLBACK")):
        branch_id = f"t-a-s4-{name}-0"
        for step in (5, 6, 7):
            rows.append(
                _trace_row(
                    step=step,
                    run_id=branch_id,
                    branch_id=branch_id,
                    arm=arm,
                    action="branch action",
                    proposed_valid=False,
                    subgoal_progress=2.0,
                    tokens_in=9999,
                    tokens_out=9999,
                    decision_point=(step == 5),
                )
            )
    return pd.DataFrame(rows)


@pytest.fixture
def toy_points():
    return pd.DataFrame({"task_id": ["t/a"], "branch_step": [4]})


# The real data is 170k + 38k rows. Loading it once per session keeps this file quick; the
# loaders are pure, so sharing the frames between tests is safe as long as no test mutates
# them in place (none does -- every transformation here returns a new frame).
_CACHE: dict = {}


def _study_a():
    if "a" not in _CACHE:
        _CACHE["a"] = load_study_a()
    points, trace = _CACHE["a"]
    return points, trace


def _study_b():
    if "b" not in _CACHE:
        _CACHE["b"] = load_study_b()
    return _CACHE["b"]


def _real_features():
    if "ax" not in _CACHE:
        points, trace = _study_a()
        _CACHE["ax"] = build_features(trace, points)
    return _CACHE["ax"]


# --- the no-leakage property --------------------------------------------------------------


def test_features_do_not_change_when_post_branch_rows_are_deleted(toy_trace, toy_points):
    """The property that makes the whole dataset usable.

    A feature built at branch step S must be a function of steps 1..S only. If it is, deleting
    every row after S changes nothing. If it is not, the model is being trained on the
    treatment it is supposed to be predicting the effect of, and nothing raises.

    The truncation here deletes *everything* past step S -- the later baseline rows and all the
    branch rows. An earlier version of this test kept the branch rows on both sides of the
    comparison, which made it pass against a build_features that read the whole trace: the two
    calls then saw identical input. Deleting the rows outright is what actually pins the
    property.
    """
    full = build_features(toy_trace, toy_points)
    truncated = build_features(toy_trace[toy_trace["step"] <= 4], toy_points)
    pd.testing.assert_frame_equal(full, truncated)


def test_features_do_not_change_when_branch_rows_are_deleted(toy_trace, toy_points):
    """Stronger: the branch rows may not be read at all, not even the arm-0 ones.

    Dropping every branch row leaves the features identical. The toy branch rows carry
    tokens_in=9999 and proposed_valid=False, so a feature that touched them would move a lot.
    """
    baseline_only = toy_trace[toy_trace["branch_id"].isna()].reset_index(drop=True)
    pd.testing.assert_frame_equal(
        build_features(toy_trace, toy_points),
        build_features(baseline_only, toy_points),
    )


def test_no_leakage_holds_on_the_real_data_branch_by_branch():
    """The same property on the collected trace, where the toy fixture cannot speak for it.

    For a sample of real branch points, rebuild the features from a trace truncated at that
    branch's step. Every value must be identical to the one built from the full 170k-row trace.
    Any feature that reaches past the branch step -- or into the branch rows, which all carry
    `arm` -- moves here.
    """
    points, trace = _study_a()
    full = _real_features()
    sample = points.sample(n=12, random_state=0)
    for position, (_, point) in enumerate(sample.iterrows()):
        step = int(point["branch_step"])
        one = pd.DataFrame([{"task_id": point["task_id"], "branch_step": step}])
        truncated = build_features(trace[trace["step"] <= step], one)
        expected = full.loc[
            (full["task_id"] == point["task_id"]) & (full["branch_step"] == step)
        ].reset_index(drop=True)
        pd.testing.assert_frame_equal(truncated, expected, check_dtype=False)
        assert position < len(sample)


def test_features_are_identical_across_the_three_arms_of_one_branch_point(toy_trace):
    """All three arms share one pre-branch state, so all three must get the same covariates.

    If they differ, the arm has reached the features and a model could recover the treatment
    from X alone.
    """
    points = pd.DataFrame({"task_id": ["t/a"] * 3, "branch_step": [4, 4, 4]})
    built = build_features(toy_trace, points)
    assert built["task_id"].nunique() == 1
    for column in FEATURE_COLUMNS:
        assert built[column].nunique() == 1, f"{column} differs across arms of one branch point"


# --- the hand-computed values -------------------------------------------------------------


def test_every_feature_matches_the_hand_computed_value(toy_trace, toy_points):
    """Each number checked against the fixture's docstring arithmetic, not against the code."""
    row = build_features(toy_trace, toy_points).iloc[0]
    assert row["branch_step"] == 4
    assert row["steps_so_far"] == 4
    assert row["invalid_rate"] == pytest.approx(0.25)  # 1 refused proposal of 4 steps
    assert row["n_invalid"] == 1
    assert row["distinct_actions"] == 2  # "look", "go north"
    assert row["max_repeat"] == 3  # "look" at steps 1, 3, 4
    assert row["repeat_ratio"] == pytest.approx(1 - 2 / 4)
    assert row["progress"] == pytest.approx(1.0)
    assert row["steps_since_progress"] == 1  # increased at step 3, prefix ends at step 4
    assert row["progress_rate"] == pytest.approx(0.25)
    assert row["tokens_so_far"] == pytest.approx(440.0)  # 4 steps * (100 + 10)
    assert row["tokens_per_step"] == pytest.approx(110.0)
    assert row["obs_len_mean"] == pytest.approx(10.0)
    assert row["obs_len_last"] == pytest.approx(10.0)


def test_invalid_rate_comes_from_proposed_valid_not_valid_action(toy_trace, toy_points):
    """`valid_action` is True on 100% of real rows; building the rate from it yields zeros.

    Here the two columns disagree: step 2 has valid_action True and proposed_valid False. The
    expected rate is therefore 0.25 and *not* 0.0, so reading the wrong column fails.
    """
    built = build_features(toy_trace, toy_points)
    assert built["invalid_rate"].iloc[0] == pytest.approx(0.25)
    assert built["invalid_rate"].iloc[0] > 0.0, "invalid_rate collapsed to the valid_action zero"

    # And make it unmissable: flip valid_action everywhere. Nothing may move.
    flipped = toy_trace.copy()
    flipped["valid_action"] = False
    pd.testing.assert_frame_equal(built, build_features(flipped, toy_points))


def test_invalid_rate_is_not_constant_on_the_real_data():
    """The failure this dataset invites: a feature that is the same number on every row."""
    built = _real_features()
    rates = built["invalid_rate"]
    assert rates.nunique() > 50, f"invalid_rate took only {rates.nunique()} values"
    assert 0.0 < rates.mean() < 0.5
    # The real proposed_valid is False on about 9.5% of rows; prefix means should sit near that.
    assert rates.mean() == pytest.approx(0.08, abs=0.04)
    report = feature_report(built)
    constant = report.loc[report["constant"], "feature"].tolist()
    assert constant == [], f"constant features on real data: {constant}"


def test_steps_since_progress_counts_from_the_last_increase():
    """The plan's 'steps since last progress'; the most direct stall signal, so checked alone."""
    rows = [
        _trace_row(step=1, subgoal_progress=0.0),
        _trace_row(step=2, subgoal_progress=1.0),  # increase here
        _trace_row(step=3, subgoal_progress=1.0),
        _trace_row(step=4, subgoal_progress=1.0),
        _trace_row(step=5, subgoal_progress=1.0),
    ]
    trace = pd.DataFrame(rows)
    built = build_features(trace, pd.DataFrame({"task_id": ["t/a"], "branch_step": [5]}))
    assert built["steps_since_progress"].iloc[0] == 3  # steps 3, 4, 5

    # Never progressed at all: the whole prefix length, not zero.
    flat = pd.DataFrame([_trace_row(step=s, subgoal_progress=0.0) for s in range(1, 6)])
    built_flat = build_features(flat, pd.DataFrame({"task_id": ["t/a"], "branch_step": [5]}))
    assert built_flat["steps_since_progress"].iloc[0] == 5


def test_repeated_bigram_counts_oscillation_that_max_repeat_misses():
    """north/south/north/south has no dominant single action but is a clear two-step loop."""
    actions = ["go north", "go south", "go north", "go south"]
    trace = pd.DataFrame([_trace_row(step=i + 1, action=a) for i, a in enumerate(actions)])
    built = build_features(trace, pd.DataFrame({"task_id": ["t/a"], "branch_step": [4]}))
    assert built["max_repeat"].iloc[0] == 2
    assert built["repeated_bigram"].iloc[0] == 1  # ("go north", "go south") occurs twice


def test_recent_features_use_only_the_trailing_window():
    """An agent that floundered early and recovered must not look like one failing now."""
    rows = [_trace_row(step=s, proposed_valid=False) for s in range(1, 11)]
    rows += [_trace_row(step=s, proposed_valid=True) for s in range(11, 21)]
    trace = pd.DataFrame(rows)
    built = build_features(
        trace, pd.DataFrame({"task_id": ["t/a"], "branch_step": [20]}), recent_window=10
    )
    assert built["invalid_rate"].iloc[0] == pytest.approx(0.5)  # 10 of 20 overall
    assert built["invalid_rate_recent"].iloc[0] == pytest.approx(0.0)  # none in the last 10


# --- branch step parsing ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("branch_id", "expected"),
    [
        ("medium-task_2000-s14-T1_REFLECT-0", 14),
        ("medium-task_2000-s1-T0_CONTINUE-0", 1),
        ("medium-task_2345-s298-T2_ROLLBACK-2", 298),
        ("easy-task_7-s100-T1_REFLECT-11", 100),
    ],
)
def test_branch_step_parsing(branch_id, expected):
    assert branch_step_from_id(branch_id) == expected


def test_branch_step_parsing_round_trips():
    """Every real branch id parses, and rebuilding the id from the parsed step reproduces it."""
    _, trace = _study_a()
    ids = trace.loc[trace["branch_id"].notna(), "branch_id"].unique()
    assert len(ids) == 1188
    for branch_id in ids:
        step = branch_step_from_id(branch_id)
        assert f"-s{step}-" in branch_id
        assert step >= 1


def test_branch_step_matches_the_branch_s_first_row():
    """`-s14-` means the branch's own first row is step 15, so the prefix ends at 14.

    Off by one here and every feature is built from the wrong prefix, with no error anywhere.
    """
    _, trace = _study_a()
    branch_rows = trace[trace["branch_id"].notna()]
    first = branch_rows.groupby("branch_id").agg(
        first_step=("step", "min"), branch_step=("branch_step", "first")
    )
    assert (first["first_step"] == first["branch_step"] + 1).all()


def test_an_unparseable_branch_id_raises_rather_than_guessing():
    """A silent fallback would drop the dataset's strongest covariate."""
    with pytest.raises(ValueError, match="no branch step"):
        branch_step_from_id("medium-task_2000-T1_REFLECT-0")


def test_baseline_prefix_excludes_branch_rows_and_later_steps(toy_trace):
    prefix = baseline_prefix(toy_trace, "t/a", 4)
    assert prefix["step"].tolist() == [1, 2, 3, 4]
    assert prefix["branch_id"].isna().all()


# --- Study A branch points ----------------------------------------------------------------


def test_load_study_a_shapes_and_arms():
    """The collected design: 396 branch points, each with all three arms, over 199 tasks."""
    points, trace = _study_a()
    assert len(points) == 396
    assert points["task_id"].nunique() == 199
    assert len(trace) == 170311
    assert not points[["task_id", "branch_step"]].duplicated().any()
    for column in ("y_t0", "y_t1", "y_t2", "tau_t1", "tau_t2"):
        assert points[column].notna().all(), f"{column} has gaps"


def test_tau_is_the_difference_of_the_observed_arms():
    """tau is measured here, not estimated -- all three arms ran from the same state."""
    points, _ = _study_a()
    assert (points["tau_t1"] == points["y_t1"] - points["y_t0"]).all()
    assert (points["tau_t2"] == points["y_t2"] - points["y_t0"]).all()
    assert set(points["tau_t1"].unique()) <= {-1.0, 0.0, 1.0}


def test_outcomes_are_joined_to_the_right_arm():
    """A pivot that mixed the arms up would still produce a full, plausible frame.

    So check one branch point against the raw outcome rows it came from.
    """
    points, _ = _study_a()
    raw = pd.read_json(pooled_dir("study-a") / "outcomes.jsonl", lines=True)
    row = points.iloc[0]
    for arm in (0, 1, 2):
        match = raw[raw["branch_id"] == row[f"branch_id_t{arm}"]]
        assert len(match) == 1
        assert match["arm"].iloc[0] == arm
        assert row[f"y_t{arm}"] == float(match["success"].iloc[0])
        assert row[f"tokens_t{arm}"] == float(match["tokens_used"].iloc[0])


def test_branch_step_recovers_the_known_success_gradient():
    """Branch step is the dominant covariate: ~79% success early, ~5% late.

    This is the measured shape of the data. If it flattens, the step was parsed or joined
    wrongly -- which a model would absorb as noise rather than report as a bug.
    """
    points, _ = _study_a()
    early = points.loc[points["branch_step"] <= 50, "y_t0"].mean()
    late = points.loc[points["branch_step"] > 200, "y_t0"].mean()
    assert early > 0.7, f"early success {early:.3f}"
    assert late < 0.15, f"late success {late:.3f}"
    assert early - late > 0.5


def test_build_features_on_real_data_covers_every_branch_point():
    points, _ = _study_a()
    built = _real_features()
    assert len(built) == len(points)
    assert list(built.columns) == ["task_id", *FEATURE_COLUMNS]
    assert built.notna().all().all()
    # Row order is preserved, so X and y line up when a notebook concatenates them.
    assert built["task_id"].tolist() == points["task_id"].tolist()
    assert built["branch_step"].tolist() == points["branch_step"].tolist()


def test_build_features_refuses_a_branch_point_with_no_prefix(toy_trace):
    """Otherwise the row becomes zeros, which trains fine and means nothing."""
    with pytest.raises(ValueError, match="no baseline prefix"):
        build_features(toy_trace, pd.DataFrame({"task_id": ["t/missing"], "branch_step": [4]}))


def test_build_features_requires_the_join_columns(toy_trace):
    with pytest.raises(KeyError):
        build_features(toy_trace, pd.DataFrame({"task_id": ["t/a"]}))


# --- Study B ------------------------------------------------------------------------------


def test_study_b_flags_the_cap_rows_instead_of_dropping_them():
    """81.7% of decision points sit at the cap, where continuing was certain.

    They carry no counterfactual information and any IPW/DR weight on them divides by zero, so
    they must be *flagged* -- still present for descriptive work, excluded by `treatable`.
    """
    frame = _study_b()
    assert len(frame) == 12706, "cap rows were dropped instead of flagged"
    assert (~frame["treatable"]).sum() == 10387
    assert frame["treatable"].sum() == 2319
    assert (frame["treatable"] & frame["treated"]).sum() == 342
    # No treated row at the cap: treating there was impossible by construction.
    assert not (frame["treated"] & ~frame["treatable"]).any()


def test_study_b_p_treat_is_one_minus_the_logged_continue_probability():
    """`rand_prob` logs P(continue). Reading it as P(treat) inverts every analysis weight."""
    frame = _study_b()
    assert np.allclose(frame["p_treat"], 1.0 - frame["rand_prob"])
    # The treated rows are the ones where continuing was unlikely, not likely.
    treated_prob = frame.loc[frame["treated"], "rand_prob"].unique()
    assert treated_prob.tolist() == [0.075]
    assert frame.loc[frame["treated"], "p_treat"].iloc[0] == pytest.approx(0.925)
    # Weights are finite exactly on the treatable rows.
    assert np.isfinite(1.0 / frame.loc[frame["treatable"], "p_treat"]).all()
    assert (frame.loc[~frame["treatable"], "p_treat"] == 0.0).all()


def test_study_b_features_exclude_the_decision_point_row():
    """Study B applies the intervention *at* step S, and row S already shows it.

    On a treated row, `action` can differ from `proposed_action`, so including row S would leak
    the treatment. Features must come from steps strictly before S.
    """
    frame = _study_b()
    assert (frame["steps_so_far"] == frame["step"] - 1).all()
    assert frame["steps_so_far"].min() >= 1


def test_study_b_success_is_the_run_outcome_not_the_step():
    """Success is a run-level label joined onto every decision point of that run."""
    frame = _study_b()
    assert frame["success"].notna().all()
    assert set(frame["success"].unique()) <= {0.0, 1.0}
    assert frame.groupby("run_id")["success"].nunique().max() == 1
    raw = pd.read_json(pooled_dir("study-b") / "outcomes.jsonl", lines=True)
    expected = dict(zip(raw["run_id"], raw["success"].astype(float), strict=True))
    one = frame.iloc[0]
    assert one["success"] == expected[one["run_id"]]

    # The run-level rate is 0.5025. Averaging `success` over decision-point *rows* instead
    # gives 0.221, because a failing run reaches the 100-decision-point cap while a successful
    # one ends after ~28. Both numbers are correct for different questions, and a member who
    # reports the row mean as "Study B's success rate" is off by half. Hence both assertions.
    assert frame.groupby("run_id")["success"].first().mean() == pytest.approx(0.5025, abs=0.01)
    assert frame["success"].mean() == pytest.approx(0.221, abs=0.01)
    assert frame["success"].mean() < frame.groupby("run_id")["success"].first().mean()


def test_study_b_has_the_same_feature_columns_as_study_a():
    """A supervisor trained on A must apply to B unchanged, or the comparison is impossible."""
    frame = _study_b()
    for column in FEATURE_COLUMNS:
        assert column in frame.columns
    assert frame[list(FEATURE_COLUMNS)].notna().all().all()


# --- folds --------------------------------------------------------------------------------


def test_folds_never_split_a_task():
    """Two branch points from one task share a baseline prefix, so a row-level split leaks."""
    points, _ = _study_a()
    folds = task_level_split(points, n_splits=5, seed=0)
    assert len(folds) == 5
    for train_index, test_index in folds:
        train_tasks = set(points["task_id"].iloc[train_index])
        test_tasks = set(points["task_id"].iloc[test_index])
        assert not (train_tasks & test_tasks), sorted(train_tasks & test_tasks)[:3]


def test_folds_cover_every_row_exactly_once():
    points, _ = _study_a()
    folds = task_level_split(points, n_splits=5, seed=0)
    test_rows = np.concatenate([test for _, test in folds])
    assert sorted(test_rows) == list(range(len(points)))
    for train_index, test_index in folds:
        assert len(train_index) + len(test_index) == len(points)
        assert not set(train_index) & set(test_index)


def test_folds_are_balanced_and_nonempty():
    points, _ = _study_a()
    sizes = [len(test) for _, test in task_level_split(points, n_splits=5, seed=0)]
    assert min(sizes) > 0
    # Round-robin over tasks: fold sizes stay within a sane band of each other.
    assert max(sizes) < 2 * min(sizes)


def test_folds_are_reproducible_and_seed_dependent():
    """Six members must score on the same split; a different seed must give a different one."""
    points, _ = _study_a()
    a = task_level_split(points, n_splits=5, seed=0)
    b = task_level_split(points, n_splits=5, seed=0)
    c = task_level_split(points, n_splits=5, seed=1)
    for (_, test_a), (_, test_b) in zip(a, b, strict=True):
        assert np.array_equal(test_a, test_b)
    assert not all(
        np.array_equal(test_a, test_c) for (_, test_a), (_, test_c) in zip(a, c, strict=True)
    )


def test_folds_work_on_study_b_rows_too():
    """Study B has many decision points per run and per task; same grouping requirement."""
    frame = _study_b()
    for train_index, test_index in task_level_split(frame, n_splits=5, seed=0):
        train_tasks = set(frame["task_id"].iloc[train_index])
        test_tasks = set(frame["task_id"].iloc[test_index])
        assert not (train_tasks & test_tasks)


def test_split_rejects_impossible_fold_counts():
    frame = pd.DataFrame({"task_id": ["a", "a", "b"]})
    with pytest.raises(ValueError):
        task_level_split(frame, n_splits=1)
    with pytest.raises(ValueError):
        task_level_split(frame, n_splits=3)  # only 2 distinct tasks
    with pytest.raises(KeyError):
        task_level_split(pd.DataFrame({"x": [1]}), n_splits=2)


# --- documentation and honesty ------------------------------------------------------------


def test_every_feature_is_documented():
    """Six members read these docstrings instead of re-deriving the features."""
    assert set(FEATURE_DOCS) == set(FEATURE_COLUMNS)
    for name, text in FEATURE_DOCS.items():
        assert len(text) > 40, name


def test_the_uncomputable_section_6_1_features_are_named_not_faked():
    """Section 6.1 asks for plan changes and sentence embeddings.

    The trace has no plan column, and embeddings need a model download this module refuses to
    make. Both are declared rather than silently approximated.
    """
    assert set(UNAVAILABLE_FEATURES) == {"plan_changes", "step_embeddings"}
    assert "plan_changes" not in FEATURE_COLUMNS
    for reason in UNAVAILABLE_FEATURES.values():
        assert len(reason) > 80


def test_pooled_dir_resolves_independently_of_the_working_directory(monkeypatch, tmp_path):
    """Notebooks run from the repo root, from pods/*/training/, and from /content on Colab."""
    found = pooled_dir("study-a")
    monkeypatch.chdir(tmp_path)
    assert pooled_dir("study-a") == found

    # And SI_DATA_DIR relocates it, which is how Colab points at Drive.
    (tmp_path / "pooled" / "study-a").mkdir(parents=True)
    for name in ("trace.jsonl", "outcomes.jsonl"):
        (tmp_path / "pooled" / "study-a" / name).write_text("")
    monkeypatch.setenv("SI_DATA_DIR", str(tmp_path))
    assert pooled_dir("study-a") == (tmp_path / "pooled" / "study-a").resolve()


def test_a_missing_pooled_directory_says_what_is_missing(monkeypatch, tmp_path):
    monkeypatch.setenv("SI_DATA_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="trace.jsonl"):
        pooled_dir("study-a")


def test_the_module_imports_without_the_heavy_libraries():
    """It is imported by six notebooks, so it may not depend on torch/lightgbm/econml."""
    import si.models.features as module

    source = module.__file__
    assert source is not None
    text = open(source).read()
    for library in ("import torch", "import lightgbm", "import econml", "sentence_transformers"):
        assert library not in text, f"features.py must not import {library}"
