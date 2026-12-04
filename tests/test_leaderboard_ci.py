"""H2's decision rule: a ranking lift counts only with an interval that excludes zero.

The results renderer used to count any estimator whose Qini lift was above the constant-effect
baseline as "beating" it. With ~95 discordant branch points, a model that cannot rank lands
above zero about half the time by chance, so RESULTS.md would have reported H2 as supported by
noise. One submitted model was exactly that: lift +0.025 at 0.92 null SDs, counted as a win.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from si.eval.leaderboard import (
    EstimatorEntry,
    lift_beats_baseline,
    slice_lift_ci,
    submit_estimator,
)


def _data(n_groups=200, per=2, seed=0):
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(n_groups), per)
    tau = rng.choice([-1.0, 0.0, 1.0], size=len(g), p=[0.15, 0.7, 0.15])
    return tau, g, rng


def test_a_ranker_that_knows_the_answer_excludes_zero():
    tau, g, rng = _data()
    lift, lo, hi = slice_lift_ci(tau, tau + rng.normal(0, 0.01, len(tau)), g)
    assert lo > 0, f"a near-perfect ranker should clear zero, got [{lo:.3f}, {hi:.3f}]"
    assert lo <= lift <= hi


def test_a_random_ranker_does_not_clear_zero_more_than_chance_allows():
    """Over many independent random rankers, ~2.5% should clear zero by chance -- not ~50%."""
    tau, g, _ = _data()
    cleared = 0
    trials = 40
    for s in range(trials):
        score = np.random.default_rng(1000 + s).normal(size=len(tau))
        _, lo, _ = slice_lift_ci(tau, score, g, n_boot=300, seed=s)
        cleared += lo > 0
    # A bare "lift > 0" rule would pass ~20 of 40. Allow generous slack over the nominal 1.
    assert cleared <= 5, f"{cleared} of {trials} random rankers cleared zero"


def test_the_interval_resamples_groups_not_rows():
    """Rows within a group are duplicates here, so a row bootstrap would be far too narrow."""
    rng = np.random.default_rng(3)
    base_tau = rng.choice([-1.0, 0.0, 1.0], size=100, p=[0.2, 0.6, 0.2])
    base_score = rng.normal(size=100)
    tau, score = np.repeat(base_tau, 8), np.repeat(base_score, 8)
    by_group = slice_lift_ci(tau, score, np.repeat(np.arange(100), 8), n_boot=500)
    by_row = slice_lift_ci(tau, score, np.arange(800), n_boot=500)
    width_group = by_group[2] - by_group[1]
    width_row = by_row[2] - by_row[1]
    assert width_group > 2 * width_row, (
        f"group interval {width_group:.3f} should be much wider than row interval "
        f"{width_row:.3f} when each group is 8 copies of one row"
    )


def test_point_estimate_is_top_slice_mean_minus_overall_mean():
    tau = np.array([1.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0])
    score = np.array([8, 7, 6, 5, 4, 3, 2, 1], dtype=float)
    lift, _, _ = slice_lift_ci(tau, score, np.arange(8), top_frac=0.25, n_boot=50)
    assert lift == pytest.approx(np.mean([1.0, 0.0]) - tau.mean())


def test_deterministic_for_a_seed():
    tau, g, rng = _data()
    score = rng.normal(size=len(tau))
    assert slice_lift_ci(tau, score, g, seed=7) == slice_lift_ci(tau, score, g, seed=7)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"score": [0.1, 0.2]}, "lengths differ"),
        ({"top_frac": 1.0}, "top_frac"),
        ({"score": [0.1, float("nan"), 0.3]}, "NaN"),
    ],
)
def test_bad_input_is_refused(kwargs, match):
    args = {"tau_true": [1.0, 0.0, -1.0], "score": [0.1, 0.2, 0.3], "groups": [0, 1, 2]}
    args.update(kwargs)
    with pytest.raises(ValueError, match=match):
        slice_lift_ci(**args)


@pytest.mark.parametrize(
    "extra, expected",
    [
        ({}, None),
        ({"qini_lift_ci": [0.01, 0.2]}, True),
        ({"qini_lift_ci": [-0.01, 0.2]}, False),
        ({"qini_lift_ci": [None, 0.2]}, None),
    ],
)
def test_lift_beats_baseline(extra, expected):
    assert lift_beats_baseline({"qini": 0.05, "extra": extra}) is expected


def _render(base: Path) -> str:
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("_rr", root / "scripts" / "render_results.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.render(base)


def _entry(person, lift, ci=None):
    return EstimatorEntry(
        person=person,
        study="study-a",
        model=f"m-{person}",
        family="neural",
        n_train=300,
        n_eval=396,
        qini=lift,
        qini_baseline=0.0,
        extra={"qini_lift_ci": ci} if ci else {},
    )


def test_render_does_not_count_a_bare_positive_lift_as_support(tmp_path):
    """The defect: lift +0.025 with no interval was rendered as beating the baseline."""
    submit_estimator(_entry("neural-tarnet", 0.025), base=tmp_path)
    text = _render(tmp_path)
    h2 = text.split("### H2", 1)[1].split("### H3", 1)[0]
    assert "untested" in h2
    assert "cannot be assessed" in h2
    assert "beat the constant-effect baseline" not in h2


def test_render_reports_a_lift_inside_the_noise_as_not_supporting(tmp_path):
    submit_estimator(_entry("neural-tarnet", 0.025, [-0.05, 0.10]), base=tmp_path)
    h2 = _render(tmp_path).split("### H2", 1)[1].split("### H3", 1)[0]
    assert "Does not support H2" in h2
    assert "inside the noise" in h2


def test_render_counts_a_lift_whose_interval_excludes_zero(tmp_path):
    submit_estimator(_entry("a", 0.12, [0.03, 0.21]), base=tmp_path)
    submit_estimator(_entry("b", 0.02, [-0.04, 0.08]), base=tmp_path)
    h2 = _render(tmp_path).split("### H2", 1)[1].split("### H3", 1)[0]
    assert "**1 of 2**" in h2
    assert "weaker evidence" in h2  # multiplicity is named when more than one model is tested


# --- H4: a gap between two policies scored on the same rows needs a PAIRED interval -------


def _policy(person, name, value, se, extra=None):
    from si.eval.leaderboard import PolicyEntry

    return PolicyEntry(
        person=person,
        study="study-b",
        policy=name,
        n_eval=2319,
        dr_value=value,
        dr_se=se,
        mean_tokens=143_800.0,
        intervention_rate=0.15,
        extra=extra or {},
    )


def _h4(base):
    return _render(base).split("## The headline: H4", 1)[1].split("## Policy leaderboard", 1)[0]


def test_h4_uses_the_paired_interval_when_it_matches_the_risk_entry(tmp_path):
    """Pooled SEs of 0.046 each would call a +0.010 gap noise; the paired CI says otherwise."""
    from si.eval.leaderboard import submit_policy

    submit_policy(_policy("s", "risk-threshold", 0.380, 0.046), base=tmp_path)
    submit_policy(
        _policy(
            "o",
            "uplift-greedy",
            0.390,
            0.046,
            {"gap_vs_risk_ci": [0.004, 0.016], "risk_threshold_value": 0.380},
        ),
        base=tmp_path,
    )
    h4 = _h4(tmp_path)
    assert "paired run-bootstrap" in h4
    assert "**supports H4**" in h4


def test_h4_paired_interval_straddling_zero_does_not_support(tmp_path):
    from si.eval.leaderboard import submit_policy

    submit_policy(_policy("s", "risk-threshold", 0.381342, 0.046), base=tmp_path)
    submit_policy(
        _policy(
            "o",
            "uplift-greedy",
            0.379213,
            0.046,
            {"gap_vs_risk_ci": [-0.0066, 0.0019], "risk_threshold_value": 0.381342},
        ),
        base=tmp_path,
    )
    assert "paired interval includes zero" in _h4(tmp_path)


def test_h4_falls_back_and_says_so_when_the_paired_ci_is_for_a_different_risk_value(tmp_path):
    """A gap CI computed against some other risk-threshold value does not apply here."""
    from si.eval.leaderboard import submit_policy

    submit_policy(_policy("s", "risk-threshold", 0.300, 0.046), base=tmp_path)
    submit_policy(
        _policy(
            "o",
            "uplift-greedy",
            0.390,
            0.046,
            {"gap_vs_risk_ci": [0.004, 0.016], "risk_threshold_value": 0.380},
        ),
        base=tmp_path,
    )
    h4 = _h4(tmp_path)
    assert "pooled SE" in h4 and "conservative" in h4


def test_a_constant_score_is_refused_rather_than_given_a_lift():
    """A collapsed model (one value everywhere) got +0.015 from row-order tie-breaking."""
    tau, g, _ = _data()
    with pytest.raises(ValueError, match="constant"):
        slice_lift_ci(tau, np.zeros(len(tau)), g)


def test_rendered_file_contains_no_machine_specific_path():
    """A generated, committed file must be identical on every machine.

    The footer printed the absolute leaderboard path, so the merge-time re-render rewrote it on
    every push (laptop path vs CI runner path) and committed the difference -- a pointless
    commit on every merge, forever. Found by reading what the first automated commit changed.

    Rendered against the REAL repo leaderboard, not a tmp_path: a directory outside the repo
    takes `_relative_to_repo`'s fallback branch and emits only a basename, so a tmp_path
    version of this test passes even with the bug restored. Verified by re-breaking.
    """
    text = _render(None)
    for bad in ("/Users/", "/home/runner", "/private/tmp", str(Path.home())):
        assert bad not in text, f"rendered output leaks a machine path: {bad!r}"
    assert "`results/leaderboard`" in text, "the footer should cite a repo-relative path"


def test_h1_section_matches_an_independent_loader():
    """H1's rescue/harm counts must agree with `load_study_a`, a separately written loader.

    The renderer reads `results/study-a/set-*/outcomes.jsonl` itself and pairs arms by state
    key; the training notebooks read the pooled data through `si.models.features`. Two code
    paths over one dataset are a cross-check only if a test makes them meet: a wrong state key
    or a dropped baseline in either one would change the counts silently.
    """
    pytest.importorskip("pandas")
    from si.models.features import load_study_a

    try:
        bp, _ = load_study_a()
    except Exception as exc:  # pragma: no cover - only without the committed sets
        pytest.skip(f"Study A data not available: {exc}")
    s0, f0 = bp["y_t0"] == 1, bp["y_t0"] == 0
    text = _render(None).split("### H1", 1)[1].split("### H2", 1)[0]
    assert f"{len(bp)} paired branch points" in text
    for arm in ("t1", "t2"):
        resc = int((f0 & (bp[f"y_{arm}"] == 1)).sum())
        harm = int((s0 & (bp[f"y_{arm}"] == 0)).sum())
        assert f"| {resc} (" in text, f"{arm} rescues {resc} not in H1 section"
        assert f"| {harm} (" in text, f"{arm} harms {harm} not in H1 section"
    assert "Awaiting" not in text, "H1 should render from Study A, not wait for a policy row"
