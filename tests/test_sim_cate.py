"""The simulated dataset must have the schema and the effect signs the project expects.

If these fail, every estimator scored against `sim-cate` is being scored against the wrong
truth, so this test guards the whole modelling pipeline.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

pytest.importorskip("pandas")
from make_sim_cate import ARMS, FEATURE_COLUMNS, simulate  # noqa: E402

# Small but not tiny: big enough for the sign checks to be stable.
N_TASKS = 300


@pytest.fixture(scope="module")
def df():
    return simulate(n_tasks=N_TASKS, seed=0)


def test_shape_and_arms(df):
    assert len(df) == N_TASKS * 2 * len(ARMS)
    assert sorted(df.arm.unique()) == list(ARMS)
    assert df.task_id.nunique() == N_TASKS


def test_outcome_and_feature_columns_present(df):
    # Outcome-table fields from si.data.schema that apply to simulated rows.
    for column in ("task_id", "run_id", "branch_id", "arm", "seed", "success", "steps_used"):
        assert column in df.columns, column
    for column in FEATURE_COLUMNS:
        assert column in df.columns, column
    for column in ("true_tau_t1", "true_tau_t2", "true_p_t0", "true_p_t1", "true_p_t2"):
        assert column in df.columns, column


def test_randomization_probabilities_are_known_and_valid(df):
    assert df.rand_prob.between(0, 1).all()
    assert df.groupby("arm").rand_prob.nunique().eq(1).all()
    assert df.rand_prob.sum() == pytest.approx(len(df) / len(ARMS) * 1.0, rel=0.01)


def test_true_effects_match_the_stored_probabilities(df):
    assert (df.true_tau_t1 - (df.true_p_t1 - df.true_p_t0)).abs().max() < 1e-9
    assert (df.true_tau_t2 - (df.true_p_t2 - df.true_p_t0)).abs().max() < 1e-9


def test_baseline_success_is_in_the_useful_window(df):
    # Room both to rescue and to harm, as the study design requires.
    assert 0.40 <= df.true_p_t0.mean() <= 0.70


def test_intended_effect_signs(df):
    """The three patterns the generator encodes, which estimators must recover."""
    stalled = df.steps_since_progress >= 3
    progressing = (df.steps_since_progress <= 1) & (df.repeated_actions == 0)
    early = df.step == df.groupby("task_id")["step"].transform("min")

    # Rollback helps after a long stall: there is something to undo.
    assert df.loc[stalled, "true_tau_t2"].mean() > 0.05
    # Reflect helps a little early in a run.
    assert df.loc[early, "true_tau_t1"].mean() > 0
    # Both hurt a run making steady progress: the sleeping dogs.
    assert df.loc[progressing, "true_tau_t1"].mean() < 0
    assert df.loc[progressing, "true_tau_t2"].mean() < 0


def test_effects_are_heterogeneous(df):
    # A constant-effect baseline must be beatable, or H2 is untestable.
    assert df.true_tau_t2.std() > 0.05


def test_reproducible(df):
    again = simulate(n_tasks=N_TASKS, seed=0)
    assert again.true_tau_t2.tolist() == df.true_tau_t2.tolist()
    assert simulate(n_tasks=N_TASKS, seed=1).true_tau_t2.tolist() != df.true_tau_t2.tolist()
