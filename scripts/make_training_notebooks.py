"""Generate the six supervisor-training notebooks, one per member.

Run `make notebooks-training`. Edit THIS file, never the `.ipynb` output: six
hand-maintained copies drift, and the pod's whole comparison depends on the notebooks being
identical apart from the model section. The collection notebooks were generated the same way
for the same reason.

**What the members are building.** From `docs/plan/club-project.md` section 3: the supervisor is
not another agent and not an LLM -- it is a small, fast ML model that reads the agent's trace
at a checkpoint and decides continue vs step in. The pipeline is two stages: estimate the
BENEFIT of intervening (tau, not failure risk), then turn estimates into a policy.

**The split.** All six train on the SAME pooled data. Splitting 396 branch points three ways
would leave ~130 each and nobody could fit anything, so members differ by MODEL, not by data,
and land on one shared leaderboard (infrastructure plan section 3.5). That comparison is P3's
mini-study question: does the neural model beat the gradient-boosted learners?

| Study | Slot | Model |
|---|---|---|
| A | risk-baseline | LightGBM risk baseline (the common approach, to beat) |
| A | meta-learners | EconML meta-learners (T/X-learner, DR-learner) |
| A | neural-tarnet | PyTorch TARNet (neural multi-head) |
| B | excursion | Excursion effects (statsmodels, IPW-weighted) |
| B | ope | IPW / DR off-policy evaluation |
| B | policy-qini | Policy comparison + Qini |
"""

from __future__ import annotations

import ast
import hashlib
import json
import sys
from pathlib import Path

NBFORMAT = 4
NBFORMAT_MINOR = 5

# (study, person, slug, title, family)
ASSIGNMENTS = [
    ("study-a", "risk-baseline", "risk_baseline", "Risk baseline (LightGBM)", "risk"),
    ("study-a", "meta-learners", "meta_learners", "Meta-learners (EconML)", "meta-learner"),
    ("study-a", "neural-tarnet", "neural_tarnet", "Neural multi-head (PyTorch TARNet)", "neural"),
    ("study-b", "excursion", "excursion", "Excursion effects (statsmodels)", "excursion"),
    ("study-b", "ope", "ope", "Off-policy evaluation (IPW / DR)", "ope"),
    ("study-b", "policy-qini", "policy_qini", "Policy comparison and Qini", "policy"),
]


def _cell_id(kind: str, n: int) -> str:
    return hashlib.sha1(f"{kind}-{n}".encode()).hexdigest()[:8]


def _source_lines(text: str) -> list[str]:
    """Split cell text the way the notebook format requires.

    `source` is a list of lines that are CONCATENATED, not joined -- so every line except the
    last has to keep its own trailing newline. `text.split("\\n")` drops them, and the result
    looks right in the JSON while Jupyter silently runs the whole cell as one line:

        from si.models.features import (    load_study_a, build_features,    ...

    which is a SyntaxError on the member's very first code cell. `nbformat.validate` passes it
    (a list of strings is a valid `source`), and a checker that joins with "\\n" itself passes
    it too -- which is how it shipped. The only check that catches it is reading the file back
    through nbformat and parsing the reconstructed string, which is what
    `tests/test_training_notebooks.py` now does.

    `splitlines(keepends=True)` is what scripts/make_collection_notebooks.py already used.
    """
    return text.strip("\n").splitlines(keepends=True)


def md(text: str, n: int = 0) -> dict:
    return {
        "cell_type": "markdown",
        "id": _cell_id("md", n),
        "metadata": {},
        "source": _source_lines(text),
    }


def code(text: str, n: int = 0) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": _cell_id("code", n),
        "metadata": {},
        "outputs": [],
        "source": _source_lines(text),
    }


# --------------------------------------------------------------------------------------------
# Shared sections. Every notebook gets these, byte-identical, so results are comparable.
# --------------------------------------------------------------------------------------------


def header(study: str, person: str, title: str) -> list[dict]:
    other = "A" if study == "study-a" else "B"
    return [
        md(f"""
# Study {other} — supervisor training — {title}

**You are:** `{person}` · **Study:** `{study}` · **Model:** {title}

## What you are building

The **supervisor** is not another agent and not an LLM. It is a small, fast model that reads
the agent's trace at a checkpoint and makes one decision: let the agent continue, or step in
(and how). Your code does the stepping in; the model only decides.

The key idea, and the reason this project exists:

| | Succeeds if left alone | Fails if left alone |
|---|---|---|
| **Succeeds if we intervene** | *Sure thing* — wasted compute | **Saveable — intervene** |
| **Fails if we intervene** | **Sleeping dog — do not touch** | *Lost cause* — wasted compute |

A supervisor that predicts **failure** cannot tell *saveable* from *lost cause*, and it
disturbs *sleeping dogs*. We are building one that predicts the **benefit of intervening**:

$$\\tau(s) = P(\\text{{success}} \\mid \\text{{intervene}}) -
P(\\text{{success}} \\mid \\text{{continue}})$$

That is what the collected data measures. In Study A we cloned each run at a checkpoint and
played all three arms from a byte-identical state, so both sides of that subtraction are
observed — which never happens in the real world.

## How this notebook works

Like the collection notebooks: run the cells in order. Each `TODO` is yours to fill, and the
cell right after it **checks your answer** and explains what went wrong if it fails. At the
end you submit one row to the shared leaderboard and answer a few questions.

**All six members train on the same data.** You differ by *model*, not by data — 396 branch
points split three ways would be too thin to fit anything. Your result lands on a leaderboard
next to everyone else's, which is how we answer "which estimator can we trust?"
"""),
        md("""
## Setup

Three cells: find the repo, make `import si` work, load the data. They are the same in every
notebook and need no edits.
"""),
        code("""
# Step 1 of 3: find the repo, wherever this notebook is being run from.
import os, sys, pathlib, subprocess

IN_COLAB = "google.colab" in sys.modules
REPO = "DSU-F2026-Selective-Intervention-AI-Agents"

if IN_COLAB:
    from google.colab import userdata
    # The repo is private, so Colab needs a GitHub token to clone it. Without this guard a
    # missing secret raises Colab's own SecretNotFoundError, which never mentions GH_TOKEN.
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
            "Then run this cell again."
        )
    root = pathlib.Path("/content") / REPO
    if not root.exists():
        url = f"https://{token}@github.com/the-data-science-union/{REPO}.git"
        if subprocess.run(["git", "clone", "--quiet", url, str(root)]).returncode != 0:
            raise RuntimeError(
                "git clone failed. Almost always the token: check it has not expired and "
                "that it grants Contents=Read on THIS repo. Re-paste rather than trying to "
                "read it back."
            )
else:
    # Walk up until we find the repo root. Works whether you launched Jupyter from the repo
    # root or from this folder.
    root = pathlib.Path.cwd()
    while not (root / "pyproject.toml").exists() and root != root.parent:
        root = root.parent

os.chdir(root)
print("working in:", root)
"""),
        code("""
# Step 2 of 3: make `import si` work.
if IN_COLAB:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", "."], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "lightgbm", "econml", "statsmodels", "torch"], check=True)

sys.path.insert(0, str(pathlib.Path.cwd() / "src"))

import si
print("si imported from:", pathlib.Path(si.__file__).parent)
"""),
    ]


def data_section(study: str) -> list[dict]:
    """Loading + EDA. Study A and Study B differ enough to need separate text."""
    if study == "study-a":
        return [
            md("""
## Part 1 — Load the data

`si.models.features` does the loading and feature building for all six notebooks, so everyone
gets an identical design matrix. Read its docstrings if you want to know exactly what each
feature measures — `FEATURE_DOCS` has a one-line explanation per column.

**Why a shared module rather than code in each notebook:** if six people hand-roll feature
code, the six results are not comparable and the leaderboard is meaningless.
"""),
            code("""
from si.models.features import (
    load_study_a, build_features, task_level_split,
    FEATURE_COLUMNS, FEATURE_DOCS, UNAVAILABLE_FEATURES,
)

branch_points, trace = load_study_a()
print(f"branch points : {len(branch_points)}  (each has all 3 arms run from one state)")
print(f"trace rows    : {len(trace):,}")
print(f"tasks         : {branch_points['task_id'].nunique()}")
print()
print("one branch point looks like:")
cols = ["task_id", "branch_step", "y_t0", "y_t1", "y_t2", "tau_t1", "tau_t2"]
print(branch_points[cols].head(3).to_string(index=False))
"""),
            code("""
X = build_features(trace, branch_points)
print(f"features: {X.shape[0]} rows x {len(FEATURE_COLUMNS)} columns")
print()
for c in FEATURE_COLUMNS:
    print(f"  {c:<22} {FEATURE_DOCS[c][:84]}")
print()
print("NOT available from this data, and why:")
for k, why in UNAVAILABLE_FEATURES.items():
    print(f"  {k}: {why[:100]}")
"""),
            md("""
### Your turn — EDA

Before fitting anything, look at what you are predicting. Two things matter more than
anything else here, and both will shape your model.
"""),
            code("""
# TODO 1: the outcome. What share of T0 (continue) branches succeeded?
t0_rate = ...

# TODO 2: the LABEL you are really modelling is the per-branch-point effect.
# tau_t1 = y_t1 - y_t0 and is in {-1, 0, +1}. How many branch points are DISCORDANT
# (the arms disagree, so the branch point carries signal)?
n_discordant = ...

# TODO 3: does the benefit depend on WHEN we intervene? Compare mean tau_t1 for
# early branch points against late ones, split at the median branch_step.
median_step = ...
tau_early = ...
tau_late = ...

print(f"T0 success rate     : {t0_rate:.1%}")
print(f"discordant points   : {n_discordant} of {len(branch_points)}")
print(f"tau_t1 early / late : {tau_early:+.3f} / {tau_late:+.3f}")
"""),
            code("""
# Check Part 1 ----------------------------------------------------------------
import numpy as np

for name, v in [("t0_rate", t0_rate), ("n_discordant", n_discordant),
                ("median_step", median_step), ("tau_early", tau_early),
                ("tau_late", tau_late)]:
    assert v is not Ellipsis, f"fill in `{name}` above"

assert abs(t0_rate - branch_points["y_t0"].mean()) < 1e-9, (
    f"t0_rate should be branch_points['y_t0'].mean(), got {t0_rate}"
)
n_disc_true = (branch_points[["y_t0", "y_t1", "y_t2"]].nunique(axis=1) > 1).sum()
assert n_discordant == n_disc_true, (
    f"expected {n_disc_true} discordant branch points, got {n_discordant}"
)
assert 0 < n_discordant < len(branch_points), "some but not all points should be discordant"

print(f"OK — {n_discordant} of {len(branch_points)} branch points "
      f"({n_discordant / len(branch_points):.0%}) carry any signal.")
print()
print("That number is the single most important fact about this dataset.")
print(f"The other {len(branch_points) - n_disc_true} points are CONCORDANT: all three")
print("arms ended the same way, so they tell a model nothing about which arm to pick.")
print("Your effective sample size is the discordant count, not the row count --")
print("expect wide intervals and regularize hard.")
"""),
        ]
    return [
        md("""
## Part 1 — Load the data

Study B is a **micro-randomized trial**: inside every run, at every third step, a coin was
flipped and an arm drawn with a known probability. That known probability is what makes it
causal — `rand_prob` is recorded on every decision point, and the analysis reweights by it.

`si.models.features.load_study_b` loads it and builds the same features the Study A notebooks
use, so the two studies are comparable.
"""),
        code("""
from si.models.features import load_study_b, task_level_split, FEATURE_COLUMNS, FEATURE_DOCS

dp = load_study_b()
print(f"decision-point rows : {len(dp):,}")
print(f"runs                : {dp['run_id'].nunique()}")
print(f"tasks               : {dp['task_id'].nunique()}")
print()
print("columns that make this causal:")
print("  rand_prob  the probability of the arm that was ACTUALLY DRAWN")
print("  p_treat    P(intervene) at that point, derived for you")
print("  treatable  False where the run had used up its intervention budget")
print()
_cols = ["run_id", "step", "arm", "rand_prob", "p_treat", "treatable", "success"]
print(dp[_cols].head(5).to_string(index=False))
"""),
        md("""
### The single most important fact about Study B

**81.7% of the decision-point rows are unusable for causal estimation**, and nothing errors if
you use them.

The design caps interventions at 2 per run. Once a run hits that cap the scheduler still marks
the step a decision point and still writes a row — but continuing was then **certain**, so
`rand_prob = 1.0` and `p_treat = 0`. Those rows carry no counterfactual information: no arm
other than continue was possible. Including them pulls 10,387 rows into your control group and
biases every estimate toward the no-treatment arm.

`treatable` flags them. Filter on it before estimating anything.
"""),
        code("""
# TODO 1: how many rows are actually usable, and how many of those were treated?
n_usable = ...
n_treated = ...

# TODO 2: the observed intervention rate among usable rows. The design says 15%.
obs_rate = ...

# TODO 3: THE TRAP. Compare the success rate computed two ways:
#   run-level   -- group by run_id first, then average
#   row-level   -- average `success` over decision-point rows
# They differ by about 2x. Work out which is which before you look at the check.
rate_run_level = ...
rate_row_level = ...

print(f"usable rows   : {n_usable} of {len(dp)}")
print(f"treated       : {n_treated}")
print(f"observed rate : {obs_rate:.2%}  (design: 15%)")
print(f"success run-level / row-level : {rate_run_level:.3f} / {rate_row_level:.3f}")
"""),
        code("""
# Check Part 1 ----------------------------------------------------------------
import numpy as np

for name, v in [("n_usable", n_usable), ("n_treated", n_treated), ("obs_rate", obs_rate),
                ("rate_run_level", rate_run_level), ("rate_row_level", rate_row_level)]:
    assert v is not Ellipsis, f"fill in `{name}` above"

usable = dp[dp["treatable"]]
assert n_usable == len(usable), f"expected {len(usable)} usable rows, got {n_usable}"
assert n_treated == int(usable["treated"].sum()), (
    f"expected {int(usable['treated'].sum())} treated, got {n_treated}"
)
z = (obs_rate - 0.15) / np.sqrt(0.15 * 0.85 / n_usable)
assert abs(z) < 3, (
    f"observed rate {obs_rate:.2%} is {z:+.1f} SE from the designed 15% -- if this ever "
    "fires, the randomization did not run as designed and nothing downstream is valid"
)
assert rate_run_level > rate_row_level, (
    "the run-level rate should be HIGHER. Failing runs hit the decision-point cap and "
    "contribute many rows; successful runs end early and contribute few. So averaging over "
    "rows oversamples failures. Decision points are not missing-at-random."
)
print(f"OK — {n_usable} usable rows, {n_treated} treated, rate {obs_rate:.2%} (z={z:+.2f}).")
print()
print(f"The two success rates differ {rate_run_level / rate_row_level:.1f}x. Always say which")
print("level you are quoting. Group by run_id before reporting a success rate.")
"""),
    ]


def split_section(study: str) -> list[dict]:
    unit = "branch_points" if study == "study-a" else "dp"
    return [
        md("""
## Part 2 — Train/test split, done by task

Split by **task**, never by row. Two branch points from one task share a baseline prefix, so
putting one in train and the other in test leaks: the model sees most of the same trajectory
on both sides and scores better than it deserves.

`task_level_split` does this. `si/models/base.py` fixes the convention: `groups` is the
**task id**, and it is both the fold key and the cluster key for standard errors.
"""),
        code(f"""
folds = task_level_split({unit}, n_splits=5, seed=0)
print(f"{{len(folds)}} folds")
for i, (tr_idx, te_idx) in enumerate(folds):
    tr_tasks = set({unit}.iloc[tr_idx]["task_id"])
    te_tasks = set({unit}.iloc[te_idx]["task_id"])
    overlap = tr_tasks & te_tasks
    print(f"  fold {{i}}: train {{len(tr_idx):>5}} rows / {{len(tr_tasks):>3}} tasks | "
          f"test {{len(te_idx):>5}} rows | task overlap {{len(overlap)}}")
    assert not overlap, "a task appeared in both train and test -- that is the leak"
print()
print("Task overlap is 0 in every fold. That assert is not decoration: row-level splitting")
print("here inflates every score and nothing warns you.")
"""),
    ]


MODEL_SECTIONS: dict[str, list[dict]] = {}


def model_section(study: str, person: str, slug: str, title: str, family: str) -> list[dict]:
    """The part that differs per member."""
    if slug == "risk_baseline":
        return [
            md("""
## Part 3 — Your model: the risk baseline

You are building the supervisor **everyone else has to beat**: a model that predicts
`P(fail | history)` and intervenes when failure looks likely. This is the common approach in
the literature, and H1 says it helps less than expected because it also disturbs runs that
would have succeeded.

Your job is to make it as strong as you honestly can. A weak baseline makes the whole
comparison worthless.

Note what you are predicting: **failure risk**, not benefit. That is the point — your model
never sees `tau`. The comparison later asks whether targeting risk is worse than targeting
benefit at the same cost.
"""),
            code("""
import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score

feat = [c for c in FEATURE_COLUMNS if c in X.columns]

# TODO: cross-fitted risk predictions. For each fold, fit on train and predict on test.
# Predict y_t0 (did the run succeed if left alone?), so `risk = 1 - P(success)`.
oof_risk = np.full(len(branch_points), np.nan)

for tr_idx, te_idx in folds:
    model = ...          # an lgb.LGBMClassifier -- n_estimators ~200, learning_rate ~0.05
    ...                  # fit on X.iloc[tr_idx][feat], branch_points.iloc[tr_idx]['y_t0']
    oof_risk[te_idx] = ...   # 1 - predicted P(success) on the test fold

auc = roc_auc_score(branch_points["y_t0"], -oof_risk)
print(f"out-of-fold AUC for predicting success: {auc:.3f}")
"""),
            code("""
# Check Part 3 ----------------------------------------------------------------
assert not np.isnan(oof_risk).any(), (
    "some branch points have no out-of-fold prediction -- every row must be in exactly one "
    "test fold"
)
assert ((oof_risk >= 0) & (oof_risk <= 1)).all(), "risk must be a probability in [0, 1]"
assert auc > 0.6, (
    f"AUC {auc:.3f} is close to chance. The features do carry signal (a reference fit gets "
    "~0.83), so check you fitted on the TRAIN fold and predicted on TEST, and that you "
    "predicted y_t0 rather than tau"
)
assert oof_risk.std() > 0.01, "the predictions are nearly constant -- did the model fit?"
print(f"OK — AUC {auc:.3f}, risk spans [{oof_risk.min():.2f}, {oof_risk.max():.2f}].")
print()
print("Now the question that matters for H1: your model ranks runs by failure risk.")
print("Does high risk actually mean 'worth intervening'? Part 4 finds out.")
"""),
            md("""
### Your turn — does risk predict benefit?

This is H1 in one cell. You have a risk score per branch point and, because we cloned the
runs, the **true** effect of intervening at each one.
"""),
            code("""
# TODO 1: among the branch points your model flags as highest risk (top 25%),
# what is the mean tau_t1? That is what a risk-threshold supervisor would achieve.
hi = ...                 # boolean mask: oof_risk in the top quartile
tau_in_high_risk = ...

# TODO 2: and among the rest?
tau_in_low_risk = ...

# TODO 3: the correlation between predicted risk and true benefit. If targeting risk
# were the same as targeting benefit, this would be strongly positive.
corr_risk_benefit = ...

print(f"mean tau_t1 | high risk : {tau_in_high_risk:+.3f}")
print(f"mean tau_t1 | low  risk : {tau_in_low_risk:+.3f}")
print(f"corr(risk, tau_t1)      : {corr_risk_benefit:+.3f}")
"""),
            code("""
# Check Part 4 ----------------------------------------------------------------
for n, v in [("hi", hi), ("tau_in_high_risk", tau_in_high_risk),
             ("tau_in_low_risk", tau_in_low_risk),
             ("corr_risk_benefit", corr_risk_benefit)]:
    assert v is not Ellipsis, f"fill in `{n}` above"
assert abs(corr_risk_benefit) <= 1, "a correlation cannot exceed 1"
print("OK — Part 4 answered.")
print()
if abs(corr_risk_benefit) < 0.2:
    print("Your risk score barely correlates with the true benefit of intervening.")
    print("That is H1: a risk-targeting supervisor is not targeting benefit at all. Write")
    print("this number down -- it is the motivation for everything the other notebooks do.")
else:
    print(f"Correlation {corr_risk_benefit:+.3f}. Report it either way; a high value would be")
    print("a genuine surprise worth telling the pod about.")
"""),
        ]

    if slug == "meta_learners":
        return [
            md("""
## Part 3 — Your model: meta-learners

You are fitting estimators that predict **tau** directly — the benefit of intervening — using
EconML. Three of them, in increasing sophistication:

- **T-learner:** fit one outcome model per arm, subtract. Simple, and biased when the arms
  have different amounts of data.
- **X-learner:** fits imputed-effect models, designed for exactly the unbalanced case.
- **DR-learner:** doubly robust and cross-fitted — the one the preregistration names for H2.

Study A's treatment is 3-way (continue / reflect / rollback), but these estimators take a
binary treatment, so fit **T1 vs T0** and **T2 vs T0** separately. That matches how the
hypotheses are written.
"""),
            code("""
import numpy as np
from econml.metalearners import TLearner, XLearner
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

feat = [c for c in FEATURE_COLUMNS if c in X.columns]
Xa = X[feat].to_numpy(dtype=float)

# Stack the arms into (X, T, Y) form: each branch point contributes one T0 row and one
# treated row, with the SAME features (the state is identical -- that is the paired design).
# `idx` picks which branch points to stack, so you can stack a training fold only.
def stack(arm_col, idx=None):
    idx = np.arange(len(Xa)) if idx is None else np.asarray(idx)
    XX = np.vstack([Xa[idx], Xa[idx]])
    T = np.concatenate([np.zeros(len(idx), int), np.ones(len(idx), int)])
    Y = np.concatenate([branch_points["y_t0"].to_numpy(int)[idx],
                        branch_points[arm_col].to_numpy(int)[idx]])
    return XX, T, Y

XX1, T1, Y1 = stack("y_t1")
print(f"stacked for T1 vs T0: X {XX1.shape}, T {T1.shape}, Y {Y1.shape}")
print(f"  treated rows: {T1.sum()}, control rows: {len(T1) - T1.sum()}")
"""),
            code("""
# TODO: fit a T-learner and an X-learner for T1 vs T0, CROSS-FITTED by task: for each fold,
# fit on the training branch points and predict effects for the held-out ones. Scoring a
# model on the same branch points it was fit on inflates every ranking number in Part 4 --
# the same leak Part 2's task split exists to stop, and nothing would warn you.
# Outcome models: RandomForestRegressor(n_estimators=200, min_samples_leaf=10, random_state=0)
# -- a REGRESSOR, even though success is 0/1. EconML calls `.predict()`, and a classifier's
# `.predict()` returns hard 0/1 labels, not probabilities: the T-learner can then only say
# -1/0/+1 and the X-learner collapses to one constant for every state. A regressor on a 0/1
# outcome estimates P(success), which is what the subtraction needs. Small leaves overfit.
# Propensity model (XLearner's propensity_model=): RandomForestClassifier, same settings.
tau_hat_t = np.full(len(branch_points), np.nan)
tau_hat_x = np.full(len(branch_points), np.nan)

for tr_idx, te_idx in folds:
    XXtr, Ttr, Ytr = stack("y_t1", tr_idx)

    t_learner = ...                 # TLearner(models=<a base REGRESSOR>)
    ...                             # t_learner.fit(Ytr, Ttr, X=XXtr)
    tau_hat_t[te_idx] = ...         # t_learner.effect(Xa[te_idx])

    x_learner = ...                 # XLearner needs models= AND propensity_model=
    ...                             # fit it the same way
    tau_hat_x[te_idx] = ...

print(f"T-learner tau: mean {tau_hat_t.mean():+.4f}, "
      f"range [{tau_hat_t.min():+.3f}, {tau_hat_t.max():+.3f}]")
print(f"X-learner tau: mean {tau_hat_x.mean():+.4f}, "
      f"range [{tau_hat_x.min():+.3f}, {tau_hat_x.max():+.3f}]")
print(f"true ATE     : {branch_points['tau_t1'].mean():+.4f}")
"""),
            code("""
# Check Part 3 ----------------------------------------------------------------
import numpy as np
for n, v in [("tau_hat_t", tau_hat_t), ("tau_hat_x", tau_hat_x)]:
    assert v is not Ellipsis, f"fill in `{n}` above"
    assert len(v) == len(branch_points), (
        f"{n} has {len(v)} estimates for {len(branch_points)} branch points"
    )
    assert np.isfinite(v).all(), f"{n} contains NaN or inf"
    assert (np.abs(v) <= 1.01).all(), (
        f"{n} has effects outside [-1, 1]; tau is a difference of probabilities"
    )
    n_distinct = len(np.unique(np.round(v, 6)))
    assert n_distinct > 10, (
        f"{n} takes only {n_distinct} distinct value(s) across {len(v)} branch points. That "
        "is the signature of a CLASSIFIER as the outcome model: EconML calls .predict(), which "
        "returns hard 0/1 labels, so effects collapse to -1/0/+1 or a single constant. Use "
        "RandomForestRegressor for `models=` (keep the classifier for `propensity_model=`)."
    )

true_ate = branch_points["tau_t1"].mean()
for n, v in [("T-learner", tau_hat_t), ("X-learner", tau_hat_x)]:
    err = abs(v.mean() - true_ate)
    print(f"  {n}: mean tau {v.mean():+.4f} vs true ATE {true_ate:+.4f} (off by {err:.4f})")
    assert err < 0.15, (
        f"{n}'s average effect is {err:.3f} away from the measured ATE. An estimator that "
        "cannot recover the average is not going to get the per-state effects right"
    )
print()
print("OK — both estimators recover the ATE out of fold. Whether they can RANK states is a")
print("different and harder question, which is what Qini measures. That is the H2 test.")
"""),
            md("""
### Your turn — can your estimator rank?

An estimator that nails the average can still be useless for targeting. What a supervisor
needs is **ordering**: are the states where intervening helps ranked above the ones where it
hurts?
"""),
            code("""
# TODO 1: a Qini-style check. Sort branch points by predicted tau (highest first) and take
# the top 25%. What is the MEAN TRUE tau_t1 in that slice?
top_q = ...              # mean true tau_t1 among the top 25% by tau_hat_x

# TODO 2: and in the bottom 25%?
bottom_q = ...

# TODO 3: a constant-effect model predicts the same tau everywhere and so cannot rank at
# all. What mean true tau would it get in any slice?
constant_model_q = ...

print(f"true tau in top 25% by prediction    : {top_q:+.4f}")
print(f"true tau in bottom 25% by prediction : {bottom_q:+.4f}")
print(f"a constant-effect model would get    : {constant_model_q:+.4f}")
print(f"lift from ranking                    : {top_q - constant_model_q:+.4f}")
"""),
            code("""
# Check Part 4 ----------------------------------------------------------------
for n, v in [("top_q", top_q), ("bottom_q", bottom_q),
             ("constant_model_q", constant_model_q)]:
    assert v is not Ellipsis, f"fill in `{n}` above"
assert abs(constant_model_q - branch_points["tau_t1"].mean()) < 1e-6, (
    "a constant-effect model's slice mean is just the overall ATE -- it has no ordering"
)
print("OK — Part 4 answered.")
print()
lift = top_q - constant_model_q
if lift <= 0:
    print(f"Lift {lift:+.4f}: your estimator does NOT rank better than a constant. With")
    print("~95 discordant branch points that is an entirely plausible result -- report it.")
    print("H2's falsification condition is 'no model beats the constant-effect baseline'.")
else:
    print(f"Lift {lift:+.4f}. Check whether it survives a different seed before believing it.")
"""),
        ]

    if slug == "neural_tarnet":
        return [
            md("""
## Part 3 — Your model: a neural multi-head net (TARNet)

You are building the PyTorch model from section 6.2. The architecture is the interesting part:

```
features -> shared trunk -> ┬-> head_0 -> P(success | continue)
                            ├-> head_1 -> P(success | reflect)
                            └-> head_2 -> P(success | rollback)
```

One shared representation, one head per arm. Predicted effect is `head_1 - head_0`. Only the
head for the arm actually played gets a gradient on each row, so the trunk learns from all
arms while each head stays arm-specific.

**Be honest about the sample size.** 396 branch points, ~95 of them discordant. This is a
*small* dataset for a neural net, and it will overfit if you let it. That is itself the finding
P3's mini-study asks about: does the neural model beat the gradient-boosted learners here?
"""),
            code("""
import numpy as np
import torch
import torch.nn as nn

# Cap the thread count BEFORE the first backward pass. On a laptop that is already busy
# (another collection running, a build, anything), torch oversubscribes cores and autograd
# stalls: measured here, one backward pass took 0.94s instead of microseconds at load
# average 7.9, which turns 240 epochs into four minutes of apparent hang. Forward passes
# stay fast, so it looks like the training loop is broken rather than starved.
torch.set_num_threads(1)

torch.manual_seed(0)
np.random.seed(0)

feat = [c for c in FEATURE_COLUMNS if c in X.columns]
Xa = X[feat].to_numpy(dtype=np.float32)
# Standardize: the features span step counts (1-300) and rates (0-1), and a net trained on
# raw columns will be dominated by whichever has the biggest numbers.
Xa = (Xa - Xa.mean(0)) / (Xa.std(0) + 1e-8)
Y = branch_points[["y_t0", "y_t1", "y_t2"]].to_numpy(dtype=np.float32)
print(f"X {Xa.shape} standardized | Y {Y.shape} (one column per arm)")
"""),
            code("""
# TODO: build the TARNet. A trunk of 2 small layers and 3 single-output heads is plenty
# at this sample size -- hidden width 16-32, dropout ~0.2.
class TARNet(nn.Module):
    def __init__(self, n_features, hidden=16, p_drop=0.2):
        super().__init__()
        self.trunk = ...      # nn.Sequential: Linear -> ReLU -> Dropout -> Linear -> ReLU
        self.heads = ...      # nn.ModuleList of 3 x nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.trunk(x)
        return torch.cat([head(h) for head in self.heads], dim=1)   # logits, (n, 3)

net = TARNet(Xa.shape[1])
out = net(torch.from_numpy(Xa[:4]))
print(f"forward pass OK: {tuple(out.shape)}  (should be (4, 3))")
print(f"parameters: {sum(p.numel() for p in net.parameters()):,}")
"""),
            code("""
# Check the architecture ------------------------------------------------------
assert out.shape == (4, 3), f"expected (4, 3) logits, got {tuple(out.shape)}"
n_params = sum(p.numel() for p in net.parameters())
assert n_params < 20000, (
    f"{n_params:,} parameters for {len(branch_points)} branch points will memorize the "
    "training set. Shrink `hidden`."
)
# the heads must be separate, or this is not a multi-head model
h0 = net.heads[0].weight.detach().numpy()
h1 = net.heads[1].weight.detach().numpy()
assert not np.allclose(h0, h1), "the heads share weights -- they must be independent Linears"
print(f"OK — {n_params:,} parameters, 3 independent heads.")
"""),
            code("""
# TODO: cross-fitted training. For each fold: train on the train rows, predict all 3 arm
# probabilities on the test rows. Only the head for the arm actually observed contributes
# to the loss -- here all three arms ARE observed per branch point (that is the paired
# design), so you can train on all three columns at once with BCEWithLogitsLoss.
oof = np.full((len(branch_points), 3), np.nan, dtype=np.float32)

for tr_idx, te_idx in folds:
    net = TARNet(Xa.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-3)
    lossf = nn.BCEWithLogitsLoss()
    xt = torch.from_numpy(Xa[tr_idx]); yt = torch.from_numpy(Y[tr_idx])

    for epoch in range(...):        # 200-400 is plenty; watch for overfitting
        ...                          # zero_grad, forward, loss, backward, step

    net.eval()
    with torch.no_grad():
        oof[te_idx] = ...            # torch.sigmoid(net(test X)).numpy()

tau_hat_nn = oof[:, 1] - oof[:, 0]
print(f"predicted tau_t1: mean {tau_hat_nn.mean():+.4f}, "
      f"range [{tau_hat_nn.min():+.3f}, {tau_hat_nn.max():+.3f}]")
print(f"measured ATE    : {branch_points['tau_t1'].mean():+.4f}")
"""),
            code("""
# Check Part 3 ----------------------------------------------------------------
assert not np.isnan(oof).any(), "every branch point needs an out-of-fold prediction"
assert ((oof >= 0) & (oof <= 1)).all(), "those should be probabilities -- did you sigmoid?"
err = abs(tau_hat_nn.mean() - branch_points["tau_t1"].mean())
assert err < 0.2, (
    f"the net's average effect is {err:.3f} from the measured ATE -- likely undertrained "
    "(too few epochs) or overfitted (too many parameters / too few epochs of weight decay)"
)
assert tau_hat_nn.std() > 1e-4, (
    "the net predicts an identical effect everywhere, so it has learned no heterogeneity. "
    "That is a legitimate finding at this sample size -- but check the trunk is actually "
    "training first"
)
print(f"OK — mean tau {tau_hat_nn.mean():+.4f} (measured {branch_points['tau_t1'].mean():+.4f}), "
      f"spread {tau_hat_nn.std():.4f}.")
"""),
            md("""
### Your turn — neural vs classical

P3's mini-study question: **does the neural model beat the gradient-boosted learners?** You
cannot answer it alone — you need the meta-learner's and risk-baseline's numbers from the
leaderboard. What you *can* do is characterize your own model honestly.
"""),
            code("""
# TODO 1: how much does your net's predicted effect vary across states? A net that
# predicts the same tau everywhere has learned the average and nothing else.
spread = ...

# TODO 2: the top-25%-by-prediction slice test, same as the other notebooks, so the
# three Study A results are comparable.
top_q = ...
constant_q = ...

# TODO 3: one sentence -- would you trust this model to decide interventions? Why?
verdict = "..."

print(f"prediction spread (sd) : {spread:.4f}")
print(f"true tau in top 25%    : {top_q:+.4f} vs constant {constant_q:+.4f}")
print(f"verdict: {verdict}")
"""),
            code("""
# Check Part 4 ----------------------------------------------------------------
for n, v in [("spread", spread), ("top_q", top_q), ("constant_q", constant_q)]:
    assert v is not Ellipsis, f"fill in `{n}` above"
assert verdict != "...", "write your one-sentence verdict"
assert len(verdict) > 25, "a real sentence, please -- this goes in the report"
print("OK — Part 4 answered.")
print()
print(f"Lift from ranking: {top_q - constant_q:+.4f}. Compare against the X-learner and")
print("the risk baseline on the leaderboard once all three have submitted.")
"""),
        ]

    if slug == "excursion":
        return [
            md("""
## Part 3 — Your model: excursion effects

You are answering **H3: do interventions help more after the agent has been looping or
stalling than early in a run?**

The estimator is a weighted regression of the outcome on treatment, stall features, and their
interaction, weighted by `1 / rand_prob`. The weights are what make it causal: each row is
reweighted by how likely its arm was, so the treated and untreated groups become comparable.

**Two traps, both of which produce a plausible number instead of an error:**

1. Filter on `treatable` first. The 10,387 capped rows had `p_treat = 0`.
2. Cluster standard errors by `run_id`. Decision points inside one run are not independent —
   un-clustered errors will be far too small and you will "find" effects that are noise.
"""),
            code("""
import numpy as np
import statsmodels.api as sm

usable = dp[dp["treatable"]].copy()
usable["w"] = 1.0 / usable["rand_prob"]
print(f"usable rows   : {len(usable)}")
print(f"treated       : {int(usable['treated'].sum())}")
print(f"IPW weights   : min {usable['w'].min():.2f}, max {usable['w'].max():.2f}")
print()
print("Weight range matters: a maximum far above ~20 means one row dominates the estimate.")
"""),
            code("""
# TODO: an excursion regression. Model success on:
#   treated, a stall feature, and treated x stall (the interaction IS the H3 test)
# Use `max_repeat_recent` as the stall feature -- repetition is the stall signal that two
# independent collection notes identified, and it is NOT the invalid-action rate.
stall = ...              # usable['max_repeat_recent'], standardized

design = ...             # sm.add_constant(np.column_stack([treated, stall, treated*stall]))
model = ...              # sm.GLM(y, design, freq_weights=w, family=Binomial())
res = ...                # .fit(cov_type='cluster', cov_kwds={'groups': usable['run_id']})

print(res.summary().tables[1])
"""),
            code("""
# Check Part 3 ----------------------------------------------------------------
assert res is not Ellipsis, "fit the model above"
assert res.model.exog.shape[1] == 4, (
    f"expected 4 columns (const, treated, stall, interaction), got "
    f"{res.model.exog.shape[1]}"
)
assert hasattr(res, "cov_type") and "cluster" in str(res.cov_type), (
    "standard errors must be CLUSTERED by run_id. Decision points within a run are not "
    "independent, and un-clustered errors here are anti-conservative by a large factor"
)
inter = res.params[3]
inter_se = res.bse[3]
print(f"OK — interaction coefficient {inter:+.4f} (SE {inter_se:.4f}, "
      f"z = {inter / inter_se:+.2f}).")
print()
print("That interaction is the H3 answer: positive means interventions help MORE when the")
print("agent has been repeating itself. |z| < 1.96 means this data cannot tell.")
"""),
            md("""
### Your turn — interpret H3

Heads-up, so you are not surprised: the Study A data points the **opposite** way to H3 — both
arms look *worse* late in a run (`tau_t1` −0.4 early vs −6.6 late), and one member found the
same independently. If your Study B estimate agrees, that is a consistent and reportable
negative result, not a mistake.
"""),
            code("""
# TODO 1: is the interaction significant at the 5% level? (|z| > 1.96)
h3_supported = ...

# TODO 2: the main treatment effect, ignoring stall state.
main_effect = ...

# TODO 3: one sentence on what this says about WHEN a supervisor should step in.
timing_verdict = "..."

print(f"H3 supported : {h3_supported}")
print(f"main effect  : {main_effect:+.4f}")
print(f"verdict      : {timing_verdict}")
"""),
            code("""
# Check Part 4 ----------------------------------------------------------------
for n, v in [("h3_supported", h3_supported), ("main_effect", main_effect)]:
    assert v is not Ellipsis, f"fill in `{n}` above"
assert isinstance(h3_supported, (bool, np.bool_)), "h3_supported should be True or False"
assert timing_verdict != "...", "write your one-sentence verdict -- it goes in the report"
expected = abs(res.params[3] / res.bse[3]) > 1.96
assert bool(h3_supported) == expected, (
    f"the interaction z is {res.params[3] / res.bse[3]:+.2f}, so h3_supported should be "
    f"{expected}"
)
print(f"OK — H3 {'supported' if h3_supported else 'not supported'} by this data.")
print()
print("The preregistration says: 'H3 is falsified by a flat effect across stall lengths.'")
print("Either answer is a result. Report the coefficient and its CI, not just the verdict.")
"""),
        ]

    if slug == "ope":
        return [
            md("""
## Part 3 — Your model: off-policy evaluation

You are building the machinery that answers **H4**, the project's headline question: *does a
benefit-targeting supervisor beat a risk-targeting one at the same token budget?*

The trick of off-policy evaluation: you can estimate how a supervisor *would* have performed
without ever running it, because the collected data randomized with **known probabilities**.

Two estimators, and you need both:

- **IPW** (inverse propensity weighting): reweight observed outcomes by `1 / P(action taken)`.
  Unbiased, but high variance when some probabilities are small.
- **DR** (doubly robust): IPW plus a fitted outcome model as a control variate. Still unbiased
  if *either* the propensities or the outcome model is right — which is why the
  preregistration names it for H4.
"""),
            code("""
import numpy as np

usable = dp[dp["treatable"]].copy()
print(f"usable decision points : {len(usable)}")
print(f"treated                : {int(usable['treated'].sum())}")
print()
# Propensity of the action ACTUALLY taken is already recorded -- that is what rand_prob is.
print("rand_prob by arm (the probability of the arm that was drawn):")
print(usable.groupby("arm")["rand_prob"].agg(["mean", "count"]).to_string())
print()
print("Note: rand_prob is the probability of the arm DRAWN, not P(treat). For arm 0 it is")
print("0.85 (continue); for arms 1 and 2 it is 0.075 each. `p_treat` is derived for you.")
"""),
            code("""
# TODO: an IPW value estimate for a simple policy.
# Start with the easiest policy: "always continue" (never intervene).
# IPW value = mean over rows of [ 1{action taken == policy's action} / rand_prob * outcome ]

def ipw_value(df, policy_action):
    \"\"\"policy_action: a function row -> arm the policy would take.\"\"\"
    chosen = ...          # the arm the policy picks for each row
    match = ...           # 1 where the logged arm equals the policy's arm
    w = ...               # match / rand_prob
    return ...            # weighted mean of `success`

v_never = ipw_value(usable, lambda d: np.zeros(len(d), int))
print(f"IPW value, 'never intervene' : {v_never:.4f}")
print(f"observed run-level success   : {usable.groupby('run_id')['success'].first().mean():.4f}")
"""),
            code("""
# Check Part 3 ----------------------------------------------------------------
assert v_never is not Ellipsis, "implement ipw_value above"
assert 0 <= v_never <= 1, f"a policy value is a success probability, got {v_never}"
# 'never intervene' is well identified: 85% of logged decision points chose continue.
assert 0.15 < v_never < 0.85, (
    f"IPW value {v_never:.3f} is implausible. Common cause: using `p_treat` as the weight "
    "denominator instead of `rand_prob`. `rand_prob` is the probability of the arm that was "
    "actually taken, which is exactly the IPW denominator"
)
print(f"OK — IPW value for 'never intervene': {v_never:.4f}")
print()
print("Sanity: this should land near the observed success rate, because 85% of logged")
print("decision points did continue. A wildly different number means the weights are wrong.")
"""),
            md("""
### Your turn — compare policies at a matched budget

Now the H4 comparison. Build two supervisors and evaluate both:

- **risk-threshold:** intervene when predicted failure risk is high (the risk-baseline
  model, in spirit)
- **uplift-greedy:** intervene when predicted *benefit* is positive

**H4 is defined at a matched token budget.** T1 adds a reflect message and T2 re-runs
rolled-back steps, so a policy that intervenes more spends more. Comparing values without
comparing costs makes intervening look free.
"""),
            code("""
# TODO 1: a risk-threshold policy. Use `max_repeat_recent` as a stand-in risk signal
# (high repetition = likely failure). Intervene on the top 15% so the intervention RATE
# matches the logged design, which is what "matched" means here.
thresh = ...
risk_policy = ...        # row -> 1 (reflect) where risk is high, else 0
v_risk = ...

# TODO 2: an uplift-greedy policy. You do not have a fitted CATE model here, so use the
# simplest honest proxy: intervene where `steps_since_progress` is high (stalled) AND
# repetition is high. Document the rule you chose.
v_uplift = ...

# TODO 3: the mean tokens each policy would spend, so the comparison is matched.
tokens_risk = ...
tokens_uplift = ...

print(f"risk-threshold : value {v_risk:.4f} at {tokens_risk:,.0f} mean tokens")
print(f"uplift-greedy  : value {v_uplift:.4f} at {tokens_uplift:,.0f} mean tokens")
print(f"gap            : {v_uplift - v_risk:+.4f}")
"""),
            code("""
# Check Part 4 ----------------------------------------------------------------
for n, v in [("v_risk", v_risk), ("v_uplift", v_uplift),
             ("tokens_risk", tokens_risk), ("tokens_uplift", tokens_uplift)]:
    assert v is not Ellipsis, f"fill in `{n}` above"
    assert np.isfinite(v), f"{n} is not finite"
for n, v in [("v_risk", v_risk), ("v_uplift", v_uplift)]:
    assert 0 <= v <= 1, f"{n} should be a success probability, got {v}"
ratio = max(tokens_risk, tokens_uplift) / max(min(tokens_risk, tokens_uplift), 1)
assert ratio < 1.5, (
    f"the two policies' token budgets differ {ratio:.1f}x. H4 is defined at a MATCHED "
    "budget, so tune the intervention rates until the costs are comparable -- otherwise "
    "the 'winner' may just be the one that spent more"
)
print(f"OK — budgets within {ratio:.2f}x, so the comparison is matched.")
print()
print(f"Gap {v_uplift - v_risk:+.4f}. With {len(usable)} usable rows and only")
print(f"{int(usable['treated'].sum())} treated, expect a wide interval -- report the CI, and")
print("remember 'no policy beats risk-threshold' is H4's stated falsification condition.")
"""),
        ]

    # policy_qini
    return [
        md("""
## Part 3 — Your model: policy comparison and Qini

You are assembling the project's **headline table**. Everyone else produces an estimator or an
estimate; you turn them into the comparison that answers H4 and render the Qini curve that
answers H2.

**Soft dependency:** the richest version of this needs the Study A estimators
(risk-baseline, meta-learner, neural-tarnet) on the leaderboard. You can build and test
everything with the simple rule-based policies below, then re-run once their rows land.
"""),
        code("""
import numpy as np

usable = dp[dp["treatable"]].copy()
print(f"usable decision points : {len(usable)}")
print(f"treated                : {int(usable['treated'].sum())}")
print(f"runs                   : {usable['run_id'].nunique()}")
print()
# What is already on the leaderboard from the other five?
from si.eval.leaderboard import read_entries
est = read_entries("estimator")
pol = read_entries("policy")
print(f"estimator entries submitted so far : {len(est)}")
for e in est:
    print(f"  {e['person']:<10} {e['model']:<18} qini={e.get('qini')}")
print(f"policy entries submitted so far    : {len(pol)}")
"""),
        code("""
# TODO 1: a Qini-style curve. Rank the usable decision points by a benefit proxy
# (`max_repeat_recent` is the honest simple choice), then for each decile compute the
# IPW-weighted treatment effect in that decile. A model that ranks well shows a
# downward-sloping curve: biggest benefit in the top decile.
def weighted_effect(df):
    \"\"\"IPW estimate of E[Y|treat] - E[Y|continue] on a slice.\"\"\"
    t = df[df["treated"] == 1]
    c = df[df["treated"] == 0]
    if len(t) == 0 or len(c) == 0:
        return np.nan
    yt = ...              # weighted mean success among treated (weight 1/rand_prob)
    yc = ...              # weighted mean success among controls
    return yt - yc

usable["decile"] = ...     # pd.qcut on the benefit proxy, 10 bins, labels=False
curve = ...                # effect per decile, as a list or Series

for d, v in enumerate(curve):
    print(f"  decile {d}: effect {v:+.4f}" if np.isfinite(v) else f"  decile {d}: (no overlap)")
"""),
        code("""
# Check Part 3 ----------------------------------------------------------------
import numpy as np
assert curve is not Ellipsis, "compute the per-decile curve above"
vals = np.asarray([v for v in curve if np.isfinite(v)], dtype=float)
assert len(vals) >= 5, (
    f"only {len(vals)} deciles have both treated and control rows. With 342 treated rows "
    "spread over 10 deciles that is expected -- use fewer bins (5) so each has overlap"
)
assert np.abs(vals).max() <= 1.01, "an effect is a difference of probabilities"
print(f"OK — {len(vals)} deciles estimable, effects span "
      f"[{vals.min():+.3f}, {vals.max():+.3f}].")
print()
print("Overlap is the binding constraint here, not code. Report how many bins were")
print("estimable: a curve built on 3 of 10 deciles is not a Qini curve, it is three points.")
"""),
        md("""
### Your turn — the headline comparison

One table, four supervisors, matched budget. This is what goes in the report and the
presentation.
"""),
        code("""
# TODO 1: evaluate 'never intervene' and at least two targeting policies by IPW,
# recording the mean token cost of each so the comparison is matched.
results = {}            # name -> dict(value=..., tokens=..., rate=...)

# TODO 2: which wins, and is the gap bigger than the noise?
best = ...
gap_vs_risk = ...

# TODO 3: one sentence for the report.
headline = "..."

for name, r in results.items():
    print(f"  {name:<18} value {r['value']:.4f}  tokens {r['tokens']:,.0f}  "
          f"rate {r['rate']:.1%}")
print()
print(f"best: {best} | gap vs risk-threshold: {gap_vs_risk:+.4f}")
print(f"headline: {headline}")
"""),
        code("""
# Check Part 4 ----------------------------------------------------------------
assert results, "fill in `results` with at least three policies"
assert len(results) >= 3, f"need at least 3 policies to compare, got {len(results)}"
for name, r in results.items():
    assert {"value", "tokens", "rate"} <= set(r), f"{name} is missing a key"
    assert 0 <= r["value"] <= 1, f"{name}'s value is not a probability"
toks = [r["tokens"] for r in results.values()]
ratio = max(toks) / max(min(toks), 1)
assert ratio < 1.5, (
    f"token budgets differ {ratio:.1f}x across policies. H4 is defined at a matched "
    "budget; tune the rates until they are comparable"
)
assert headline != "...", "write the one-sentence headline -- it goes in the report"
print(f"OK — {len(results)} policies compared within {ratio:.2f}x on budget.")
"""),
    ]


def submit_section(study: str, person: str, slug: str, family: str) -> list[dict]:
    is_policy = slug in ("ope", "policy_qini")
    if is_policy:
        body = f"""
from si.eval.leaderboard import PolicyEntry, submit_policy

# TODO: fill in your numbers. `mean_tokens` is required -- a policy value without its
# token cost is not an answer to H4.
entry = PolicyEntry(
    person="{person}",
    study="{study}",
    policy=...,              # e.g. "uplift-greedy"
    n_eval=...,
    dr_value=...,
    dr_se=...,
    mean_tokens=...,
    intervention_rate=...,
    rescue_rate=...,
    harm_rate=...,
    notes=...,               # one sentence: what you found
)
path = submit_policy(entry)
print("submitted to", path)
"""
    else:
        # Study A estimators rank branch points by an out-of-fold score; H2 only counts that
        # ranking if it carries an interval, so the cell computes one with the shared helper
        # rather than leaving it to each member to invent (or skip).
        score_var = {
            "risk_baseline": "oof_risk",
            "meta_learners": "tau_hat_x",
            "neural_tarnet": "tau_hat_nn",
        }.get(slug)
        if score_var:
            ci_block = f"""
# H2 counts a lift only with a 95% interval that excludes zero. This computes both from your
# OUT-OF-FOLD `{score_var}`, resampling TASKS (two branch points from one task are not
# independent). Same helper in every notebook, so the intervals are comparable.
lift, lift_lo, lift_hi = slice_lift_ci(
    branch_points["tau_t1"], {score_var}, branch_points["task_id"], top_frac=0.25
)
print(f"top-25% lift {{lift:+.4f}}, 95% CI [{{lift_lo:+.4f}}, {{lift_hi:+.4f}}]")
"""
            qini_hint = "# use `lift` from above"
            extra_line = '    extra={"qini_lift_ci": [lift_lo, lift_hi]},   # leave this in\n'
            imports = "EstimatorEntry, slice_lift_ci, submit_estimator"
        else:
            ci_block = ""
            qini_hint = "# your top-slice lift, or None"
            extra_line = ""
            imports = "EstimatorEntry, submit_estimator"
        body = f"""
from si.eval.leaderboard import {imports}
{ci_block}
# TODO: fill in your numbers. Leave a field as None if you did not measure it -- an
# invented number is worse than a missing one.
entry = EstimatorEntry(
    person="{person}",
    study="{study}",
    model=...,               # e.g. "x-learner"
    family="{family}",
    n_train=...,
    n_eval=...,
    qini=...,                {qini_hint}
    qini_baseline=...,       # what a constant-effect model gets
    pehe=...,                # None until the ground-truth slice lands
    train_seconds=...,
    notes=...,               # one sentence: what you found
{extra_line})
path = submit_estimator(entry)
print("submitted to", path)
"""
    return [
        md("""
## Part 5 — Submit to the leaderboard

One row, appended to a shared file. `si.eval.leaderboard` owns the schema so six members
cannot invent six row shapes — it validates your entry and refuses the mistakes that would
quietly corrupt the comparison (a rate given as a percent, a policy value with no token cost).

Re-running this cell **replaces** your previous entry rather than adding a second one.
"""),
        code(body),
        code("""
# Check Part 5 ----------------------------------------------------------------
from si.eval.leaderboard import read_entries
kind = "policy" if "submit_policy" in dir() else "estimator"
mine = [e for e in read_entries(kind) if e["person"] == entry.person]
assert mine, "your entry did not land -- did the cell above raise?"
print(f"OK — {len(read_entries(kind))} {kind} entries on the leaderboard, "
      f"{len(mine)} of them yours.")
print()
print("Render the full results file with:   make results")
print("It writes results/RESULTS.md, which is what goes in the report.")
"""),
        md(
            """
## Part 6 — Questions to answer

Write your answers in `pods/{study}/notes/{person}-training.md` and open a pull request with
that file plus this notebook.

1. **What does your model actually predict** — failure risk, or the benefit of intervening?
   Why does the difference matter for a supervisor?
2. **How many branch points (or decision points) carried any signal** in your data, and what
   does that imply about how much to trust a per-state estimate?
3. **Did your model beat the constant-effect baseline?** If not, say so plainly — the
   preregistration names that as a legitimate falsification of H2.
4. **What would you change** if you had twice the data? Be specific: more tasks, more seeds
   per state, or different features?
5. **One number you would put in the report**, and the honest caveat that goes with it.
""".replace("{study}", study).replace("{person}", person)
        ),
    ]


# Prepended to every TODO cell. It reads the cell's own source and stops before anything runs
# if a `...` placeholder is left -- see `si/todo.py` for the full reasoning.
#
# History, because this has been wrong three times and each fix looked complete:
#   1. A 25-line runtime guard placed before the cell's first `print(` let
#      `roc_auc_score(...)` run on unfilled values first -> cryptic TypeError.
#   2. Moved to "after the last `...`" by indentation scan -> spliced INTO an open multi-line
#      call in all six leaderboard cells -> SyntaxError for the whole cell.
#   3. Placed by `ast` at a statement boundary -> parsed, but a guard that runs AFTER the
#      member's code can never catch a placeholder that raises first: `oof_risk[te_idx] = ...`
#      in a fold loop, `range(...)`, or `return ...` in a function. Measured: 2 of 9 unfilled
#      TODO cells across the unstarted notebooks still gave a raw TypeError.
# Checking the SOURCE at the TOP of the cell removes the placement problem entirely: there is
# one place to put it, and nothing executes before it.
_TODO_GUARD = (
    "from si.todo import require_filled\n"
    "require_filled()  # stops here, before anything runs, while any placeholder is left\n"
)


def _has_placeholder(src: str) -> bool:
    """Does this cell leave an `...` for the member to replace?

    Decided by AST, not by matching text. A textual trigger has now failed in both
    directions on this file:

    - keyed on the literal `"TODO"`, it guarded cells whose placeholders a rewrite had
      already completed, stranding a raise after finished work;
    - keyed on `"= ..."`, it missed every scaffold of the form
      `tau_hat_t = np.full(len(branch_points), np.nan)` with the `...` inside the loop
      below — which was all 25 TODO cells after the cross-fitting rewrite, silently
      dropping the guard and restoring the cryptic
      `TypeError: unsupported format string passed to ellipsis.__format__`.

    An `Ellipsis` node is the thing that actually breaks a member's cell, wherever it
    sits, so look for that. A cell that no longer contains one needs no guard.
    """
    try:
        tree = ast.parse(src)
    except SyntaxError:
        # A scaffold can be deliberately unparseable; fall back to the textual signal.
        return "..." in src
    return any(isinstance(n, ast.Constant) and n.value is Ellipsis for n in ast.walk(tree))


def _add_todo_guard(cell: dict) -> dict:
    """Prepend the placeholder check to a TODO cell. Idempotent."""
    src = "".join(cell["source"])
    if not _has_placeholder(src):
        return cell
    if "require_filled()" in src:
        return cell
    guarded = _TODO_GUARD + src.lstrip("\n")
    try:
        ast.parse(guarded)
    except SyntaxError as exc:  # pragma: no cover - defensive
        raise AssertionError(
            f"TODO guard made the cell unparseable ({exc.msg}, line {exc.lineno}):\n{guarded}"
        ) from exc
    cell["source"] = _source_lines(guarded)
    return cell


def build(study: str, person: str, slug: str, title: str, family: str) -> dict:
    cells: list[dict] = []
    cells += header(study, person, title)
    cells += data_section(study)
    cells += split_section(study)
    cells += model_section(study, person, slug, title, family)
    cells += submit_section(study, person, slug, family)
    cells = [_add_todo_guard(c) if c["cell_type"] == "code" else c for c in cells]
    # Give every cell a unique id; duplicates make nbformat complain.
    for i, c in enumerate(cells):
        c["id"] = _cell_id(c["cell_type"], i)
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": NBFORMAT,
        "nbformat_minor": NBFORMAT_MINOR,
    }


def _has_executed_outputs(path: Path) -> int:
    """Code cells carrying output: the signal a member actually ran this notebook.

    Regeneration is correct for a scaffold and destructive for a notebook someone has run --
    it replaces their filled-in answers and outputs with blank `...` placeholders. The dirty
    check that protects the collection notebooks does not help here, because a notebook that
    arrived by merge is *committed*, so the tree is clean. This has already happened: a
    regeneration run during the training phase wiped a merged member notebook (24 cells with
    14 outputs down to 13 cells with none) and it was only noticed by looking.
    """
    if not path.exists():
        return 0
    try:
        existing = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return 0
    return sum(
        1 for c in existing.get("cells", []) if c.get("cell_type") == "code" and c.get("outputs")
    )


def main() -> int:
    force = "--force" in sys.argv
    written = []
    skipped = []
    for study, person, slug, title, family in ASSIGNMENTS:
        out = Path("pods") / study / "training" / f"train_{slug}.ipynb"
        n_existing = _has_executed_outputs(out)
        if n_existing and not force:
            skipped.append((out, n_existing))
            print(f"  SKIP {out}  has {n_existing} executed cells -- refusing to overwrite")
            continue
        nb = build(study, person, slug, title, family)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        n_code = sum(1 for c in nb["cells"] if c["cell_type"] == "code")
        n_todo = sum(
            1
            for c in nb["cells"]
            if c["cell_type"] == "code" and any("TODO" in line for line in c["source"])
        )
        written.append((out, len(nb["cells"]), n_code, n_todo))
        print(f"  {out}  {len(nb['cells'])} cells, {n_code} code, {n_todo} with TODOs")
    print(f"\nwrote {len(written)} notebooks")
    if skipped:
        print(f"skipped {len(skipped)} with a member's work in them:")
        for path, n in skipped:
            print(f"  {path} ({n} executed cells)")
        print("Pass --force to overwrite them anyway. Check `git log -- <path>` first.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
