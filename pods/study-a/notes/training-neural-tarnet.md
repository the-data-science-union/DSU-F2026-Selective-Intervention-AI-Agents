# Study A training: neural multi-head TARNet

Notebook: `pods/study-a/training/train_neural_tarnet.ipynb`. Model: a PyTorch TARNet — a
2-layer shared trunk (hidden 16, dropout 0.2) with three independent linear heads, one per arm,
trained with `BCEWithLogitsLoss` on all three observed arm outcomes at once. 611 parameters.
Cross-fitted over 5 task-level folds, Adam at lr 1e-3 with weight decay 1e-3, 300 epochs per
fold. Predicted effect is `sigmoid(head_1) - sigmoid(head_0)`.

Because Study A's paired design observes **all three arms from a byte-identical state**, every
branch point supplies all three labels, so each head gets a gradient on every row. That is
unusual — the normal counterfactual problem is that only the played arm is observed.

| Quantity | Value |
|---|---|
| Branch points | 396 (199 tasks) |
| Discordant (arms disagree) | **95 (24%)** |
| T0 success rate | 45.7% |
| Measured ATE, T1 | −0.0253 |
| TARNet mean predicted τ(T1) | −0.0334 |
| Prediction spread (SD) | 0.0489 |
| True mean τ in top 25% by prediction | **+0.0000** |
| Constant-effect baseline | −0.0253 |
| Apparent lift | +0.0253, 95% CI [−0.051, +0.096] (task bootstrap) |

**The model recovers the average and does not establish ranking.** Mean predicted τ (−0.033)
lands near the measured ATE (−0.025), so the trunk is training and not collapsing. But the
top-quartile slice has a true mean τ of exactly 0.000, against a baseline of −0.025. That
"+0.025 lift" is the distance from a negative average to zero, not evidence of finding states
where intervening helps.

**Three checks say the lift is noise, all computed in the notebook except the seed sweep.**

| Check | Value |
|---|---|
| Submitted lift (seed 0) | +0.025 |
| 95% CI, bootstrap resampling **tasks** (`slice_lift_ci`) | **[−0.051, +0.096]** |
| Permutation null SD, 99-point slice | 0.036 |
| Submitted lift in null SDs | 0.70 |
| Mean lift across 5 torch seeds (separate check) | +0.033 (SD 0.019) → 0.92 null SDs |

The interval straddles zero. The permutation null is the plainest way to see it: shuffle the true
τ labels and take any 99 points, and the slice mean moves by 0.036 from chance alone. This lift is
0.70 of that, and even the best of five seeds stays under 2. A real ranker would need to clear
roughly 2 null SDs (≈ +0.073). The seed sweep also shows the result is stable, so this is not a
bad draw.

Under the H2 rule recorded on 2026-11-30 (a lift counts only if its task-clustered interval
excludes zero), this entry is reported as **inside the noise**, and `make results` now says so.

## 1. What does the model predict: failure risk, or the benefit of intervening?

The benefit, by construction. Head 0 estimates P(success | continue) and head 1 estimates
P(success | reflect) from the *same* shared representation; the prediction is their difference.
A risk model would output only head 0.

The difference matters because the two are nearly unrelated in this data. set 1's LightGBM risk
model reaches AUC 0.828 at predicting whether a run succeeds if left alone, yet its correlation
with true τ is **−0.032** — slightly *negative*. A supervisor targeting predicted failure would
send interventions to high-risk states, which here are no more saveable than any other, and
would disturb states that would have succeeded. That is H1, and it is why the project estimates
τ rather than risk.

## 2. How many branch points carried signal, and how far can a per-state estimate be trusted?

**95 of 396 (24%).** The other 301 are concordant: all three arms ended identically, so they
constrain the average but say nothing about which arm to pick.

With `seeds_per_branch: 1`, each branch point's τ is a single Bernoulli difference in
{−1, 0, +1}. That has two consequences, and they are easy to run together:

- **Any one branch point's τ is unreliable**, so Study A cannot score per-state accuracy (PEHE).
  That is what the ground-truth slice (40 held-out states × 5 seeds) is for.
- **The effect conditional on features is still estimable.** A single draw is an unbiased label
  for τ(x), so a CATE learner trained on it is aiming at the right target, and Qini on held-out
  tasks is a valid test. The cost is power: 95 discordant points is not much.

A correction to an argument this project has used, me included. It said observed Var(τ) = 0.166
sits below a "zero-heterogeneity noise floor" of p₁(1−p₁) + p₀(1−p₀) = 0.494, so there is no
heterogeneity to find. That floor assumes the arms are independent. They are not: all three
start from one byte-identical state, and corr(y₀, y₁) = **0.664**, which accounts for the gap
exactly (0.494 − 2·Cov = 0.166). The comparison measures how much the arms share their starting
state, and says nothing about whether τ varies with features. H2 therefore stays on its
preregistered test, Qini on held-out tasks plus error against the ground-truth slice. It does
not move to a subgroup analysis, which would have been a post-hoc change made for a wrong
reason.

My net's prediction spread of 0.049 should be read in that light: it is small, and I cannot
distinguish it from fitting fold-specific noise.

## 3. Did the model beat the constant-effect baseline?

**No.** The honest reading is that the apparent +0.025 lift is an artifact of the baseline being
negative. A constant-effect model predicts −0.025 everywhere and cannot rank; mine ranks, and
the top quartile it selects has a true mean effect of 0.000. Zero is better than −0.025, but
"the states I pick are merely not harmful" is not ranking ability.

The interval and the permutation null settle it: CI [−0.051, +0.096], 0.70 null SDs. The lift
cannot be told apart from slicing the data at random.

Per the preregistration this is a legitimate falsification of H2 for this model. I submitted the
measured number with that caveat in `notes` rather than rounding it into a win. the excursion model's
independent Study B result agrees: its top-20% lift of +0.069 has a run-bootstrap CI of
[−0.037, +0.192] and fades at wider slices. Two different model families on two independently
designed studies reaching the same null is the more informative fact than either result alone.

A neural net was always the least likely of the three Study A models to win at n=396 — that is
P3's mini-study question, and the answer so far is that it does not.

## 4. What would I change with twice the data?

**More seeds per state, not more tasks.** Each extra seed turns a ±1 coin flip into an average,
and most of the current points are concordant (301 of 396), so they add little. Five seeds per
state on 160 states costs about the same collection budget as 800 single-seed points. It would
make per-state effects estimable and give the Qini test far more effective signal per state. The
ground-truth slice already demonstrates the mechanism on 40 states.

Two secondary changes:

- **Branch later, or stratify on branch step.** τ(T1) is −0.004 before the median branch step
  (99) and −0.066 after it. Degenerate states — where all arms and seeds agree — cluster at
  *early* steps (median 27 vs 96 for informative ones), so early branch points largely measure
  task difficulty rather than intervention effect.
- **Features that capture the plan, not just the trace.** The 17 shared features are all
  behavioural counts. `UNAVAILABLE_FEATURES` records that plan text was never written to the
  trace, so "did the agent change its plan" cannot be computed. That is probably where the
  signal separating *saveable* from *lost cause* lives.

I would not add model capacity. At 611 parameters the net is already larger than the effective
sample supports.

## 5. One number for the report, and its caveat

**TARNet's top-quartile lift is +0.025 (95% CI −0.051 to +0.096, resampling tasks): no
ranking ability established at 95 discordant branch points.**

Caveat: this is a statement about what is learnable from Study A's one-seed-per-state design, not
a claim that benefit is unlearnable. The design cannot separate a model that fails to rank from
a dataset that cannot support ranking, and those are different findings. The ground-truth slice
is the instrument that would tell them apart; until it lands, "no ranking established" is the
most I can defend.
