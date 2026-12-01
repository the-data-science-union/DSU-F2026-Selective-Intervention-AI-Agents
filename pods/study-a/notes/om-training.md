# Study A training: neural multi-head TARNet (Om)

Notebook: `pods/study-a/training/train_neural_tarnet_om.ipynb`. Model: a PyTorch TARNet — a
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
| Apparent lift | +0.0253 |

**The model recovers the average and does not establish ranking.** Mean predicted τ (−0.033)
lands near the measured ATE (−0.025), so the trunk is training and not collapsing. But the
top-quartile slice has a true mean τ of exactly 0.000, against a baseline of −0.025. That
"+0.025 lift" is the distance from a negative average to zero, not evidence of finding states
where intervening helps.

**Two checks confirm the lift is noise rather than seed luck.** Refitting under 5 different torch
seeds gives lifts of +0.035, +0.035, +0.015, +0.066, +0.015 — mean **+0.033**, SD 0.019, so the
result is stable but the spread is wide relative to the effect. The decisive test is a
permutation null: shuffling the true τ labels and taking any 99-point slice gives a slice-mean
SD of **0.036**. The observed lift is therefore **0.92 null SDs** — squarely inside what random
slicing produces on this data.

| Check | Value |
|---|---|
| Mean lift across 5 seeds | +0.033 (SD 0.019) |
| Permutation null SD, 99-point slice | 0.036 |
| Observed lift in null SDs | **0.92** |

A real ranker would need to clear roughly 2 null SDs (≈ +0.073). It does not come close.

## 1. What does the model predict: failure risk, or the benefit of intervening?

The benefit, by construction. Head 0 estimates P(success | continue) and head 1 estimates
P(success | reflect) from the *same* shared representation; the prediction is their difference.
A risk model would output only head 0.

The difference matters because the two are nearly unrelated in this data. Ved's LightGBM risk
model reaches AUC 0.828 at predicting whether a run succeeds if left alone, yet its correlation
with true τ is **−0.032** — slightly *negative*. A supervisor targeting predicted failure would
send interventions to high-risk states, which here are no more saveable than any other, and
would disturb states that would have succeeded. That is H1, and it is why the project estimates
τ rather than risk.

## 2. How many branch points carried signal, and how far can a per-state estimate be trusted?

**95 of 396 (24%).** The other 301 are concordant: all three arms ended identically, so they
constrain the average but say nothing about which arm to pick.

A per-state estimate cannot be trusted at all here, and that is a property of the design rather
than of my model. With `seeds_per_branch: 1`, each per-state τ is a single Bernoulli difference
in {−1, 0, +1}. Observed Var(τ) is 0.166 against a zero-heterogeneity noise floor of
p₁(1−p₁) + p₀(1−p₀) = 0.494 — there is *less* variance than pure noise would produce, so there
is no excess to attribute to real heterogeneity. A per-state CATE learner fits noise and reports
it confidently. H2 has to be tested at the subgroup level, or against the ground-truth slice
(40 states × 5 seeds), which is still collecting.

My net's prediction spread of 0.049 should be read in that light: it is small, and I cannot
distinguish it from fitting fold-specific noise.

## 3. Did the model beat the constant-effect baseline?

**No.** The honest reading is that the apparent +0.025 lift is an artifact of the baseline being
negative. A constant-effect model predicts −0.025 everywhere and cannot rank; mine ranks, and
the top quartile it selects has a true mean effect of 0.000. Zero is better than −0.025, but
"the states I pick are merely not harmful" is not ranking ability.

The permutation null above settles it quantitatively: at 0.92 null SDs, the lift is
indistinguishable from slicing the data at random.

Per the preregistration this is a legitimate falsification of H2 for this model. I submitted the
measured number with that caveat in `notes` rather than rounding it into a win. Mili's
independent Study B result agrees: her top-20% lift of +0.069 has a run-bootstrap CI of
[−0.037, +0.192] and fades at wider slices. Two different model families on two independently
designed studies reaching the same null is the more informative fact than either result alone.

A neural net was always the least likely of the three Study A models to win at n=396 — that is
P3's mini-study question, and the answer so far is that it does not.

## 4. What would I change with twice the data?

**More seeds per state, not more tasks.** This is the binding constraint and it is not close.
Doubling to 800 branch points at one seed each still leaves every per-state τ a single coin
flip; the noise floor does not move. Five seeds per state on 160 states would cost the same
collection budget and would make per-state effects estimable, which is what H2 actually needs.
The ground-truth slice already demonstrates the mechanism on 40 states.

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

**TARNet's top-quartile true mean τ is +0.000, against a constant-effect baseline of −0.025 —
no reliable ranking ability at 95 discordant branch points.**

Caveat: this is a statement about what is learnable from Study A's one-seed-per-state design, not
a claim that benefit is unlearnable. The design cannot separate a model that fails to rank from
a dataset that cannot support ranking, and those are different findings. The ground-truth slice
is the instrument that would tell them apart; until it lands, "no ranking established" is the
most I can defend.
