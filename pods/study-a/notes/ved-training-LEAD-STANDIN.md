# Study A training: LightGBM risk baseline — **lead stand-in run**

> **This is not Ved's work.** The lead (om) ran this notebook on 2026-12-01, the day before the
> final presentation, so the results table would be complete. The leaderboard row is submitted as
> `om-for-ved`, not `ved`. If Ved runs his own notebook and submits, both rows appear and can be
> compared — which is the useful outcome, because two independent runs agreeing is evidence the
> pipeline is deterministic, and disagreeing is a finding worth chasing.
>
> Ved should still run it. Nothing here is a substitute for his own Part 6 answers.

Notebook: `pods/study-a/training/train_risk_baseline_ved.ipynb`. Model: a LightGBM classifier
(200 trees, lr 0.05, `min_child_samples=20`) predicting `y_t0` — whether the run succeeds if left
alone — cross-fitted over the 5 task-level folds. Risk is `1 − P(success)`.

| Quantity | Value |
|---|---|
| Branch points / tasks | 396 / 199 |
| Discordant (arms disagree) | 95 (24%) |
| T0 success rate | 45.7% |
| **Out-of-fold AUC, predicting success** | **0.828** |
| **corr(risk, true τ_T1)** | **−0.032** |
| Mean true τ_T1 in top-25% risk | −0.081 |
| Mean true τ_T1 in bottom 75% | −0.007 |
| Top-25%-by-risk lift | **−0.0556**, 95% CI [−0.1288, +0.0101] |

## This is the project's central result

The two headline numbers belong side by side: **the model predicts failure well (AUC 0.828) and
predicts benefit not at all (corr = −0.032).**

That is H1, measured rather than argued. A supervisor built on this model would send interventions
to the states it ranks riskiest — and those states have a *more negative* mean effect (−0.081)
than the rest (−0.007). Its ranking lift is **negative**: −0.056, with an interval that nearly
excludes zero from *below*. Targeting predicted failure is not merely uninformative here, it is
mildly worse than intervening at random.

That is the whole argument for estimating τ instead of risk, and it is the one result in this
project that does not depend on a null being interpreted charitably.

## 1. What does the model predict — failure risk, or benefit?

Failure risk, by construction, and that is the point of including it. It is the baseline the other
Study A notebooks exist to beat: a single-head model of P(success | continue), with no second arm
and therefore no subtraction. It cannot express "intervening would help here" even in principle.

## 2. How many branch points carried signal?

95 of 396 (24%). The other 301 are concordant — all three arms ended identically — so they
constrain the average and say nothing about which arm to pick. Each per-state τ is one Bernoulli
draw in {−1, 0, +1}, which is why per-state *accuracy* needs the ground-truth slice (40 states ×
5 seeds, now collected) rather than Study A.

## 3. Did it beat the constant-effect baseline?

**No — it is worse than the baseline.** Lift −0.056, CI [−0.129, +0.010]. A constant-effect model
cannot rank and so gets the ATE (−0.025) in any slice; ranking *by risk* gets −0.081 in its top
quartile. The interval includes zero, so the honest statement is "no evidence of useful ranking,"
but the point estimate is on the wrong side and that is consistent with the risk/benefit
correlation being slightly negative.

Under the preregistration this counts toward falsifying H2 for this model — and more importantly,
it is the positive evidence for H1.

## 4. What would I change with twice the data?

More seeds per state, not more tasks — the same conclusion Mili, Sahil and I reached
independently from three different models. With one seed per (state, arm), every per-state τ is a
coin flip, so extra tasks add concordant rows faster than they add signal. Five seeds on 160
states costs roughly what 800 single-seed branch points cost and makes per-state effects
estimable.

Second: this model is deliberately feature-poor for its job. It has 17 behavioural counts and no
access to the agent's reasoning text (`UNAVAILABLE_FEATURES` records that plan text was never
written to the trace). Whatever distinguishes *saveable* from *lost cause* is plausibly in there.

## 5. One number for the report, and the caveat

**AUC 0.828 for predicting failure, against corr(risk, τ) = −0.032 for predicting benefit.**

Caveat: the correlation is computed against per-state τ values that are themselves single coin
flips, so its magnitude is attenuated — the true correlation could be somewhat further from zero
in either direction. What survives that noise is the *contrast*: the same features, the same
folds, the same model class predict one quantity well and the other not at all. The ground-truth
slice can tighten this, since its τ values are averages over 5 seeds rather than single draws.
