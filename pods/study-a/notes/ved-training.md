# Study A training: LightGBM risk baseline (Ved)

The risk model predicts failure well and and not benefit. Out-of-fold AUC for predicting T0 success is 0.828, but the correlation between predicted risk and the true effect of T1 is −0.032. Ranking branch points by risk and intervening on the top 25% gives a lift of −0.056 (95% CI [−0.129, +0.010]) against the constant-effect baseline.

My run reproduces the lead's stand-in run (`om-for-ved`) exactly: same AUC, same correlation, same lift and interval. The pipeline is deterministic from data to leaderboard row.

## 1. What does the model predict?

Failure risk: `1 − P(success | continue)`, from a LightGBM classifier on `y_t0` with 5 task-level folds. It never sees `tau`, so it cannot say whether intervening would help, only whether the run is likely to fail if left alone.

That matters because a supervisor's job is to pick states where stepping in changes the outcome. A run that is going to fail might be unrescuable, and in this data the riskiest quartile has a more negative mean effect (−0.081) than the rest (−0.007). A supervisor built on risk would spend its interventions where they do the most harm.

## 2. How many branch points carried signal?

95 of 396 (24%). At the other 301, all three arms ended the same way, so they say nothing about which arm to pick. The effective sample size for learning who benefits is closer to 95 than 396.

Each per-state `tau` is also a single draw in {−1, 0, +1} from one seed per arm, so a per-state estimate should not be trusted on its own. Only averages over many states, with intervals, are meaningful at this sample size.

## 3. Did it beat the constant-effect baseline?

No. Its top-25% slice has a mean effect of −0.081 against the overall average of −0.025, a lift of −0.056. The interval [−0.129, +0.010] includes zero, so the honest statement is "no evidence that ranking by risk targets benefit", with a point estimate on the wrong side.

## 4. What would I change with twice the data?

1. **More seeds per state, not more tasks.** With one seed per arm, `tau` is one noisy draw. Several seeds per branch point (as the ground-truth slice does with 5) would turn each `tau` into an estimate and raise the share of states that carry signal.
2. **Branch at stall onset instead of at random steps.** In my collection set, `task_2020` started looping at step 2 but branched at steps 99 and 257, and all six continuations failed. Branching after, for example, three refused proposals of the same command would sample the states a supervisor actually faces and should raise the discordant count.
3. **Keep the `proposed_valid` features.** `invalid_rate` and `invalid_rate_recent` only exist because the trace now records the model's own proposal. Repetition and score progress should stay alongside them: `task_2020` stalled for 192 steps on valid commands.

## 5. One number for the report

**corr(risk, true τ_T1) = −0.032**, next to AUC 0.828.

Caveat: each true `tau` is a single draw per state, so the correlation is pulled toward zero by noise and a small real correlation could be hidden. The claim it supports is that a model which predicts failure well does not rank states by benefit here, not that risk and benefit are unrelated in general.
