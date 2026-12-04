# Final Report — Selective Intervention for AI Agents

**Status as of 2026-12-01:** collection complete, all six training notebooks complete, results validated

---

## What we found

A supervisor is a piece of software that watches an AI agent work and interrupts it when the run
looks like it is going badly. Almost every supervisor decides when to interrupt by predicting
failure. We tested whether that is the right trigger.

It is not the right trigger, for a reason that is measurable. We trained a model to predict which
runs would fail, and it did that well: an AUC of 0.828, meaning that if you draw one run that
failed and one that succeeded, the model gives the failing one a higher risk score about 83% of
the time. We then asked whether that same risk score tells you where interrupting would help. It
does not. The correlation between a state's risk score and the measured benefit of interrupting
there is -0.032, which is approximately zero. Predicting failure and knowing when to step in are
different problems, and being good at the first does not make a model good at the second.

Interrupting also does not help on average. Asking the agent to reflect changed its success rate
by -2.5 percentage points, and rolling it back three steps by -3.0 points. Neither estimate is
distinguishable from zero. The average hides two opposite effects that nearly cancel: across 396
cloned states, interrupting rescued 39 runs that would otherwise have failed and broke 56 that
would otherwise have succeeded.

Whether a model can learn to pick the saveable moments is the question we could not answer. Four
different models tried and none beat chance, but the experiment was too small to settle it. The
smallest difference this design can reliably detect is about 4 percentage points, and the effects
present here are 2.5 to 3 points. That is a limit of the sample size, not evidence that selective
interruption fails.

The practical consequence is that a supervisor built on predicted failure is optimizing the wrong
quantity, and the fix is probably more repeated runs of the same states rather than a better
model.

### How to read this report

Section 1 states the question and why it is hard to answer. Section 3 describes the benchmark we
built to answer it. Section 4 defines every metric used later, including how each one is computed.
Sections 5 and 6 give the measurements and what the trained models added. Section 7 gives a
verdict on each hypothesis, Section 8 interprets them, and Sections 9 and 10 cover what we did not
resolve.

---

## 1. Why this project exists

AI agents now run for dozens or hundreds of steps, which is more activity than a person can
review. The natural answer is an automated **supervisor** that watches the agent and steps in when
it drifts: asking it to reflect, or rolling it back a few steps.

Almost every supervisor decides *when* to act by predicting **failure**. That conflates two
different questions. The project's motivating evidence was
[The Intervention Paradox](https://arxiv.org/abs/2602.03338), where a supervisor that predicted
failure well still cut an agent's success rate by 26 percentage points: it disrupted runs that
would have succeeded and could not rescue runs that were already lost.

The project's question was therefore not *"can we tell when an agent is going wrong?"* but
**"does stepping in actually help, and can we learn where?"** That is a causal question, and it
has a clean structure:

| | Succeeds if left alone | Fails if left alone |
|---|---|---|
| **Succeeds if we intervene** | Sure thing — intervening wastes compute | **Saveable — intervene** |
| **Fails if we intervene** | **Sleeping dog — intervening breaks it** | Lost cause — wasted compute |

A failure-predicting supervisor cannot separate *saveable* from *lost cause*, and it disturbs
*sleeping dogs*. The goal was a supervisor that predicts the benefit of intervening,
τ(state) = P(success | intervene) − P(success | continue), and acts only where τ is positive.

### The four preregistered hypotheses

Fixed on 2026-11-19 in `docs/preregistration.md`, **before any main collection run**, with the
rule that negative results are reported as findings.

| | Hypothesis | Evidence planned |
|---|---|---|
| **H1** | A risk-threshold supervisor helps less than expected, because it also harms runs that would have succeeded | Study A: rescue and harm rates |
| **H2** | Effects vary by state, and models estimate them better than a constant-effect baseline | Qini on held-out tasks; error vs the ground-truth slice |
| **H3** | Interventions help more after looping or stalling than very early in a run | Study B: excursion effects |
| **H4** | A benefit-targeting policy beats risk-threshold **and LLM-critic** supervisors at the same token budget | Off-policy evaluation at a matched budget |

**One deviation, stated here because it narrows H4.** The LLM-critic baseline was never built, so
H4 is tested against risk-threshold only. The preregistration's own falsification rule for H4 is
"no policy beats risk-threshold at matched tokens" (`docs/preregistration.md`), which is the test
that was run; the LLM critic was a second named comparison that never received a falsification
rule. So H4 is answered against its registered criterion with one of two baselines missing, not
rewritten after the fact. Every H4 statement below carries this qualification.

---

## 2. Timeline

| Date (2026) | What happened |
|---|---|
| Oct 24 | Repository scaffolded for kickoff: package layout, runner, Hydra configs, CI |
| Oct 25 | Kickoff meeting |
| Oct 27 | Reorganized into Study A and Study B pods; import path hardened |
| Nov 2–3 | Repo audit before task assignment; broken first-run commands fixed |
| Nov 10 | Five intro notebooks merged (environment, replay, stall detection, trace schema, effect estimation); calibration gate built |
| Nov 11 | Scale cut to fit a club budget: 200 tasks, not 500. Design unchanged, only sample sizes |
| Nov 11–15 | Per-token serving chosen (DeepInfra) over a rented GPU. Calibration passed: **58% success** at `medium` @ 300 steps, inside the 40–70% target. Collection notebooks built and handed to pods |
| Nov 19 | **Preregistration finalized**, before any main collection |
| Nov 19–23 | Collection goes live. the risk baseline collects Study A set 1 (67 tasks, $1.80) — the first real finding: no arm helps on average |
| Nov 28 | Study B set 3 collected. A **seed bug** that made every run intervene at the same two steps was caught and fixed; one collected set was discarded |
| Nov 29–30 | **Both benchmarks complete:** Study A 200/200 tasks, Study B 200/200 runs, **$6.85** of a $25 cap. Training notebooks shipped |
| Nov 30 | the excursion model's excursion analysis merged (PR #10). the canonical run's TARNet and policy notebooks complete. Results pipeline automated. **Ground-truth slice complete**: 600/600 continuations |
| Dec 1 | set 2's meta-learners merged (PR #12). set 1's and the OPE model's notebooks run as lead stand-ins. **H4 resolves for the first time.** All six notebooks done |
| Dec 2 | Final presentation |

---

## 3. The benchmark we built

### The core mechanism: exact checkpoint-and-replay

The environment is **TextWorld** (`medium` difficulty, 300-step budget, 200 generated tasks). The
agent is a ReAct loop over **Mistral-Small-24B-Instruct**, sampled at temperature 0.7.

The enabling piece is **exact replay**: re-applying an action prefix restores any earlier state
byte for byte. That makes it possible to clone one run and play several interventions from the
identical state, so both sides of τ are observed, which never happens in deployment. Replay
exactness was verified across 5 games and 9 prefix depths on text, score, win flag and the full
list of admissible commands.

### Interventions

| Arm | What it does |
|---|---|
| **T0 continue** | Nothing — the control |
| **T1 reflect** | Inserts one frozen "pause and reflect" message. It may mention "the goal" and "recent progress" but never names an object, room, direction or subgoal (enforced by 15 tests) |
| **T2 rollback** | Rewinds the environment 3 steps by exact replay *and* truncates the agent's memory to match |

Outcomes are decided by the environment only, never by an LLM or a person.

### Three datasets, three designs

All three draw from the **same 200-task pool**, so differences between them come from design, not
from which problems each was handed.

| | Study A — paired branching | Study B — micro-randomized trial | Ground-truth slice |
|---|---|---|---|
| **Question it answers** | Effect at a specific state | Effect by *timing* and context | The *known* effect at a state |
| **Design** | Clone each run at 2 branch points; play all 3 arms from the identical state, 1 seed each | Full runs; every 3rd step, intervene with p = 0.15 (cap 2 per run), probability recorded | 40 held-out states; all 3 arms, **5 seeds each** |
| **Collected** | 200 tasks · 396 branch points · 1,388 outcomes · 170,311 trace rows | 200 runs · 12,706 decision points · 38,212 trace rows | 40 states · 600 continuations |
| **Validation** | Every branch point carries all 3 arms | Observed intervention rate **14.75%** vs a designed 15% (z = −0.34); zero missing probabilities | 0 of 40 states overlap Study A |
| **Cost** | $6.85 for A and B combined | | $2.47 |

**Total collection spend: $9.32** against a $25 provider cap. Re-running collected work costs
nothing on the lead's machine, where every model response is cached.

### Two properties of the data that shape every result

1. Only 95 of 396 Study A branch points are discordant, meaning the arms ended differently. The other
   301 ended the same way under all three arms and carry no information about which arm to pick.
   The effective sample for learning is 95, not 396.
2. **Only 2,319 of 12,706 Study B decision points are usable.** Once a run spends its 2
   interventions, every later decision point has a 100% probability of "continue", so no
   counterfactual exists there. 342 of the usable points were treated.

---

## 4. How everything is measured

Every number in this report is one of six quantities. Each is defined here with how it is
computed and how to read it, so that the results sections can be followed without guessing what a
column means.

### The effect of intervening, written tau

For a single state in a run, tau is the probability the agent succeeds if we interrupt minus the
probability it succeeds if we leave it alone. We compute it by cloning the run at that state,
playing one continuation where nothing happens and one where the intervention happens, and
subtracting the outcomes. A tau of +1 means the intervention turned a failure into a success, -1
means it turned a success into a failure, and 0 means the outcome was the same either way.

This is the quantity a selective supervisor needs, and the reason the benchmark exists. In a live
run you see only one of the two outcomes, because you either interrupt or you do not. Cloning is
what makes both observable.

### Average treatment effect

The mean of tau over all 396 branch points, reported in percentage points of success rate. It
answers whether an intervention helps on average, which is the question a blanket policy asks. An
average near zero can mean either that nothing happens or that large opposite effects cancel, so
it is never reported alone.

### Rescue and harm counts

A rescue is a state where the run failed under no intervention and succeeded under the
intervention. A harm is the reverse. We count them by comparing the two continuations at each
cloned state. These two numbers separate the two ways an average can be near zero, and they are
the direct test of H1.

### Lift, the H2 metric

Lift measures whether a model can rank states, not whether its predictions are numerically
accurate. We take the 25% of states the model scores highest for predicted benefit, average the
true tau among them, and subtract the average true tau across all states. A model that ranks well
concentrates the high-tau states in its top slice and scores a positive lift. A model that
predicts the same value everywhere cannot concentrate anything and scores zero by construction,
which is why the comparison baseline is zero rather than another model's score.

the excursion model uses the top 20% rather than 25%, so its lift is not directly comparable
with the other three.

### Policy value, the H4 metric

The success rate we would expect if a given supervisor's decisions were followed. We estimate it
from the logged Study B runs by inverse-probability weighting: each decision point is reweighted
by one divided by the probability that the arm actually taken was chosen, which corrects for the
fact that interventions were randomized rather than chosen by the supervisor being scored. This
lets several supervisors be compared on the same logged data without collecting new runs for
each.

The values reported here are inverse-probability weighted, not doubly robust, although the
preregistration specified doubly robust estimation and the leaderboard field is still named
`dr_value`.

### Error against known effects, not computed

PEHE and MAE tau measure how close a model's predicted tau is to the true tau at each state,
using the ground-truth slice where five seeds per arm make the true value knowable. This is the
only per-state accuracy test the design allows. It was not computed; see Section 9.

### Three rules applied to every estimate

Intervals resample whole tasks rather than individual rows. A task contributes several correlated
branch points, so resampling rows would produce intervals that are too narrow and overstate
confidence. Splits are by task for the same reason.

A point estimate without an interval is reported as untested. This was registered as an amendment
on 2026-11-30, after a submitted model with a lift of +0.025 was being read as a success when that
value sat 0.70 standard deviations into its own permutation null. A lift counts as evidence only
when its task bootstrap interval excludes zero.

Differences between two policies use a paired interval. Both policies are scored on the same
decision points, so their values move together. Treating them as independent inflates the
standard error of the gap roughly thirtyfold, from about 0.002 to about 0.065, which would report
a real difference as noise.

One further note on H4. The comparison is defined at a matched token budget, which we achieve by
conditioning on the tokens each continuation actually used rather than by capping spend during
the run. A cap was considered and rejected: it would have truncated 23 to 26% of reflect and
rollback continuations partway through, changing what those arms mean.

### What would have falsified each hypothesis

These were fixed before collection, so that a negative result counts as an answer. H1 fails if
intervening harms none of the runs that would have succeeded. H2 fails if no model beats the
constant-effect baseline on lift. H3 fails if the effect is flat across stall lengths. H4 fails if
no policy beats risk-threshold at matched tokens.

---

## 5. Results I — what the benchmark measured directly

### Blanket intervention does not help

Pooled over 396 branch points, with intervals that resample whole tasks:

| Arm | Effect on success | 95% CI (task bootstrap) |
|---|---|---|
| T1 reflect | **−2.5 pts** | [−6.4, +1.5] |
| T2 rollback | **−3.0 pts** | [−7.1, +1.3] |

Neither interval excludes zero. Intervening at every opportunity is, at best, useless.

### But the average hides large effects in both directions

| | T1 reflect | T2 rollback |
|---|---|---|
| **Rescues** — failed under T0, succeeded under the arm | 28 (13.0% of T0 failures) | 29 (13.5% of T0 failures) |
| **Harms** — succeeded under T0, failed under the arm | 38 (21.0% of T0 successes) | 41 (22.7% of T0 successes) |
| **Net** | −10 | −12 |

Across either arm, 39 states were rescued and 56 harmed. Interventions change outcomes often,
but they break runs that would have succeeded more often than they save runs that would have
failed. That is exactly the "sleeping dog" cell, measured.

### An independent replication agrees

The ground-truth slice replays 40 states that Study A never saw, 5 times per arm, so each state's
effect is an average rather than a single coin flip.

| | Study A | Ground truth | Ground-truth 95% CI | Agrees |
|---|---|---|---|---|
| T1 reflect | −0.025 | −0.075 | [−0.150, +0.000] | yes |
| T2 rollback | −0.030 | −0.060 | [−0.141, +0.021] | yes |

Two designs with different state selection, seed structure and sample size agree on sign and
magnitude. Arm-level success in the slice: continue 39.0%, reflect 31.5%, rollback 33.0%.

This also sets up the modelling phase. A near-zero *average* with real per-state spread (the
slice's τ ranges from −0.80 to +0.60) is exactly the regime where intervening *selectively* could
pay off and a blanket rule cannot.

---

## 6. Results II — what the trained models established

### Did training the models accomplish anything?

Yes, and the clearest result came from the model that was only meant to be the comparison
baseline. set 1's risk model established the project's central mechanism. Trained on the agent's
trace, it predicts failure at an AUC of 0.828. Given the same features and the same
cross-validation folds, its scores correlate with the measured benefit of intervening at -0.032.
One target is learnable and the other is not, which is a positive finding rather than a null.

The four models aimed at benefit produced a weaker second result. All of them recovered the
average effect to within a few thousandths of the measured value, so they are working models
rather than broken ones. None of them could rank states better than chance: every lift interval
spans zero. Two unrelated families reached that same conclusion, a neural TARNet and a classical
X-learner, which makes the absence of ranking ability a property of the design at this sample
size rather than one member's fit.

The training phase did not produce a working selective supervisor, and it measured why. Roughly
95 states carry usable information, each observed once, against effects of 2.5 to 3 percentage
points that would need about 4 points of resolution to detect.

### How the phase was organized

All six members trained on the **same pooled data** and differed by **model**, so results land on
one comparable leaderboard. Splitting 396 branch points across members would have left ~130 each,
too few to fit anything. Every notebook imports one shared, tested feature module (17 behavioural
features, 41 tests), so six people could not drift into six incomparable designs.

### What each model found

| Member | Study | Model | Key result |
|---|---|---|---|
| **the risk baseline** *(lead stand-in)* | A | LightGBM **risk** baseline | AUC **0.828** predicting failure; corr(risk, τ) = **−0.032**; ranking by risk gives lift **−0.056** [−0.129, +0.010] |
| **the meta-learner** | A | EconML T- and X-learner | Recovers the average within 0.002; lift +0.015 [−0.053, +0.083] |
| **the lead** | A | PyTorch TARNet (3-head neural net) | Recovers the average; lift +0.025 [−0.051, +0.096], 0.70 permutation-null SDs |
| **the excursion model** | B | Excursion-effect regression | Timing interaction −0.22 log-odds/SD (z = −1.60) — opposite sign to H3 |
| **the OPE model** *(lead stand-in)* | B | IPW off-policy evaluation | Risk-threshold policy value 0.381 [0.290, 0.472] — the H4 baseline |
| **the lead** | B | Policy comparison + Qini | Uplift-greedy 0.379 vs risk-threshold 0.381 vs never-intervene 0.383 |

**"Lift"** is the mean true effect among the 25% of states a model ranks highest (20% for the excursion model's
excursion model), minus what a model that cannot rank gets in any slice. Every lift carries a 95% interval that resamples whole
tasks; a lift counts as evidence only if that interval excludes zero.

### The result that matters most comes from the *baseline*

set 1's risk model is the comparison every other notebook exists to beat, and it produced the
project's strongest finding:

- It predicts **failure** well: out-of-fold AUC **0.828**.
- It predicts **benefit** not at all: correlation with the true effect **−0.032**.
- Its riskiest quartile has a *worse* mean effect (**−0.081**) than everything else (**−0.007**).

Same features, same folds, same model class: one target is learnable, the other is not. A
supervisor built on this model would aim its interventions at states where, if anything, they do
more harm than average. The risk-ranked lift's interval still includes zero, so "no better than
random" is the firm claim and "worse" is the direction.

### Two independent model families reach the same null

TARNet (neural, one shared trunk with a head per arm) and the X-learner (classical,
random-forest bases) both recover the average effect to within a few thousandths, and neither
ranks states better than chance. That two unrelated approaches agree makes "no ranking ability at
this sample size" the pod's finding, not one model's failure.

---

## 7. Results by hypothesis

| | Verdict | Evidence |
|---|---|---|
| **H1** | **Supported** (Study A) | Harms exceed rescues for both arms (38 vs 28, 41 vs 29); 21–23% of would-have-succeeded states are broken by intervening. Risk targeting is anti-aligned with benefit (r = −0.032; risk-ranked lift −0.056). The negative average effect is replicated by the ground-truth slice |
| **H2** | **Not supported — underpowered** | 4 of 4 estimators have a lift interval spanning zero (+0.107, +0.025, +0.015, −0.056). Preregistered as reported *underpowered*, not as absence of heterogeneity |
| **H3** | **Not supported** | The intervention × stall interaction is −0.22 log-odds/SD (z = −1.60), the **opposite** sign to H3. Exploratory Study A split agrees: reflect −0.4 pts before the median branch step, −6.6 pts after |
| **H4** | **Not supported — underpowered** | Uplift-greedy 0.379 vs risk-threshold 0.381 at matched budgets (143,928 vs 143,718 tokens): gap −0.002, paired 95% CI [−0.007, +0.002]. Minimum detectable gap ≈ 4.0 pts |

---

## 8. Interpretation

### What the project established

**The standard way to build a supervisor is aimed at the wrong target.** This is H1, and it is the
one result that does not depend on reading a null charitably. Interventions change outcomes in about
a quarter of states (95 of 396), in both directions, and the states a failure predictor flags are not the ones
where intervening helps, and if anything they are the ones where it hurts most. A supervisor that
triggers on predicted failure is optimizing the wrong quantity.

**Blanket intervention is not a safe default.** Paired branching and the independent replication
both find that reflecting or rolling back costs a few points of success rather than adding them.
The randomized-timing study finds no reliable average effect in either direction (+3.6 pts,
SE 3.2, in the excursion model's excursion model). No design found a blanket benefit.

**Late intervention looks *worse*, not better.** H3 predicted that stepping in after the agent
stalls would help most. The data point the other way in both studies. One plausible reading: by
the time a run is visibly stuck, it is usually a lost cause, while early-run states are more often
sleeping dogs. This is a pattern, not a confirmed mechanism.

### Why H2 and H4 are "underpowered", not "refuted"

This distinction is the honest core of the report.

- **The effects being hunted are small.** True per-arm effects measured here are 2.5–3 points.
- **The design can only see about 4 points.** Study B's minimum detectable policy gap at 80% power
  is ≈ 4.0 points, so it is underpowered by roughly 1.5× for its own target.
- **Study A's labels are coin flips.** With one seed per state and arm, each state's τ is −1, 0 or
  +1. Only 95 of 396 states carry any signal, so learning which states benefit has little to work
  with.

So "no model beats the baseline" means *this design cannot resolve the difference*, not *selective
intervention does not work*. The preregistration committed to that reading before any data
existed.

### A correction made during the analysis

An earlier argument said per-state effects were impossible to learn because observed Var(τ) =
0.166 sat below a "noise floor" of 0.494. That floor assumes the arms are independent. They are
not: all three start from the same state, and their outcomes correlate at **0.664**, which
accounts for the whole gap. The effect *given the features* remains a fair target. H2 therefore
stayed on its preregistered test instead of moving to a post-hoc subgroup analysis.

---

## 9. Limitations

- **Small by design.** Scale was set for a club budget. The preregistration names this.
- **One seed per state in Study A** limits per-state learning (Section 8).
- **The 2-intervention cap wastes 82% of Study B's rows** and leaves late, high-stall states rarely
  randomized, which is the cell H3 needed most.
- **Run outcomes are noisy.** A set-1 replication found 19 of 67 tasks (28%) changed outcome
  between runs with identical code.
- **Policy values are IPW, not doubly robust**, and rescue/harm rates cannot be computed for Study B
  policies because each run observes only one arm.
- **One environment, one model.** TextWorld with Mistral-Small-24B; nothing here is shown to
  transfer to other agents or tasks.
- **Plan text was never logged**, so features that might separate saveable from lost-cause runs
  (did the agent change its plan?) were unavailable.
- **Planned but not built:** the LLM-critic supervisor (so H4 compares against risk-threshold
  only), the doubly robust policy tree, and the LangGraph supervisor package. Estimators have not
  yet been scored against the ground-truth slice (PEHE).

---

## 10. What we would do next

In priority order, each grounded in a measured limit above:

1. **More seeds per state, not more tasks.** the excursion model, the meta-learner and the lead reached this independently from
   three different models. Five seeds on 160 states costs about the same as 800 single-seed states and
   turns each label from a coin flip into an estimate.
2. **Trigger decision points on stall conditions** (say, 3 repeated actions with no score change)
   instead of every third step, and raise the intervention cap, so randomization lands where H3
   asks its question.
3. Score all estimators against the ground-truth slice. The data is collected; only the
   scoring remains.
4. **Log the agent's reasoning text**, so models can use plan changes as a feature.
5. **Add the LLM-critic baseline** to complete H4 as originally specified.

---

## 11. Reproducibility and provenance

| What | Where |
|---|---|
| Live results table, regenerated automatically on every merge | [`results/RESULTS.md`](RESULTS.md) |
| Leaderboard rows (each carries the git commit that produced it) | `results/leaderboard/*.jsonl` |
| Collected data, per member set | `results/study-a/set-*/`, `results/study-b/set-*/` |
| Ground-truth slice | `results/ground-truth/outcomes.jsonl` |
| The six training notebooks, executed | `pods/study-{a,b}/training/` |
| Each member's written answers | `pods/study-{a,b}/notes/` |
| Preregistration and its dated amendments | `docs/preregistration.md` (private) |

- **All six training notebooks execute end to end from a clean clone**, with outputs cleared, in a
  fresh kernel and with no local data. Pooled data rebuilds itself on first run.
- **Every headline number was reproduced independently** before it was accepted, including each
  merged member's results to four decimal places.
- **Quality gates:** 488 automated tests passing, lint clean, CI and the results workflow green on
  `main`.
- **Leaderboard rows are validated** on every pull request and on every merge; a malformed row
  (a percentage where a share belongs, a policy value without its token cost, no commit) is
  rejected with the field and the fix named.

### Disclosure: two notebooks are lead stand-ins

set 1's and the OPE model's notebooks were run by the lead on 2026-12-01 so the results would be complete
for the presentation. Their rows are submitted as **`risk-baseline (stand-in)`** and **`ope (stand-in)`**, not
under their names. Their notes files carry `-LEAD-STANDIN` in the filename and say so in the first
line, and the results table marks those slots "lead stand-in". If either member runs their own
notebook, both rows appear side by side and can be compared.

### Engineering lessons worth carrying forward

- **A bug that raises no error is the dangerous kind.** The seed bug made every Study B run
  intervene at the same two steps, turning a randomized trial into a fixed rule. Every structural
  check passed. It was caught by asking whether the randomization *varied*, not whether the rows
  were well formed.
- **"It ran" is not "it's correct".** A scaffold told members to use a classifier where EconML needs
  a regressor; the X-learner collapsed to one value for all 396 states and its check still passed.
  The fix asserts the property (more than 10 distinct effects), not that the code executed.
- **Verify the way the real user runs it.** Notebooks that "ran" inside a test harness failed from
  a clean checkout. The standard became: committed file, outputs cleared, fresh kernel, clean
  clone.
