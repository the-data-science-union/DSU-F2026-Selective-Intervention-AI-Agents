# Final Report — Selective Intervention for AI Agents

**DSU Fall 2026 club project** · Research lead: Om Phadke · Members: Ved, Sahil, Mili, Shravani
**Status as of 2026-12-01:** collection complete, all six training notebooks complete, results validated

---

> ## The verdict
>
> **Predicting that an agent will fail is not the same as knowing when to step in — and on this
> benchmark, the two are unrelated.**
>
> A model trained on the agent's trace predicts failure well (**AUC 0.828**), yet its risk score
> is uncorrelated with the actual benefit of intervening (**r = −0.032**). Sending interventions to
> the riskiest states does no better than intervening at random — if anything, slightly worse. Underneath a near-zero
> average sit **39 rescues and 56 harms** across 396 cloned states: stepping in saves some runs
> and breaks others, and the two nearly cancel.
>
> No blanket intervention helps: in the paired study, reflect changes success by **−2.5 points**
> and rollback by **−3.0 points**, with both intervals spanning zero, and an independent 40-state
> ground-truth replication agrees in sign and size. Whether a *learned* supervisor can find the saveable
> runs is **not yet resolvable**: four estimators and a matched-budget policy comparison all
> land inside the noise. The design can detect effects of about 4 points; the effects it is
> looking for are 2.5–3 points.
>
> **What this means:** the field's default — trigger on predicted failure — is the wrong target,
> and this project measured why. Telling the saveable runs apart most likely needs more repeated
> runs per state, not a better model.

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
*sleeping dogs*. The goal was a supervisor that predicts the **benefit of intervening** —
τ(state) = P(success | intervene) − P(success | continue) — and acts only where τ is positive.

### The four preregistered hypotheses

Fixed on 2026-11-19 in `docs/preregistration.md`, **before any main collection run**, with the
rule that negative results are reported as findings.

| | Hypothesis | Evidence planned |
|---|---|---|
| **H1** | A risk-threshold supervisor helps less than expected, because it also harms runs that would have succeeded | Study A: rescue and harm rates |
| **H2** | Effects vary by state, and models estimate them better than a constant-effect baseline | Qini on held-out tasks; error vs the ground-truth slice |
| **H3** | Interventions help more after looping or stalling than very early in a run | Study B: excursion effects |
| **H4** | A benefit-targeting policy beats a risk-threshold policy at the same token budget | Off-policy evaluation at a matched budget |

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
| Nov 19–23 | Collection goes live. Ved collects Study A set 1 (67 tasks, $1.80) — the first real finding: no arm helps on average |
| Nov 28 | Study B set 3 collected. A **seed bug** that made every run intervene at the same two steps was caught and fixed; one collected set was discarded |
| Nov 29–30 | **Both benchmarks complete:** Study A 200/200 tasks, Study B 200/200 runs, **$6.85** of a $25 cap. Training notebooks shipped |
| Nov 30 | Mili's excursion analysis merged (PR #10). Om's TARNet and policy notebooks complete. Results pipeline automated. **Ground-truth slice complete**: 600/600 continuations |
| Dec 1 | Sahil's meta-learners merged (PR #12). Ved's and Shravani's notebooks run as lead stand-ins. **H4 resolves for the first time.** All six notebooks done |
| Dec 2 | Final presentation |

---

## 3. The benchmark we built

### The core mechanism: exact checkpoint-and-replay

The environment is **TextWorld** (`medium` difficulty, 300-step budget, 200 generated tasks). The
agent is a ReAct loop over **Mistral-Small-24B-Instruct**, sampled at temperature 0.7.

The enabling piece is **exact replay**: re-applying an action prefix restores any earlier state
byte for byte. That makes it possible to clone one run and play several interventions from the
identical state — so *both* sides of τ are observed, which never happens in deployment. Replay
exactness was verified across 5 games and 9 prefix depths on text, score, win flag and the full
list of admissible commands.

### Interventions

| Arm | What it does |
|---|---|
| **T0 continue** | Nothing — the control |
| **T1 reflect** | Inserts one frozen "pause and reflect" message. It may mention "the goal" and "recent progress" but never names an object, room, direction or subgoal (enforced by 15 tests) |
| **T2 rollback** | Rewinds the environment 3 steps by exact replay *and* truncates the agent's memory to match |

Outcomes are decided **by the environment only** — never by an LLM or a person.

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

1. **Only 95 of 396 Study A branch points are discordant** — the arms ended differently. The other
   301 ended the same way under all three arms and carry no information about which arm to pick.
   The effective sample for learning is 95, not 396.
2. **Only 2,319 of 12,706 Study B decision points are usable.** Once a run spends its 2
   interventions, every later decision point has a 100% probability of "continue", so no
   counterfactual exists there. 342 of the usable points were treated.

---

## 4. What the benchmark measured directly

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

Across either arm: **39 states rescued, 56 harmed.** Interventions do change outcomes — often —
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

## 5. The training phase

All six members trained on the **same pooled data** and differed by **model**, so results land on
one comparable leaderboard. Splitting 396 branch points across members would have left ~130 each,
too few to fit anything. Every notebook imports one shared, tested feature module (17 behavioural
features, 41 tests), so six people could not drift into six incomparable designs.

### What each model found

| Member | Study | Model | Key result |
|---|---|---|---|
| **Ved** *(lead stand-in)* | A | LightGBM **risk** baseline | AUC **0.828** predicting failure; corr(risk, τ) = **−0.032**; ranking by risk gives lift **−0.056** [−0.129, +0.010] |
| **Sahil** | A | EconML T- and X-learner | Recovers the average within 0.002; lift +0.015 [−0.053, +0.083] |
| **Om** | A | PyTorch TARNet (3-head neural net) | Recovers the average; lift +0.025 [−0.051, +0.096], 0.70 permutation-null SDs |
| **Mili** | B | Excursion-effect regression | Timing interaction −0.22 log-odds/SD (z = −1.60) — opposite sign to H3 |
| **Shravani** *(lead stand-in)* | B | IPW off-policy evaluation | Risk-threshold policy value 0.381 [0.290, 0.472] — the H4 baseline |
| **Om** | B | Policy comparison + Qini | Uplift-greedy 0.379 vs risk-threshold 0.381 vs never-intervene 0.383 |

**"Lift"** is the mean true effect among the 25% of states a model ranks highest (20% for Mili's
excursion model), minus what a model that cannot rank gets in any slice. Every lift carries a 95% interval that resamples whole
tasks; a lift counts as evidence only if that interval excludes zero.

### The result that matters most comes from the *baseline*

Ved's risk model is the comparison every other notebook exists to beat, and it produced the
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

## 6. Results by hypothesis

| | Verdict | Evidence |
|---|---|---|
| **H1** | **Supported** (Study A) | Harms exceed rescues for both arms (38 vs 28, 41 vs 29); 21–23% of would-have-succeeded states are broken by intervening. Risk targeting is anti-aligned with benefit (r = −0.032; risk-ranked lift −0.056). The negative average effect is replicated by the ground-truth slice |
| **H2** | **Not supported — underpowered** | 4 of 4 estimators have a lift interval spanning zero (+0.107, +0.025, +0.015, −0.056). Preregistered as reported *underpowered*, not as absence of heterogeneity |
| **H3** | **Not supported** | The intervention × stall interaction is −0.22 log-odds/SD (z = −1.60), the **opposite** sign to H3. Exploratory Study A split agrees: reflect −0.4 pts before the median branch step, −6.6 pts after |
| **H4** | **Not supported — underpowered** | Uplift-greedy 0.379 vs risk-threshold 0.381 at matched budgets (143,928 vs 143,718 tokens): gap −0.002, paired 95% CI [−0.007, +0.002]. Minimum detectable gap ≈ 4.0 pts |

---

## 7. Interpretation

### What the project established

**The standard way to build a supervisor is aimed at the wrong target.** This is H1, and it is the
one result that does not depend on reading a null charitably. Interventions change outcomes in about
a quarter of states (95 of 396), in both directions, and the states a failure predictor flags are not the ones
where intervening helps — if anything, they are the ones where it hurts most. A supervisor that
triggers on predicted failure is optimizing the wrong quantity.

**Blanket intervention is not a safe default.** Paired branching and the independent replication
both find that reflecting or rolling back costs a few points of success rather than adding them.
The randomized-timing study finds no reliable average effect in either direction (+3.6 pts,
SE 3.2, in Mili's excursion model). No design found a blanket benefit.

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

## 8. Limitations

- **Small by design.** Scale was set for a club budget. The preregistration names this.
- **One seed per state in Study A** limits per-state learning (Section 7).
- **The 2-intervention cap wastes 82% of Study B's rows** and leaves late, high-stall states rarely
  randomized — the cell H3 needed most.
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

## 9. What we would do next

In priority order, each grounded in a measured limit above:

1. **More seeds per state, not more tasks.** Mili, Sahil and Om reached this independently from
   three different models. Five seeds on 160 states costs about the same as 800 single-seed states and
   turns each label from a coin flip into an estimate.
2. **Trigger decision points on stall conditions** (say, 3 repeated actions with no score change)
   instead of every third step, and raise the intervention cap, so randomization lands where H3
   asks its question.
3. **Score all estimators against the ground-truth slice** — the data is collected; only the
   scoring remains.
4. **Log the agent's reasoning text**, so models can use plan changes as a feature.
5. **Add the LLM-critic baseline** to complete H4 as originally specified.

---

## 10. Reproducibility and provenance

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

Ved's and Shravani's notebooks were run by the lead on 2026-12-01 so the results would be complete
for the presentation. Their rows are submitted as **`om-for-ved`** and **`om-for-shravani`**, not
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
