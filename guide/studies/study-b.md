# Study B (micro-randomized) — design doc

> **Draft — Task Set 2 (B6).** Pod B writes this; the lead reviews and approves it. Fill in every
> section; leave a question marked **OPEN** rather than guessing. The template and guidance are
> in [README.md](README.md).

## Facts already established — do not re-derive these

These come from intro week and from calibration. Build on them; if you think one is wrong, say
so in section 10 rather than quietly assuming something else.

| Fact | Source | Why it matters here |
|---|---|---|
| The calibrated cell is **`medium` @ 300 steps**; random-agent floor 0.15 | [calibration.md](calibration.md) | a 300-step run has ~10x the decision points of intro week's 30-step run. This is in your favour. |
| Random agent win rate at `easy @ 30` was **0.0 on every episode and seed** | intro nb 01 | that operating point makes every effect exactly 0 by construction |
| Score-only stall detection fires on **93% of moves**; the score moved in **1 of 20 episodes** | intro nb 03 | a trigger that fires on everything carries no signal. Task S4 replaces it. |
| Difference-in-means got the **wrong sign** on both arms with 6,000 rows; error (0.024) exceeded the true effect (0.009) | intro nb 05 | your section 6 is the most important section in this doc |
| `rand_prob` was 1/3 everywhere in `sim-cate`, and feature means matched across arms to 3 decimals | intro nb 05 | this is what correct randomization looks like. Yours must be checkable the same way. |
| Deliberately rigging assignment moved the arm-2 estimate from −0.010 to −0.039 | intro nb 05 | the bias is silent. Nothing errors. Hence the `rand_prob` logging requirement. |

## 1. The question

## 2. What we measure

> This is a causal excursion effect, not a simple difference in means. Say which estimator and
> cite it (Boruvka et al., arXiv:1601.00237; binary outcomes arXiv:1906.00528).

## 3. Units and randomization

> One unit is one decision point. State the probability exactly, and say where it is logged.
> **`rand_prob` must be the probability the arm was actually drawn with** — a merely-close value
> makes every estimate non-causal and raises no error.

## 4. Interventions

> T1/T2 chosen at random when intervening. Say how the token budget stays comparable.

## 5. What gets logged

> Which [trace-schema](../../src/si/data/schema.py) fields, plus the S4 stall signals and the
> thresholds you froze. A missing field is an `interface-change` request.

## 6. Sizes and compute

> Target is ~600 full runs. With ~300-step runs and p=0.15 capped at 2 per run, work out the
> number of intervened decision points and the smallest effect you can detect. **If the
> standard error exceeds the effect you are chasing, say so here** — intro nb 05 is what that
> failure looks like, and it is a decision for the lead, not something to bury.

## 7. How it uses the codebase

> `make_env`, the agent, the model client, the runner, the schema, `use_dataset`, and
> `si.studies.stalls` — plus the new functions you will write, with signatures.
> `src/si/studies/study_b.py` already holds the agreed contract.

## 8. Pseudocode

## 9. Tests

> How you know the study code is correct *before* any real data exists. The logged-probability
> test in `tests/test_study_b.py` is the one the whole analysis rests on.

## 10. Risks and open questions
