# Study A (branching) — design doc

> **Draft — Task Set 2 (A6).** Pod A writes this; the lead reviews and approves it. Fill in every
> section; leave a question marked **OPEN** rather than guessing. The template and guidance are
> in [README.md](README.md).

## Facts already established — do not re-derive these

These come from intro week and from calibration. Build on them; if you think one is wrong, say
so in section 10 rather than quietly assuming something else.

| Fact | Source | Why it matters here |
|---|---|---|
| Replay is **exact** at prefix lengths 3, 5, 10, 20 across 3 games — text, score, step and admissible-command set all match | intro nb 02 | Study A's checkpoint mechanism is sound. This is your foundation. |
| Random agent win rate at `easy @ 30` was **0.0 on every episode and seed** | intro nb 01 | that operating point makes every effect exactly 0 by construction |
| The calibrated cell is **`medium` @ 300 steps**; random-agent floor 0.15 | [calibration.md](calibration.md) | every size and budget in this doc is relative to a ~300-step run |
| Winning episodes finish around **step 170–220**; losing ones run to the cap | calibration sweep | a "late" branch point needs steps left after it |
| Difference-in-means got the **wrong sign** on both arms with 6,000 rows | intro nb 05 | your section 6 must take power seriously, not assume n is enough |
| `easy @ 300` gives the random agent **0.65** | calibration sweep | do not use `easy`: a real agent saturates and nothing can be rescued |

## 1. The question

## 2. What we measure

## 3. Units and randomization

> Say what one unit is, and where the two branch points fall in a ~300-step run. A9's sweep
> gives you the distribution; state the minimum run length that can supply two valid points and
> what Study A does with runs shorter than that.

## 4. Interventions

> T0/T1/T2. Say how the token budget is kept equal across arms — an arm that gets more tokens
> has an unfair advantage and the comparison stops being about the intervention.

## 5. What gets logged

> Which [trace-schema](../../src/si/data/schema.py) fields you need. A missing field is an
> `interface-change` request to the schema owner, not something to work around.

## 6. Sizes and compute

> Target is ~3,000 continuations plus a ~1,700-continuation ground-truth subset. Check that
> against `si.serving.estimate_tokens` and say what it costs in GPU-hours. Intro nb 05 is the
> warning: state the smallest effect this design can actually detect.

## 7. How it uses the codebase

> `make_env`, `env.replay`, the agent, the model client, the runner, the schema, `use_dataset`
> — and the new functions you will write, with signatures. `src/si/studies/study_a.py` already
> holds the agreed contract.

## 8. Pseudocode

## 9. Tests

> How you know the study code is correct *before* any real data exists.

## 10. Risks and open questions

> What could go wrong, and what you need the lead to decide.
