# Study design docs

Each team writes a design doc before building its study, and the lead approves it. The approved
doc becomes the plan: if the study changes later, change the doc in the same PR.

- [study-a.md](study-a.md) — Study A (branching), written by Pod A
- [study-b.md](study-b.md) — Study B (micro-randomized), written by Pod B

Two shared docs, already written, that both pods must read first:

- [calibration.md](calibration.md) — **the gate.** Which tier and step budget both studies run
  at, and why intro week's `easy @ 30` produces a table of zeros. Nothing collects until a
  pilot clears this.
- [stall-detection.md](stall-detection.md) — why the score-only stall rule (93% firing rate) is
  being replaced, and what the replacement has to achieve. Task S4.

Also: [../compute.md](../compute.md) — how the model gets served and how you reach it. Nobody
needs their own GPU.

Write in plain language. Someone on the other team should be able to read it and understand what
you are doing and why.

## Template

1. **The question:** what this study finds out, in two or three sentences.
2. **What we measure:** the effect in one sentence, then the formula from
   [the project overview](../project-overview.md), with each symbol explained.
3. **Units and randomization:** what one "unit" is (a task? a branch point? a decision point?),
   what gets randomized, and with what probabilities.
4. **Interventions:** which arms (T0–T3), and how the token budget is kept equal across arms.
5. **What gets logged:** which [trace-schema](../../src/si/data/schema.py) fields you need, and
   any field that is missing. A missing field becomes an `interface-change` request.
6. **Sizes and compute:** the target numbers from the project overview, plus your own estimate.
7. **How it uses the codebase:** which existing pieces you call (`make_env`, `env.replay`, the
   agent, the model client, the runner, the schema, `use_dataset`) and which new functions you
   will write, with their signatures.
8. **Pseudocode:** the study loop in 15–30 lines.
9. **Tests:** what you will test, and how you will know the study code is correct *before* any
   real data exists.
10. **Risks and open questions:** what could go wrong, and what you need the lead to decide.
