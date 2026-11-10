# Stall detection — deciding when an agent is stuck

**Task S4. Owner: one named member of Pod B. Reviewed by Pod A. Due: Week 4.**

Shared code, used by both studies. Lives in `src/si/studies/stalls.py`.

## Why this exists

Intro notebook 03 built the obvious detector — "the score has not risen for `k` steps" — and
measured how often it fires:

| `k` | fires on |
|---|---|
| 2 | 96% of moves |
| 3 | **93%** of moves |
| 5 | 86% of moves |
| 10 | 69% of moves |

Stuck stretches averaged **26.9 moves out of a 30-move episode**. One continuous stretch per
episode, in all 20 episodes.

A detector that fires on nearly every move carries no information. It cannot distinguish a
stuck run from a healthy one, so it cannot select moments worth intervening at.

The cause is in the same notebook: **the score moved in 1 of 20 episodes.** TextWorld pays out
at the end of a multi-step quest, so for almost every step of almost every run the score is flat
whether the agent is doing well or not. A flat score is the normal case, not a symptom.

The member who ran it reached the right conclusion without being prompted:

> "Raw score fails due to extreme reward sparsity — 95% of episodes never scored, making
> flatlines ambiguous between valid exploration and stuck loops. Instead, score tracking should
> be augmented with state-based signals: action repetition, room trajectory history, and shifts
> in available commands."

S4 is that conclusion turned into code. The design is already decided; your job is to implement
and tune it.

## Why both pods care

Study A picks branch points. Study B picks decision points. Both want moments where an
intervention could plausibly change the outcome.

If "stuck" means "93% of all moves", both studies are effectively sampling at random — and the
project's central claim, that **when** you intervene matters, becomes untestable because the
trigger carries no signal. That is why this is shared code on the critical path, not a
nice-to-have inside one pod.

## The signals

All six are in `StallSignals`. Each is computable from the step history alone, with **no model
call** — Study B evaluates one at every decision point, so cost matters.

| signal | what it catches |
|---|---|
| `steps_since_progress` | the intro-week signal. Kept — it's meaningful on the rare runs that do score. |
| `repeated_actions` | repeats of the most-frequent action in the window. Catches `look`, `look`, `look`. |
| `unique_actions_in_window` | a collapsing value means the agent is narrowing onto a loop. |
| `revisit_count` | times the current room was entered before. Catches pacing between two rooms. |
| `invalid_action_rate` | share of actions the parser rejected. Catches flailing. |
| `admissible_overlap` | share of legal commands also legal one step ago. Near 1.0 for many steps means the world is not changing. |

## The acceptance test is a firing rate

Not a unit test. From the same 20 easy episodes notebook 03 used, your detector must fire on
**10–30% of moves**.

- **Above 40%** — not selective enough. You have rebuilt the score-only rule with extra steps.
- **Below 5%** — too rare. Study B will not reach its target number of decision points.

```python
from si.studies.stalls import firing_rate

print(firing_rate(episodes))  # must land in 0.05 - 0.40, target 0.10 - 0.30
```

`tests/test_stalls.py::test_fires_far_less_than_the_score_only_rule` is the gate. Every test in
that file is `xfail` right now; they are the specification, written before the code so the
target cannot move afterwards. **You are done when they pass.**

## Rules the tests enforce

- **A flat score alone must not fire.** An agent exploring productively — new rooms, varied
  actions — has a flat score for most of a run. This is the central lesson.
- **Repetition fires.** The same action 8 times is stuck.
- **Room looping fires.** `go east`, `go west`, `go east`, `go west` is stuck.
- **A short history never fires.** Below one window there isn't enough evidence.
- **Recent progress clears the flag.** A score that just rose means the agent is getting
  somewhere, whatever came before.

## How to work

1. Read `src/si/studies/stalls.py` and `tests/test_stalls.py`. The contracts are fixed.
2. Implement `compute_signals` first and check it on real episodes — it is pure bookkeeping.
3. Implement `is_stuck` on top of it. Require **positive evidence** of unproductive behaviour,
   not merely the absence of score movement.
4. Sweep your thresholds with `firing_rate` until you land in the band.
5. Plot the flagged moves over the score, as notebook 03 did, and eyeball whether the shading
   lands where a human would say the agent is stuck. A rate in the band with nonsense timing is
   not done.
6. Record the thresholds you chose and your firing rate in section 5 of `study-b.md`, and tell
   Pod A — Study A's branch-point selection depends on it.

## Watch for

- **Don't tune on the final data.** Tune on the 20 intro episodes, then freeze the thresholds
  before collection. Tuning a trigger on the data you then analyse invalidates the analysis.
- **`easy` tasks are not the target tier.** Calibration points at `medium @ 300`
  ([`calibration.md`](calibration.md)). Re-check your firing rate there once a budget is
  chosen — a 300-step episode has ten times the steps of the 30-step ones you tuned on, and the
  rate will move.
- **Interaction with the step budget.** At `max_steps=30` everything is stuck by any rule.
  Sanity-check against the pilot cell, not the intro default.
