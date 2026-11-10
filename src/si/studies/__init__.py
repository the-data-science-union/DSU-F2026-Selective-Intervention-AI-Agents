"""Study drivers: branching (Study A), micro-randomized (Study B) and the shared gates.

`study_a.py` is owned by Pod A and `study_b.py` by Pod B. The trace schema both write into is
owned by one named member of Pod A, as a second hat. The signatures in each module are the
pod's API contract, agreed in its design doc (`guide/studies/study-{a,b}.md` section 7) before
the bodies are written.

Two modules here are **shared**, because intro week showed both studies fail in the same way
without them:

- `calibration.py` -- picks the tier and step budget. Intro week measured a 0.0 success rate on
  easy@30 across every episode and seed, which makes every treatment effect exactly 0 while
  raising no error. Nothing collects data until a pilot clears this gate.
- `stalls.py` -- decides when an agent is stuck. The score-only rule fired on 93% of moves
  because the score moved in 1 of 20 episodes, so it cannot select moments worth intervening at.

Due: ~10% dry runs in Week 4; collection in Weeks 5-6.
"""

from si.studies import calibration, stalls, study_a, study_b

__all__ = ["calibration", "stalls", "study_a", "study_b"]
