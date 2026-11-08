"""Study drivers: branching (Study A), micro-randomized (Study B) and the ground-truth subset.

`study_a.py` is owned by Pod A and `study_b.py` by Pod B. The trace schema both write into is
owned by one named member of Pod A, as a second hat. The signatures in each module are the
pod's API contract, agreed in its design doc (`guide/studies/study-{a,b}.md` section 7) before
the bodies are written.

Due: ~10% dry runs in Week 4; collection in Weeks 5-6.
"""
