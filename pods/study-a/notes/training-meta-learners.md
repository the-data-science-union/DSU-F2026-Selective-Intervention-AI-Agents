# Study A training notes (meta-learners): EconML meta-learners

1. What does your model actually predict?
My T-learner and X-learner predict tau, the change in success probability when the supervisor inserts a reflect message (T1) instead of letting the agent continue (T0). A failure-risk model ranks states by how likely the agent is to lose. A run can sit near certain failure yet stay unsaveable, and a struggling run can recover without help. Only a benefit estimate tells the supervisor where stepping in changes the outcome.

2. How many branch points carried any signal?
Only 95 of 396 branch points (24%) are discordant, meaning the three arms ended differently. In the other 301, all arms finished the same way and give the model nothing to learn from. Each per-state tau comes from a single seed and lands on -1, 0 or +1, so I trust the average and the rough ranking far more than any single state's estimate.

3. Did your model beat the constant-effect baseline?
No. Both learners recover the average effect out of fold: the T-learner gives -0.021 and the X-learner gives -0.023 against a measured ATE of -0.025. For ranking, the X-learner's top quarter by predicted benefit has a true mean tau of -0.010, the bottom quarter has -0.071, and a constant model gets -0.025. The top-25% lift of +0.015 has a task-resampled 95% interval of [-0.053, +0.083]. The interval crosses zero, so my model does not beat the constant-effect baseline, and under the preregistration this counts toward falsifying H2. The gap between top and bottom quarters points in the right direction, though at this sample size it could easily be noise.

4. What would you change with twice the data?
I would spend it on more seeds per state before more tasks. With one seed, each branch point's effect is a single coin flip, and three to five seeds per arm would turn it into a usable estimate and raise the discordant count. After that I would add features from the agent's reasoning text, since the trace never recorded plan changes and repeated-action counts capture only part of a stall.

5. One number for the report
The X-learner reproduces the average reflect effect within 0.002 of the measured value (-0.023 vs -0.025). The caveat: it cannot yet rank states reliably, because its top-25% lift of +0.015 carries a 95% interval from -0.053 to +0.083, built on only 95 informative branch points.
