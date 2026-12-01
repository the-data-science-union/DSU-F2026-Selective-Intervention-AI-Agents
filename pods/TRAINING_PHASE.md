# Training phase — build the supervisor

Collection is finished. Both benchmarks are on `main`, validated, and pooled. This phase turns
them into the project's deliverable: a **supervisor** that decides when stepping in on a
struggling agent actually helps.

## What you are building

The supervisor is **not another agent and not an LLM**. It is a small, fast ML model that
reads the agent's trace at a checkpoint and makes one decision: let it continue, or step in
(and how). Our code does the stepping in — inserting a reflect message (T1) or restoring an
earlier state (T2). The model only decides.

The idea the whole project rests on:

| | Succeeds if left alone | Fails if left alone |
|---|---|---|
| **Succeeds if we intervene** | *Sure thing* — intervening wastes compute | **Saveable — intervene** |
| **Fails if we intervene** | **Sleeping dog — do not touch** | *Lost cause* — wasted compute |

A supervisor that predicts **failure** cannot separate *saveable* from *lost cause*, and it
disturbs *sleeping dogs*. We are building one that predicts the **benefit of intervening**:

> τ(state) = P(success | intervene) − P(success | continue)

Normally you only ever see one outcome per run. Because our environment replays exactly, we
cloned each run at a checkpoint and played all three arms from a byte-identical state — so
both sides of that subtraction are *observed*. That is what makes this dataset unusual.

## Two stages

1. **Estimate the effect.** Fit a model that predicts τ from trace features. Not failure risk
   — that is the baseline we are trying to beat.
2. **Turn estimates into a policy.** `decide(features) → arm`. Uplift-greedy intervenes when
   predicted benefit minus token cost is positive; a DR policy tree learns readable rules.

## Who does what

All six of us train on the **same** pooled data. We differ by *model*, not by data — 396
branch points split three ways would leave ~130 each and nobody could fit anything. Results
land on one shared leaderboard, which is how we answer "which estimator can we trust?"

| Study | Member | Model | Notebook |
|---|---|---|---|
| A | ved | LightGBM risk baseline | [`study-a/training/train_risk_baseline_ved.ipynb`](study-a/training/train_risk_baseline_ved.ipynb) |
| A | sahil | EconML meta-learners | [`study-a/training/train_meta_learners_sahil.ipynb`](study-a/training/train_meta_learners_sahil.ipynb) |
| A | om | PyTorch TARNet | [`study-a/training/train_neural_tarnet_om.ipynb`](study-a/training/train_neural_tarnet_om.ipynb) |
| B | mili | Excursion effects | [`study-b/training/train_excursion_mili.ipynb`](study-b/training/train_excursion_mili.ipynb) |
| B | shravani | IPW / DR off-policy evaluation | [`study-b/training/train_ope_shravani.ipynb`](study-b/training/train_ope_shravani.ipynb) |
| B | om | Policy comparison + Qini | [`study-b/training/train_policy_qini_om.ipynb`](study-b/training/train_policy_qini_om.ipynb) |

Open your notebook and run the cells in order. Each `TODO` is yours; the cell after it checks
your answer and explains what went wrong if it fails. You finish by submitting one row to the
leaderboard and answering six questions in `pods/<study>/notes/<you>-training.md`.

## The headline number

Everything converges on one comparison, from the preregistration:

> **H4** — a benefit-targeting policy beats risk-threshold and LLM-critic supervisors **at the
> same token budget**, measured by doubly robust off-policy evaluation.

That is the number that goes in the report. The other three hypotheses support it: H1 says why
selectivity is needed (the average hides rescue and harm), H2 says whether a model can rank
saveable states at all, H3 says *when* to step in.

`results/RESULTS.md` assembles itself. You do **not** need to render or commit it:

- **On your PR**, a bot comments with a preview of how the project's results will read once
  your row lands, and a check validates your row (a rate given as a percent, a policy value
  with no token cost, a missing provenance commit — all rejected while you are still looking
  at it). If that check fails it names the field and the fix.
- **On merge**, `.github/workflows/results.yml` re-renders `results/RESULTS.md` and commits it.
  One writer, after the merge, so six PRs cannot conflict over the same file.

It computes nothing itself — every number traces to a member, a model and a commit. Locally,
`make results` renders it and `make results-check` runs exactly what CI runs.

The file opens with a **submission progress** table, so "who still owes a row" is answered by
the file rather than by asking in chat.

## Four things that will bite you

These are measured facts about our data, each of which produces a *plausible wrong answer*
rather than an error. The shared module handles them, but know they exist.

1. **`valid_action` is True on 100% of rows** and is not the invalid-action signal — the
   harness substitutes an admissible command when the agent's proposal is refused. Use
   `proposed_valid` (False on ~9.5%).
2. **Study B: 81.7% of decision points are unusable.** Once a run hits its 2-intervention cap
   the scheduler still writes a row, but continuing was *certain* (`rand_prob = 1.0`,
   `p_treat = 0`). Filter on `treatable`. Usable N is **2,319 of 12,706**, with 342 treated.
3. **Study B's success rate differs 2× by averaging level** — 0.50 run-level vs 0.22 over
   decision rows, because failing runs contribute far more rows. Group by `run_id` first.
4. **Split by task, never by row.** Two branch points from one task share a baseline prefix,
   so a row-level split leaks and inflates every score silently.

## Honest limits of this dataset

Worth knowing before you over-claim:

- **Only ~95 of 396 branch points are discordant** (the arms disagree). That is your effective
  sample size for learning, not 396. Expect wide intervals and regularize hard.
- **One branch point's τ is a single coin flip, but your model's ranking can still be
  tested.** One seed per (state, arm) makes each τ one draw in {−1, 0, +1}, so Study A cannot
  score per-state accuracy; that is what the ground-truth slice (40 states × 5 seeds) is for.
  The effect *given the features* is still a fair target, and Qini on held-out tasks is the
  preregistered H2 test. It is simply low-powered at ~95 discordant points. (An earlier version
  of this guide said per-state effects were unidentifiable because Var(τ) = 0.166 sits below a
  "noise floor" of 0.494. That floor assumes the arms are independent. They share a starting
  state, corr(y₀, y₁) = 0.66, which explains the whole gap.)
- **A lift counts for H2 only with an interval that excludes zero.** Your submit cell computes
  one with `si.eval.leaderboard.slice_lift_ci`, resampling tasks. Leave
  `extra={"qini_lift_ci": ...}` in. `make results` lists a lift without an interval as
  *untested*, never as a win. At this sample size, a model that cannot rank lands above zero
  about half the time.
- **The measured result so far is negative:** T1 −2.5 pts, T2 −3.0 pts, both CIs crossing
  zero. No blanket intervention helps. That is a finding, and the motivation for selectivity.
- **"plan changes" from §6.1 cannot be computed** — the agent's plan text was never written to
  the trace. Sentence embeddings are possible but left to you (`build_features(with_text=True)`
  gives you the raw text).

## Setup

If `import si` works and `make test` passes, you are ready. The notebooks' first three cells
handle the rest, including a Colab branch if you want a GPU for the PyTorch part.

```bash
make test        # all passing; the count grows as tests are added
make results     # renders results/RESULTS.md from submitted rows
make pool        # rebuild data/pooled/ from results/ -- rarely needed by hand
```

**On a fresh clone `data/` is empty** (it is gitignored), so the pooled files the notebooks
load do not exist yet. The first data cell notices and builds them for you from the per-set
files under `results/`, printing what it did. It takes a few seconds and happens once.
