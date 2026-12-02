# pods/study-b/notes/

**One note per member per collected set.** The qualitative companion to the rows in
`results/study-b/` — what the member saw, what surprised them, and what is wrong with the data
they produced. The JSONL says what happened; these say what it means and where not to trust it.

Written as the last step of collection (see `guide/collection/study-b-set-<n>.md`). Naming is
`<your-name>-set-<n>.md`; one file per person so six branches merge without conflicts.

| Note | Set | Rows | Success | Randomization |
|---|---|---|---|---|
| [om-set-1.md](om-set-1.md) | 1 (canonical) | 13,942 | 47.8% (32/67) | z = −1.00 |
| [om-set-2.md](om-set-2.md) | 2 (canonical) | 12,882 | 46.3% (31/67) | z = +0.45 |
| [om-set-3.md](om-set-3.md) | 3 (canonical) | 11,388 | 57.6% (38/66) | z = +0.02 |
| [mili-set-1.md](mili-set-1.md) | 1 (replication) | 13,000 | 52.2% (35/67) | z = −1.17 |
| [shravani-set-2.md](shravani-set-2.md) | 2 (replication) | 13,193 | 46.3% (31/67) | — |

Pooled: 200 runs over 200 tasks, 38,212 rows, 50.5% success, z = −0.34 on 2,319 genuine coin
flips. Status for the dataset itself lives in `docs/CURRENT_STATE.md`.

## Read these before analyzing Study B

Findings that are recorded only here, and that will silently corrupt an analysis if missed:

- **Exclude `rand_prob == 1.0` before measuring anything about the randomization.** Once a run
  spends its 2 interventions, continuing is certain, not a coin toss — ~3,500 such rows per set.
  Keep them for IPW weights. Counting them as coin flips is what once made a valid set look
  broken.
- **"Ever-treated vs never-treated" is length-biased by construction** and no sample size repairs
  it. A run avoids treatment only by finishing before the coin gets many chances, so every
  untreated run is a short, easy one. An MRT is identified *within* a run at the decision point.
  `om-set-1.md` works through the trap with numbers.
- **Nothing has ever intervened in the final third of a capped run.** The last intervention
  across the three sets is at step 171 / 114 / 165, while 99 of 200 runs reach step 300. H3's
  late-excursion stratum is **unestimable from Study B as collected** — a design property, not a
  data gap. `om-set-2.md` states it at full-study scale.
- **Stalls are valid-command loops, so `proposed_valid` cannot see them.** `examine chest` ×184,
  `examine Canadian locker` ×155. A stall detector needs repetition **plus** absence of score
  progress.
- **The partition depends on how many tasks exist locally and nothing warns about it.**
  `shravani-set-2.md` records collecting 7 tasks instead of 67 because only the 20 intro-week
  tasks were generated. Run `make data` first; asserting `len(all_tasks) == 200` in the notebook
  is the proposed fix and is not yet implemented.

## Replications

`mili-set-1.md` and `shravani-set-2.md` are re-runs of sets already collected, not new thirds of
the dataset. Their rows live in `results/replications/` and are never pooled. The useful
comparison is run-to-run variation on identical tasks: set 2's two runs both won 31/67 while
agreeing on only 29 of 67 individual tasks.

## Training notes

One per training notebook: the answers to its Part 6 questions. Named
`<your-name>-training.md`. A `-LEAD-STANDIN` suffix marks a notebook the lead ran so the
results were complete for the presentation; its leaderboard row is `om-for-<name>`, and it
is not that member's work.

| Note | Author | Model |
|---|---|---|
| [mili-training.md](mili-training.md) | Mili | Excursion-effect regression |
| [om-training.md](om-training.md) | Om | Policy comparison + Qini |
| [shravani-training-LEAD-STANDIN.md](shravani-training-LEAD-STANDIN.md) | Shravani — **run by the lead, not Shravani** | IPW off-policy evaluation |
