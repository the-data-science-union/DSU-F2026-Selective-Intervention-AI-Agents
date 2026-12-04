# pods/study-a/notes/

**One note per collected set.** The qualitative companion to the rows in `results/study-a/` —
what the run showed, what was surprising, and what is wrong with the data it produced. The JSONL
says what happened; these say what it means and where not to trust it.

Written as the last step of each collection run, as `set-<n>.md`.

| Note | Set | Outcome rows | Success | Cost |
|---|---|---|---|---|
| [set-1.md](set-1.md) | 1 | 469 | 49.5% (baseline 61%) | $1.80 |
| [set-2.md](set-2.md) | 2 | 466 | 38.6% | $1.87 |
| _(none)_ | 3 | 453 | 48.6% | — |

Pooled: 1,388 runs over 200 tasks, 170,311 rows, 45.5% success, arms exactly balanced at
396/396/396. **Set 3 has no note** — it was collected but never written up.

## Read these before analyzing Study A

Findings recorded only here, and that will silently corrupt an analysis if missed:

- **`valid_action` is `True` on every row — use `proposed_valid` instead.** `valid_action`
  checks the command that ran, which the harness has already substituted. 124 rows have no
  Action line at all (`proposed_action` is `None`, `proposed_valid` is `False`).
- **Baselines are stored as `arm 0`**, so `groupby("arm")` mixes the 67 baselines into T0.
  Filter on `branch_id.notna()` before comparing arms.
- **`steps_used` is absolute — do not add the branch step.** `set-1.md` item 3 is struck
  through for this reason: it described pre-`e4b64f4` behaviour. Verified absolute on 1,388 of
  1,388 outcomes. Adding the branch step now would double-count it. Read that item as history.
- **A notebook check cell writes test data into `results/`.** It runs the first task at
  `max_steps=30` and appends the result; collection then skips that task as done, and each rerun
  appends another copy. Three copies of `task_2000` were found and removed. "Restart Kernel and
  Run All" re-adds it.
- **Random branch points miss stall onsets.** `task_2020`'s loop began at step 2 while its
  branch points fell at steps 99 and 257; all six continuations failed. Both notes independently
  recommend branching *at* a detected stall instead.
- **Set 2 sits below the calibration window** at 38.6% (40–70% expected). `set-2.md` flags
  it to weigh before pooling. Set 2 alone also warns that one branch step covers 28.6% of its
  branch points; pooled, that falls to 16.7%, so it is small-sample noise.

## Where the effects landed

Neither intervention rescued runs on average in either set. Paired by branch point on set 1, T1
reflect scored 4.5 points below T0 (±6.8) and T2 rollback 7.5 below (±7.1); at 112 of 134 branch
points T1 and T0 ended identically. Set 2's three arms span under 4 points where ~16 would be
needed for significance. **But averages hide rescues**: `task_2001` stalled with `open coffer`
×25, and at its step-25 branch point T0 ran to the cap and lost while T1 won in 44 more steps and
T2 won in 6.

## Training notes

One per training notebook: the answers to its Part 6 questions, named `training-<slot>.md`. A
`-STANDIN` suffix marks a notebook the lead ran so the results were complete for the
presentation; its leaderboard row carries a `stand_in` flag.

| Note | Slot | Model |
|---|---|---|
| [training-meta-learners.md](training-meta-learners.md) | meta-learners | EconML T- and X-learner |
| [training-neural-tarnet.md](training-neural-tarnet.md) | neural-tarnet | PyTorch TARNet |
| [training-risk-baseline.md](training-risk-baseline.md) | risk-baseline | LightGBM risk baseline |
| [training-risk-baseline-STANDIN.md](training-risk-baseline-STANDIN.md) | risk-baseline — **lead stand-in** | LightGBM risk baseline |

The risk-baseline slot has both: the stand-in the lead ran before the presentation, and the
slot owner's own run submitted afterwards. The two agree to four decimals on every reported
figure, which is the evidence that the pipeline is deterministic from data to leaderboard row.
