# Pod B workspace — Study B (micro-randomized)

**Pod B owns Study B.** This folder is Pod B's working space in the repo.

| Where | What goes here |
|---|---|
| `experiments/` | Experiment scripts, created by `make new-exp TEAM=study-b PERSON=<you> NAME=<name>`. Each has a `main(cfg, ctx)` the runner calls. |
| `notes/` | Working notes, one file per person: `<your-name>-<topic>.md`. |

Related folders for Pod B:

| Where | What |
|---|---|
| `notebooks/pod-b/` | Simulation and checking notebooks |
| `guide/studies/study-b.md` | The design doc Pod B writes (task B6) |
| `src/si/studies/study_b.py` | The study code Pod B implements |

**A note on names.** The folder is `study-b` and the team code is `study-b` because that string
is what the runner, the configs, the W&B run names and the `study` column in the trace schema all
use. "Pod B" is the group of people; "Study B" is what they build. One pod, one study.

Run an experiment:

```bash
make new-exp TEAM=study-b PERSON=<your-name> NAME=<experiment_name>
make run EXP=study-b/<experiment_name>
```
