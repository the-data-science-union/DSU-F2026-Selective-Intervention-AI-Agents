# Pod A workspace — Study A (branching)

**Pod A owns Study A.** This folder is Pod A's working space in the repo.

| Where | What goes here |
|---|---|
| `experiments/` | Experiment scripts, created by `make new-exp TEAM=study-a PERSON=<you> NAME=<name>`. Each has a `main(cfg, ctx)` the runner calls. |
| `notes/` | Working notes, one file per person: `<your-name>-<topic>.md`. |

Related folders for Pod A:

| Where | What |
|---|---|
| `notebooks/pod-a/` | Simulation and checking notebooks |
| `guide/studies/study-a.md` | The design doc Pod A writes (task A6) |
| `src/si/studies/study_a.py` | The study code Pod A implements |

**A note on names.** The folder is `study-a` and the team code is `study-a` because that string
is what the runner, the configs, the W&B run names and the `study` column in the trace schema all
use. "Pod A" is the group of people; "Study A" is what they build. One pod, one study.

Run an experiment:

```bash
make new-exp TEAM=study-a PERSON=<your-name> NAME=<experiment_name>
make run EXP=study-a/<experiment_name>
```
