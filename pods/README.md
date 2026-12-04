# pods/

The two studies, each with the notebooks that collected its data and trained models on it.
Shared code lives in `src/si/`, not here.

| Folder | Study | Design |
|---|---|---|
| [study-a/](study-a/) | Study A | Paired branching — clone a state, run all three intervention arms from it |
| [study-b/](study-b/) | Study B | Micro-randomized trial — randomize the arm within a run at known probabilities |

Both draw the same 200-task pool, so they differ only in design. Start with either study's
README for its design, then read its `collection/` and `training/` notebooks.

`_experiment_template.py` is what `make new-exp` copies.
