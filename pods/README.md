# pods/

Each team's working space: experiment scripts and notes. Shared code lives in `src/si/`, not
here — once something here is worth reusing, it moves into `src/si/` by PR with tests.

| Folder | Pod | Study |
|---|---|---|
| [study-a/](study-a/) | Pod A | Study A — branching |
| [study-b/](study-b/) | Pod B | Study B — micro-randomized |
| [lead/](lead/) | Lead | Shared core, collection runs |

`_experiment_template.py` is what `make new-exp` copies. Edit it only if you want to change the
starting point for everyone.

The team code used by `make`, the runner, W&B and the trace schema is the folder name
(`study-a`, `study-b`, `lead`). "Pod A" and "Pod B" are the people; the study is what they build.
