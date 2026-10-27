"""The one entry point for running an experiment.

    python -m si.run experiment=lead/env_smoke
    make run EXP=lead/env_smoke

Anything in the config can be overridden on the command line:

    python -m si.run experiment=lead/env_smoke seed=2 n_tasks=5

We use Hydra only for config composition and overrides. Two deliberate choices:
- `hydra.job.chdir: false`: Hydra does not change the working directory, so relative paths
  behave the same whether you run an experiment or import the code. Run folders are created by
  the runner (see `si.runner.core`), not by Hydra.
- Hydra's own output directory is disabled for the same reason.

Owner: P1 Infrastructure. Due: Week 2.
"""

import sys

from si.paths import get_paths
from si.runner.core import run_experiment


def main() -> None:
    """Compose the config with Hydra, then run the experiment."""
    import hydra

    config_dir = str(get_paths().config_dir)

    @hydra.main(version_base=None, config_path=config_dir, config_name="config")
    def _entry(cfg) -> None:
        run_experiment(cfg)

    _entry()


if __name__ == "__main__":
    if len(sys.argv) == 1:
        print(__doc__)
        raise SystemExit(
            "Pass an experiment, e.g.: python -m si.run experiment=lead/env_smoke\n"
            "List the experiments available: ls configs/experiment/*/"
        )
    main()
