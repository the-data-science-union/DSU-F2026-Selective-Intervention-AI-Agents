"""Template for a team experiment. Copied by `make new-exp`; edit freely.

The runner calls `main(cfg, ctx)` and stores whatever dict you return as the run's metrics, in
`outputs/<date>/<time>-<team>-<person>-<name>/metrics.json` and in the W&B run summary.

Run it with:
    make run EXP=<team>/<name>
"""


def main(cfg, ctx) -> dict:
    """Run the experiment and return its summary metrics.

    Args:
        cfg: the resolved config. Anything in your experiment YAML is here, e.g. `cfg.seed`,
            `cfg.dataset`. Add a field to the YAML rather than hard-coding a value, so the run
            records it.
        ctx: what the runner provides:
            ctx.paths    - project directories (see `python -m si.paths`)
            ctx.settings - settings from .env, secrets masked
            ctx.run_dir  - this run's folder; write figures and tables here
            ctx.logger   - logs to the console and run.log
            ctx.wandb_run- the W&B run, or None when W&B is disabled
            ctx.seed     - already applied to random, numpy and torch

    Returns:
        A dict of summary metrics. Keep it small and flat: these are the numbers that show up
        on the leaderboard.
    """
    ctx.logger.info("starting %s", cfg.get("name"))

    # --- Load data -------------------------------------------------------------------------
    # Shared datasets live in W&B. Download one by name and version; never pass data files
    # around by hand, and never commit them.
    #
    #     from si.tracking import use_dataset
    #     path = use_dataset(ctx.wandb_run, cfg.get("dataset", "sim-cate"),
    #                        cfg.get("dataset_alias", "latest"))
    #     df = pandas.read_parquet(Path(path) / "sim_cate.parquet")
    #
    # Use alias `frozen` for any number you plan to report.

    # --- Do the work -----------------------------------------------------------------------
    # Keep heavy or reusable logic in `src/si/`, imported here. Once a result is worth sharing,
    # promote that code into `src/si/` with tests, through a PR (see guide/working-model.md).
    n_rows = 0

    # --- Return metrics --------------------------------------------------------------------
    return {"n_rows": n_rows, "placeholder": True}
