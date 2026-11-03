"""W&B helpers. Every run should start through init_run().

Owner: the lead (with P1 Infrastructure). Due: Week 2, so members' first runs follow the
conventions in guide/wandb.md from the start.
"""

import os

import wandb

from si.paths import get_paths
from si.runner.registry import resolve_team

ENTITY = os.environ.get("WANDB_ENTITY", "selective-intervention")
PROJECTS = {"si-collection", "si-models", "si-eval", "si-sandbox"}
JOB_TYPES = {"collect", "train", "eval", "analysis", "dataset", "setup"}
TEAMS = {"study-a", "study-b", "lead"}


def init_run(
    *,
    person,
    desc,
    team=None,
    project="si-sandbox",
    job_type="analysis",
    group=None,
    tags=(),
    config=None,
    pod=None,
):
    """Start a W&B run named <team>-<person>-<desc>, with standard tags.

    Args:
        person: your first name, lowercase.
        desc: a short description of this run.
        team: `study-a`, `study-b` or `lead`.
        project: one of the four W&B projects.
        job_type: collect | train | eval | analysis | dataset | setup.
        group: the experiment this run belongs to, e.g. `estimator-comparison`.
        tags: extra tags. The team is always included.
        config: everything needed to reproduce the run.
        pod: deprecated alias for `team`, so older code keeps working.

    Returns:
        The started W&B run.
    """
    if team is None and pod is not None:
        team = resolve_team(str(pod))
    if project not in PROJECTS:
        raise ValueError(f"project must be one of {sorted(PROJECTS)}")
    if job_type not in JOB_TYPES:
        raise ValueError(f"job_type must be one of {sorted(JOB_TYPES)}")
    if team not in TEAMS:
        raise ValueError(f"team must be one of {sorted(TEAMS)}, got {team!r}")
    return wandb.init(
        entity=ENTITY,
        project=project,
        name=f"{team}-{person}-{desc}",
        job_type=job_type,
        group=group,
        tags=list(dict.fromkeys([team, *tags])),
        config=config or {},
    )


def use_dataset(run, name, alias="latest"):
    """Download a shared dataset artifact (stored in si-eval) and return its local path.

    Downloads land in `ARTIFACT_DIR/<name>/<alias>` (see `python -m si.paths`), so repeated
    runs reuse the same copy instead of filling the repo with duplicates.
    """
    artifact = run.use_artifact(f"{ENTITY}/si-eval/{name}:{alias}")
    target = get_paths().artifact_dir / name / alias
    target.parent.mkdir(parents=True, exist_ok=True)
    return artifact.download(root=str(target))
