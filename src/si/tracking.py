"""W&B helpers. Every run should start through init_run().

Owner: the lead (with P1 Infrastructure). Due: Week 2, so members' first runs follow the
conventions in docs/wandb.md from the start.
"""

import os

import wandb

from si.paths import get_paths

ENTITY = os.environ.get("WANDB_ENTITY", "selective-intervention")
PROJECTS = {"si-collection", "si-models", "si-eval", "si-sandbox"}
JOB_TYPES = {"collect", "train", "eval", "analysis", "dataset", "setup"}
PODS = {"p1", "p2", "p3", "p4", "p5", "lead"}


def init_run(
    *,
    pod,
    person,
    desc,
    project="si-sandbox",
    job_type="analysis",
    group=None,
    tags=(),
    config=None,
):
    """Start a W&B run named <pod>-<person>-<desc>, with standard tags."""
    if project not in PROJECTS:
        raise ValueError(f"project must be one of {sorted(PROJECTS)}")
    if job_type not in JOB_TYPES:
        raise ValueError(f"job_type must be one of {sorted(JOB_TYPES)}")
    if pod not in PODS:
        raise ValueError(f"pod must be one of {sorted(PODS)}")
    return wandb.init(
        entity=ENTITY,
        project=project,
        name=f"{pod}-{person}-{desc}",
        job_type=job_type,
        group=group,
        tags=[pod, *tags],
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
