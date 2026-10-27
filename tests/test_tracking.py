"""init_run() validates its arguments before it ever contacts W&B.

WANDB_MODE=disabled is set in conftest.py, so these tests never touch the network.
"""

import pytest

from si.tracking import init_run


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"project": "si-nope"}, "project must be one of"),
        ({"job_type": "nope"}, "job_type must be one of"),
        ({"team": "study-z"}, "team must be one of"),
    ],
)
def test_init_run_rejects_unknown_values(kwargs, match):
    args = {"team": "study-a", "person": "test", "desc": "smoke", **kwargs}
    with pytest.raises(ValueError, match=match):
        init_run(**args)


def test_init_run_names_and_tags_the_run():
    run = init_run(team="study-a", person="test", desc="smoke", tags=("wk2",))
    try:
        assert run.name == "study-a-test-smoke"
        assert set(run.tags) == {"study-a", "wk2"}
    finally:
        run.finish()


def test_init_run_accepts_the_deprecated_pod_argument():
    with pytest.warns(DeprecationWarning):
        run = init_run(pod="p5", person="test", desc="smoke")
    try:
        assert run.name == "study-b-test-smoke"
    finally:
        run.finish()
