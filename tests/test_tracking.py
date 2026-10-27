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
        ({"pod": "p9"}, "pod must be one of"),
    ],
)
def test_init_run_rejects_unknown_values(kwargs, match):
    args = {"pod": "p3", "person": "test", "desc": "smoke", **kwargs}
    with pytest.raises(ValueError, match=match):
        init_run(**args)


def test_init_run_names_and_tags_the_run():
    run = init_run(pod="p3", person="test", desc="smoke", tags=("wk2",))
    try:
        assert run.name == "p3-test-smoke"
        assert set(run.tags) == {"p3", "wk2"}
    finally:
        run.finish()
