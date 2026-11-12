"""ALFWorld wrapper. Skipped unless the game files have been downloaded.

ALFWorld is the fallback environment, so these tests only run where `make data-alfworld` has
fetched its data (not in CI, where the download is too heavy). Plain `make data` does not
download it: both studies run on TextWorld.
"""

import pytest

pytest.importorskip("textworld")

from si.env import list_tasks, make_env  # noqa: E402
from si.env.alfworld_env import alfworld_root, list_alfworld_tasks  # noqa: E402

pytestmark = pytest.mark.alfworld


def _tasks():
    return list_alfworld_tasks(limit=2)


requires_data = pytest.mark.skipif(
    not _tasks(), reason=f"no ALFWorld data in {alfworld_root()}; run `make data-alfworld`"
)


def test_listing_without_data_is_empty_not_an_error():
    """Members who haven't downloaded ALFWorld get an empty list, never a crash."""
    assert isinstance(list_tasks("alfworld"), list)


@requires_data
def test_reset_and_step():
    task = _tasks()[0]
    with make_env("alfworld", task) as env:
        first = env.reset()
        assert first.admissible_commands
        second = env.step(first.admissible_commands[0])
        assert second.step == 1


@requires_data
def test_replay_is_deterministic():
    task = _tasks()[0]
    with make_env("alfworld", task) as env:
        observation = env.reset()
        for _ in range(5):
            if observation.done or not observation.admissible_commands:
                break
            observation = env.step(observation.admissible_commands[0])
        actions, final = env.history, observation
    with make_env("alfworld", task) as fresh:
        replayed = fresh.replay(actions)
    assert replayed.text == final.text
    assert replayed.score == final.score


def test_missing_task_gives_a_helpful_error():
    with pytest.raises(FileNotFoundError, match=r"make data-alfworld"):
        make_env("alfworld", "definitely/not/a/real/task")
