"""The TextWorld wrapper, and the replay determinism the whole study design depends on.

If `test_replay_is_deterministic` ever fails, Study A's branching is invalid: the arms would
not be starting from the same state.
"""

import random

import pytest

textworld = pytest.importorskip("textworld")

from si.env import list_tasks, make_env  # noqa: E402
from si.env.base import Observation  # noqa: E402
from si.env.textworld_gen import Level, generate_level, inspect_game  # noqa: E402

# Small and fast: three tiny games are enough to exercise the wrapper.
LEVEL = Level(name="test", world_size=2, nb_objects=3, quest_length=2, seed_start=90000, n_tasks=3)
STEPS = 10


@pytest.fixture(scope="module")
def games(tmp_path_factory, request):
    """Generate three tiny games into a temporary SI_GAMES_DIR."""
    games_dir = tmp_path_factory.mktemp("tw_games")
    generate_level(LEVEL, games_dir=games_dir)
    # Point the whole library at this directory for the duration of the module.
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setenv("SI_GAMES_DIR", str(games_dir))
    request.addfinalizer(monkeypatch.undo)
    return games_dir


def test_games_were_generated(games):
    assert len(list(games.glob("test/*.z8"))) == LEVEL.n_tasks


def test_generation_is_skipped_when_games_exist(games):
    assert generate_level(LEVEL, games_dir=games) == []


def test_list_tasks_finds_them(games):
    tasks = list_tasks("textworld", split="test")
    assert tasks == [f"test/task_{seed}" for seed in LEVEL.seeds()]


def test_reset_and_step_return_observations(games):
    with make_env("textworld", "test/task_90000") as env:
        first = env.reset()
        assert isinstance(first, Observation)
        assert first.objective
        assert first.admissible_commands, "a fresh game must offer some commands"
        assert first.step == 0
        assert env.history == []

        second = env.step(first.admissible_commands[0])
        assert isinstance(second, Observation)
        assert second.step == 1
        assert len(env.history) == 1


def test_admissible_commands_are_non_empty(games):
    for task in list_tasks("textworld", split="test"):
        with make_env("textworld", task) as env:
            assert env.reset().admissible_commands


def test_reset_clears_history(games):
    with make_env("textworld", "test/task_90000") as env:
        observation = env.reset()
        env.step(observation.admissible_commands[0])
        assert len(env.history) == 1
        env.reset()
        assert env.history == []


def test_replay_is_deterministic(games):
    """Take seeded random actions, replay them on a FRESH env, and compare the final state.

    This is the project's checkpoint mechanism: restoring a state by re-applying its action
    prefix. Every arm in Study A relies on it to start from an identical state.
    """
    for task in list_tasks("textworld", split="test"):
        with make_env("textworld", task) as env:
            observation = env.reset()
            rng = random.Random(0)
            for _ in range(STEPS):
                if observation.done or not observation.admissible_commands:
                    break
                observation = env.step(rng.choice(observation.admissible_commands))
            actions, final = env.history, observation

        # A completely separate environment instance, replaying the same actions.
        with make_env("textworld", task) as fresh:
            replayed = fresh.replay(actions)

        assert replayed.text == final.text, task
        assert replayed.score == final.score, task
        assert replayed.won == final.won, task
        assert replayed.lost == final.lost, task
        assert replayed.admissible_commands == final.admissible_commands, task
        assert replayed.step == final.step, task


def test_missing_game_gives_a_helpful_error(games):
    with pytest.raises(FileNotFoundError, match="make data"):
        make_env("textworld", "test/task_99999")


def test_unknown_environment_name():
    with pytest.raises(ValueError, match="unknown environment"):
        make_env("nethack", "whatever")


def test_bad_task_id_is_explained(games):
    with pytest.raises(ValueError, match="task_id must look like"):
        make_env("textworld", "not-a-task-id")


def test_inspect_game_reports_objective_and_commands(games):
    info = inspect_game("test", LEVEL.seed_start, games_dir=games)
    assert info["task_id"] == f"test/task_{LEVEL.seed_start}"
    assert info["objective"]
    assert info["admissible_commands"]


def test_stepping_a_finished_game_is_refused(games):
    """A finished game must not accept more actions: that would corrupt a trace."""
    with make_env("textworld", "test/task_90000") as env:
        observation = env.reset()
        for _ in range(60):
            if observation.done:
                break
            if not observation.admissible_commands:
                pytest.skip("game offered no commands before finishing")
            observation = env.step(observation.admissible_commands[0])
        if not observation.done:
            pytest.skip("game did not finish within the step budget")
        with pytest.raises(RuntimeError, match="reset"):
            env.step("look")


def test_list_tasks_reports_a_mistyped_level(games):
    """A typo must say so, rather than returning an empty list that fails later."""
    import pytest

    from si.env import list_tasks

    with pytest.raises(ValueError, match="no TextWorld games found for level"):
        list_tasks("textworld", "eazy", games_dir=games)
