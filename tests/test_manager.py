import time

import pytest

from pong_rl import manager as manager_module
from pong_rl.manager import TrainingManager, TrainingParams
from pong_rl.match import Policy
from pong_rl.training import EpisodeLog

LONG_RUN = 1_000_000  # never finishes within a test: only a stop ends it
TIMEOUT = 10.0


def wait_for(predicate, timeout=TIMEOUT):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition not met in time")
        time.sleep(0.005)


@pytest.fixture
def manager():
    manager = TrainingManager()
    yield manager
    manager.stop()
    assert manager.wait(TIMEOUT)


def run_to_end(manager, params):
    assert manager.start(params)
    assert manager.wait(TIMEOUT)
    return manager.snapshot()


def test_new_manager_is_idle(manager):
    assert manager.snapshot() == {
        "status": "idle",
        "run": 0,
        "params": None,
        "episode": 0,
        "error": None,
        "history": [],
    }
    assert manager.policy() is None


def test_short_run_finishes_and_publishes_a_policy(manager):
    snapshot = run_to_end(manager, TrainingParams(episodes=20, difficulty="easy", seed=1))
    assert snapshot["status"] == "finished"
    assert snapshot["run"] == 1
    assert snapshot["params"] == {"episodes": 20, "difficulty": "easy", "seed": 1}
    assert snapshot["episode"] == 20
    assert [point["episode"] for point in snapshot["history"]] == list(range(1, 21))
    assert set(snapshot["history"][0]) == {"episode", "reward", "win_rate", "epsilon"}
    policy = manager.policy()
    assert isinstance(policy, Policy)
    assert policy.trained
    assert not policy.q.flags.writeable


def test_second_start_while_running_is_refused(manager):
    assert manager.start(TrainingParams(LONG_RUN, "medium", 0))
    assert not manager.start(TrainingParams(10, "easy", 0))
    snapshot = manager.snapshot()
    assert snapshot["run"] == 1
    assert snapshot["params"]["episodes"] == LONG_RUN


def test_stop_ends_the_run_early_and_still_publishes(manager):
    assert manager.start(TrainingParams(LONG_RUN, "medium", 0))
    wait_for(lambda: manager.snapshot()["episode"] >= 3)
    assert manager.stop()
    assert manager.wait(TIMEOUT)
    snapshot = manager.snapshot()
    assert snapshot["status"] == "stopped"
    assert 3 <= snapshot["episode"] < LONG_RUN
    assert manager.policy().trained


def test_stop_without_a_run_returns_false(manager):
    assert not manager.stop()
    run_to_end(manager, TrainingParams(5, "easy", 0))
    assert not manager.stop()


def test_a_new_run_starts_after_the_last_one_ended(manager):
    run_to_end(manager, TrainingParams(5, "easy", 0))
    first_policy = manager.policy()
    snapshot = run_to_end(manager, TrainingParams(8, "hard", 2))
    assert snapshot["run"] == 2
    assert snapshot["params"]["difficulty"] == "hard"
    assert len(snapshot["history"]) == 8  # the old run's points are gone
    assert manager.policy() is not first_policy


def test_snapshot_is_a_copy(manager):
    run_to_end(manager, TrainingParams(5, "easy", 0))
    snapshot = manager.snapshot()
    snapshot["status"] = "changed"
    snapshot["params"]["episodes"] = 999
    snapshot["history"][0]["reward"] = 123.0
    snapshot["history"].clear()
    fresh = manager.snapshot()
    assert fresh["status"] == "finished"
    assert fresh["params"]["episodes"] == 5
    assert len(fresh["history"]) == 5
    assert fresh["history"][0]["reward"] != 123.0


def test_snapshot_since_returns_only_newer_points(manager):
    run_to_end(manager, TrainingParams(10, "easy", 0))
    assert [point["episode"] for point in manager.snapshot(since=7)["history"]] == [8, 9, 10]
    assert manager.snapshot(since=10)["history"] == []


def test_history_is_capped(manager, monkeypatch):
    monkeypatch.setattr(manager_module, "MAX_HISTORY", 5)
    snapshot = run_to_end(manager, TrainingParams(12, "easy", 0))
    assert [point["episode"] for point in snapshot["history"]] == list(range(8, 13))
    assert snapshot["episode"] == 12


def test_reward_is_a_rolling_mean(manager, monkeypatch):
    monkeypatch.setattr(manager_module, "REWARD_WINDOW", 2)
    rewards = iter([1.0, 3.0, -1.0])

    def fake_train(env, agent, episodes, log_every, callback):
        for episode in range(1, episodes + 1):
            callback(EpisodeLog(episode, next(rewards), 0, "win", 1.0, 1.0))

    monkeypatch.setattr(manager_module, "train", fake_train)
    snapshot = run_to_end(manager, TrainingParams(3, "easy", 0))
    assert [point["reward"] for point in snapshot["history"]] == [1.0, 2.0, 1.0]


def test_same_seed_gives_the_same_history():
    histories = []
    for _ in range(2):
        manager = TrainingManager()
        histories.append(run_to_end(manager, TrainingParams(15, "medium", 4))["history"])
    assert histories[0] == histories[1]


def test_a_failing_run_reports_the_error(manager, monkeypatch, caplog):
    def broken_train(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(manager_module, "train", broken_train)
    snapshot = run_to_end(manager, TrainingParams(5, "easy", 0))
    assert snapshot["status"] == "error"
    assert snapshot["error"] == "boom"
    assert manager.policy() is None
    assert "training run failed" in caplog.text
    # The manager is usable again after an error.
    monkeypatch.undo()
    assert run_to_end(manager, TrainingParams(3, "easy", 0))["status"] == "finished"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"episodes": 0},
        {"episodes": -5},
        {"episodes": 1.5},
        {"episodes": True},
        {"difficulty": "impossible"},
        {"seed": -1},
        {"seed": "3"},
        {"seed": False},
    ],
)
def test_bad_params_are_rejected(kwargs):
    with pytest.raises(ValueError):
        TrainingParams(**{"episodes": 10, "difficulty": "easy", "seed": 0, **kwargs})
