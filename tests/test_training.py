import numpy as np
import pytest

from pong_rl.agent import QAgent
from pong_rl.env import PongEnv
from pong_rl.training import (
    WIN_RATE_WINDOW,
    EpisodeLog,
    derive_seeds,
    evaluate,
    train,
)


def make_pair(seed: int, difficulty: str = "easy", max_steps: int = 5000):
    env_seed, agent_seed = derive_seeds(seed)
    env = PongEnv(bot_difficulty=difficulty, seed=env_seed, max_steps=max_steps)
    return env, QAgent(seed=agent_seed)


def test_derive_seeds_is_deterministic_and_distinct():
    assert derive_seeds(7) == derive_seeds(7)
    env_seed, agent_seed = derive_seeds(7)
    assert env_seed != agent_seed
    assert derive_seeds(7) != derive_seeds(8)


def test_same_seed_gives_identical_logs():
    first = train(*make_pair(3), episodes=30, log_every=0)
    second = train(*make_pair(3), episodes=30, log_every=0)
    assert first == second


def test_different_seeds_give_different_logs():
    assert train(*make_pair(3), episodes=30, log_every=0) != train(
        *make_pair(4), episodes=30, log_every=0
    )


def test_logs_are_numbered_and_well_formed():
    env, agent = make_pair(0)
    logs = train(env, agent, episodes=20, log_every=0)
    assert [log.episode for log in logs] == list(range(1, 21))
    for log in logs:
        assert isinstance(log, EpisodeLog)
        assert log.outcome in {"win", "loss", "timeout"}
        assert log.rally >= 0
        assert 0.0 <= log.win_rate <= 1.0


def test_epsilon_is_logged_before_decay():
    env, agent = make_pair(0)
    logs = train(env, agent, episodes=3, log_every=0)
    decay = agent.config.epsilon_decay
    assert [log.epsilon for log in logs] == pytest.approx([1.0, decay, decay**2])
    assert agent.epsilon == pytest.approx(decay**3)


def test_rolling_win_rate_matches_outcomes():
    env, agent = make_pair(1)
    logs = train(env, agent, episodes=WIN_RATE_WINDOW + 20, log_every=0)
    wins = [log.outcome == "win" for log in logs]
    for i, log in enumerate(logs):
        window = wins[max(0, i + 1 - WIN_RATE_WINDOW) : i + 1]
        assert log.win_rate == pytest.approx(sum(window) / len(window))


def test_timeout_outcome():
    env, agent = make_pair(0, max_steps=5)
    logs = train(env, agent, episodes=3, log_every=0)
    assert {log.outcome for log in logs} == {"timeout"}


def test_training_updates_the_q_table():
    env, agent = make_pair(0)
    train(env, agent, episodes=5, log_every=0)
    assert np.count_nonzero(agent.q) > 0


def test_callback_receives_every_log():
    seen = []
    logs = train(*make_pair(0), episodes=10, log_every=0, callback=seen.append)
    assert seen == logs


def test_callback_returning_false_stops_training():
    seen = []

    def stop_after_four(log):
        seen.append(log)
        return log.episode < 4

    logs = train(*make_pair(0), episodes=50, log_every=0, callback=stop_after_four)
    assert [log.episode for log in logs] == [1, 2, 3, 4]
    assert seen == logs


def test_callback_returning_none_does_not_stop():
    logs = train(*make_pair(0), episodes=5, log_every=0, callback=lambda log: None)
    assert len(logs) == 5


def test_progress_line_every_log_every(capsys):
    train(*make_pair(0), episodes=10, log_every=5)
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("episode  5/10")
    assert lines[1].startswith("episode 10/10")
    assert "win" in lines[1] and "epsilon" in lines[1]


def test_log_every_zero_prints_nothing(capsys):
    train(*make_pair(0), episodes=5, log_every=0)
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(("episodes", "log_every"), [(0, 1), (5, -1)])
def test_train_rejects_bad_arguments(episodes, log_every):
    with pytest.raises(ValueError):
        train(*make_pair(0), episodes=episodes, log_every=log_every)


def test_evaluate_reports_rates_and_does_not_learn():
    env, agent = make_pair(0)
    train(env, agent, episodes=20, log_every=0)
    q_before, epsilon_before = agent.q.copy(), agent.epsilon
    result = evaluate(env, agent, episodes=10)
    assert np.array_equal(agent.q, q_before)
    assert agent.epsilon == epsilon_before
    assert result["episodes"] == 10
    assert result["win_rate"] + result["loss_rate"] + result["timeout_rate"] == pytest.approx(1.0)
    assert result["avg_rally"] >= 0


def test_evaluate_is_deterministic():
    results = []
    for _ in range(2):
        env, agent = make_pair(5)
        train(env, agent, episodes=10, log_every=0)
        results.append(evaluate(env, agent, episodes=10))
    assert results[0] == results[1]


def test_evaluate_rejects_zero_episodes():
    with pytest.raises(ValueError):
        evaluate(*make_pair(0), episodes=0)
