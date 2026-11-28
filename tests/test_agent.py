import math

import numpy as np
import pytest

from pong_rl.agent import DEFAULT_BINS, N_ACTIONS, AgentConfig, QAgent, discretize


def _state(x=0.5, y=0.5, vx=-0.3, vy=0.2, paddle=0.5):
    return (x, y, vx, vy, paddle)


def test_discretize_lower_edge_is_first_bin():
    assert discretize(_state(x=0.0, y=0.0, paddle=0.0)) == (0, 0, 0, 2, 0)


def test_discretize_upper_edge_is_last_bin():
    assert discretize(_state(x=1.0, y=1.0, paddle=1.0)) == (11, 11, 0, 2, 11)


def test_discretize_interior_boundary():
    assert discretize(_state(x=0.25))[0] == 3
    assert discretize(_state(x=0.2499))[0] == 2


def test_discretize_clips_out_of_range():
    assert discretize(_state(x=-0.02, y=1.03))[:2] == (0, 11)


def test_discretize_velocity_signs():
    assert discretize(_state(vx=-0.1))[2] == 0
    assert discretize(_state(vx=0.1))[2] == 1
    assert [discretize(_state(vy=v))[3] for v in (-0.1, 0.0, 0.1)] == [0, 1, 2]


def test_discretize_uses_custom_bins():
    assert discretize(_state(x=1.0, y=0.5, paddle=0.5), (4, 6, 2, 3, 2)) == (3, 3, 0, 2, 1)


def test_discretize_returns_python_ints():
    assert all(type(i) is int for i in discretize(_state()))


def test_default_config_has_about_10k_states():
    assert AgentConfig().bins == DEFAULT_BINS
    assert math.prod(DEFAULT_BINS) == 10_368


@pytest.mark.parametrize(
    "kwargs",
    [
        {"bins": (12, 12, 2, 3)},
        {"bins": (0, 12, 2, 3, 12)},
        {"bins": (12, 12, 3, 3, 12)},
        {"bins": (12, 12, 2, 2, 12)},
        {"alpha": 0.0},
        {"alpha": 1.5},
        {"gamma": -0.1},
        {"gamma": 1.1},
        {"epsilon_start": 0.1, "epsilon_end": 0.2},
        {"epsilon_start": 1.5},
        {"epsilon_end": -0.1},
        {"epsilon_decay": 0.0},
        {"epsilon_decay": 1.1},
    ],
)
def test_config_rejects_invalid(kwargs):
    with pytest.raises(ValueError):
        AgentConfig(**kwargs)


def test_q_table_starts_at_zero_with_bins_by_actions_shape():
    agent = QAgent()
    assert agent.q.shape == (*DEFAULT_BINS, N_ACTIONS)
    assert not agent.q.any()
    assert agent.epsilon == AgentConfig().epsilon_start


def test_greedy_picks_argmax():
    agent = QAgent()
    s = _state()
    agent.q[agent.discretize(s)] = [0.1, -0.5, 0.7]
    assert all(agent.act(s, greedy=True) == 2 for _ in range(20))


def test_greedy_breaks_ties_randomly():
    agent = QAgent(seed=1)
    s = _state()
    agent.q[agent.discretize(s)] = [0.3, -1.0, 0.3]
    picks = {agent.act(s, greedy=True) for _ in range(100)}
    assert picks == {0, 2}


def test_epsilon_one_explores_all_actions():
    agent = QAgent(AgentConfig(epsilon_start=1.0), seed=2)
    s = _state()
    agent.q[agent.discretize(s)] = [5.0, 0.0, 0.0]
    picks = [agent.act(s) for _ in range(300)]
    assert set(picks) == {0, 1, 2}


def test_epsilon_zero_is_greedy():
    agent = QAgent(AgentConfig(epsilon_start=0.0, epsilon_end=0.0), seed=3)
    s = _state()
    agent.q[agent.discretize(s)] = [0.0, 2.0, 0.0]
    assert all(agent.act(s) == 1 for _ in range(50))


def test_same_seed_gives_same_actions():
    states = [_state(x=i / 50, vy=(-1) ** i * 0.1) for i in range(50)]
    a, b = QAgent(seed=7), QAgent(seed=7)
    assert [a.act(s) for s in states] == [b.act(s) for s in states]


def test_act_returns_python_int():
    assert type(QAgent().act(_state())) is int


def test_update_matches_hand_computed_bellman_step():
    agent = QAgent(AgentConfig(alpha=0.5, gamma=0.9))
    s, s_next = _state(x=0.1), _state(x=0.9)
    agent.q[agent.discretize(s)] = [0.0, 2.0, 0.0]
    agent.q[agent.discretize(s_next)] = [1.0, 4.0, -3.0]
    # target = 1 + 0.9 * 4 = 4.6; error = 4.6 - 2 = 2.6; new = 2 + 0.5 * 2.6 = 3.3
    td_error = agent.update(s, 1, 1.0, s_next, done=False)
    assert td_error == pytest.approx(2.6)
    assert agent.q[(*agent.discretize(s), 1)] == pytest.approx(3.3)
    assert list(agent.q[agent.discretize(s)]) == pytest.approx([0.0, 3.3, 0.0])


def test_terminal_update_ignores_next_state():
    agent = QAgent(AgentConfig(alpha=0.5, gamma=0.9))
    s, s_next = _state(x=0.1), _state(x=0.9)
    agent.q[agent.discretize(s_next)] = [100.0, 100.0, 100.0]
    agent.update(s, 0, -1.0, s_next, done=True)
    # target = -1; new = 0 + 0.5 * (-1 - 0) = -0.5
    assert agent.q[(*agent.discretize(s), 0)] == pytest.approx(-0.5)


def test_update_changes_only_the_updated_cell():
    agent = QAgent(AgentConfig(alpha=0.5))
    s = _state(x=0.1)
    before = agent.q.copy()
    agent.update(s, 2, 1.0, _state(x=0.9), done=False)
    changed = np.argwhere(agent.q != before)
    assert [tuple(int(i) for i in idx) for idx in changed] == [(*agent.discretize(s), 2)]


def test_update_bootstraps_from_the_best_next_action():
    agent = QAgent(AgentConfig(alpha=1.0, gamma=0.5))
    s, s_next = _state(x=0.1), _state(x=0.9)
    agent.q[agent.discretize(s_next)] = [6.0, -1.0, 0.0]
    agent.update(s, 2, 0.0, s_next, done=False)
    # alpha = 1 replaces the value with the target: 0 + 0.5 * max(6, -1, 0) = 3
    assert agent.q[(*agent.discretize(s), 2)] == pytest.approx(3.0)


def test_gamma_zero_ignores_the_future():
    agent = QAgent(AgentConfig(alpha=1.0, gamma=0.0))
    s, s_next = _state(x=0.1), _state(x=0.9)
    agent.q[agent.discretize(s_next)] = [9.0, 9.0, 9.0]
    agent.update(s, 0, 0.25, s_next, done=False)
    assert agent.q[(*agent.discretize(s), 0)] == pytest.approx(0.25)


def test_repeated_updates_converge_to_a_fixed_target():
    agent = QAgent(AgentConfig(alpha=0.5))
    s = _state()
    errors = [agent.update(s, 1, 1.0, s, done=True) for _ in range(20)]
    # Q_n = 1 - (1 - alpha)^n, and each TD error is half the one before it.
    assert agent.q[(*agent.discretize(s), 1)] == pytest.approx(1 - 0.5**20)
    assert errors[:3] == pytest.approx([1.0, 0.5, 0.25])


def test_agent_learns_the_best_action_of_a_one_state_bandit():
    agent = QAgent(AgentConfig(epsilon_start=1.0, epsilon_end=1.0), seed=3)
    s = _state()
    rewards = [0.0, -0.5, 1.0]  # action 2 is best
    for _ in range(300):
        action = agent.act(s)  # epsilon = 1: always explores
        agent.update(s, action, rewards[action], s, done=True)
    assert agent.act(s, greedy=True) == 2
    assert np.argsort(agent.q[agent.discretize(s)]).tolist() == [1, 0, 2]


def test_default_decay_reaches_the_floor_after_about_3000_episodes():
    agent = QAgent()
    episodes = 0
    while agent.epsilon > agent.config.epsilon_end:
        agent.decay_epsilon()
        episodes += 1
    # 0.999^n = 0.05 at n = ln(0.05) / ln(0.999), about 2994
    assert episodes == math.ceil(math.log(0.05) / math.log(0.999))
    assert 2900 < episodes < 3100


def test_decay_epsilon_is_multiplicative():
    agent = QAgent(AgentConfig(epsilon_start=1.0, epsilon_end=0.0, epsilon_decay=0.5))
    assert [agent.decay_epsilon() for _ in range(3)] == pytest.approx([0.5, 0.25, 0.125])


def test_decay_epsilon_is_floored_at_epsilon_end():
    agent = QAgent(AgentConfig(epsilon_start=1.0, epsilon_end=0.2, epsilon_decay=0.5))
    for _ in range(10):
        agent.decay_epsilon()
    assert agent.epsilon == 0.2


def test_save_load_round_trip(tmp_path):
    config = AgentConfig(bins=(4, 5, 2, 3, 6), alpha=0.25, gamma=0.9, epsilon_decay=0.99)
    agent = QAgent(config, seed=1)
    agent.q[:] = np.random.default_rng(2).normal(size=agent.q.shape)
    agent.decay_epsilon()
    path = tmp_path / "qtable.npz"
    agent.save(path)

    loaded = QAgent.load(path)
    assert loaded.config == config
    assert np.array_equal(loaded.q, agent.q)
    assert loaded.epsilon == agent.epsilon
    assert loaded.q.dtype == np.float64


def test_save_writes_exact_path(tmp_path):
    path = tmp_path / "table.bin"
    QAgent().save(path)
    assert path.exists()
    assert not (tmp_path / "table.bin.npz").exists()


def test_load_rejects_shape_mismatch(tmp_path):
    path = tmp_path / "bad.npz"
    agent = QAgent(AgentConfig(bins=(4, 4, 2, 3, 4)))
    agent.save(path)
    with np.load(path) as data:
        contents = dict(data)
    contents["q"] = np.zeros((5, 4, 2, 3, 4, 3))
    np.savez(path, **contents)
    with pytest.raises(ValueError, match="shape"):
        QAgent.load(path)


def test_load_rejects_missing_field(tmp_path):
    path = tmp_path / "bad.npz"
    np.savez(path, q=np.zeros((*DEFAULT_BINS, N_ACTIONS)))
    with pytest.raises(ValueError, match="missing"):
        QAgent.load(path)


def test_load_refuses_pickled_objects(tmp_path):
    path = tmp_path / "pickled.npz"
    agent = QAgent(AgentConfig(bins=(2, 2, 2, 3, 2)))
    agent.save(path)
    with np.load(path) as data:
        contents = dict(data)
    contents["q"] = np.array([{"not": "a table"}], dtype=object)
    np.savez(path, **contents)
    with pytest.raises(ValueError, match="allow_pickle"):
        QAgent.load(path)


def test_load_rejects_epsilon_out_of_range(tmp_path):
    path = tmp_path / "bad.npz"
    QAgent(AgentConfig(bins=(2, 2, 2, 3, 2))).save(path)
    with np.load(path) as data:
        contents = dict(data)
    contents["epsilon"] = np.asarray(1.5)
    np.savez(path, **contents)
    with pytest.raises(ValueError, match="epsilon"):
        QAgent.load(path)
