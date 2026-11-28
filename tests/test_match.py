import json
import logging

import numpy as np
import pytest

from pong_rl.agent import N_ACTIONS, AgentConfig, QAgent
from pong_rl.engine import GameConfig
from pong_rl.env import PongEnv, observe
from pong_rl.match import Match, Policy, load_policy

FRAME_KEYS = {"tick", "ball", "paddles", "score", "rally", "field", "agent", "difficulty"}


def play(match, ticks):
    frames = []
    for _ in range(ticks):
        match.step()
        frames.append(match.frame())
    return frames


def test_observe_matches_env_state():
    env = PongEnv(seed=3)
    state = env.reset()
    assert observe(env.game) == state


def test_frame_has_expected_keys_and_is_json():
    match = Match(Policy.untrained(), "easy", seed=1)
    frame = match.frame()
    assert set(frame) == FRAME_KEYS
    assert json.loads(json.dumps(frame)) == frame
    assert frame["agent"] == "untrained"
    assert frame["difficulty"] == "easy"
    assert frame["rally"] == 0


def test_frame_carries_the_field_size():
    config = GameConfig(width=600.0, height=300.0, paddle_height=60.0)
    field = Match(Policy.untrained(), config=config).frame()["field"]
    assert field["width"] == 600.0
    assert field["height"] == 300.0
    assert field["paddle_height"] == 60.0
    assert field["ball_radius"] == config.ball_radius


def test_same_seed_gives_same_frames():
    first = play(Match(Policy.untrained(), "medium", seed=5), 500)
    second = play(Match(Policy.untrained(), "medium", seed=5), 500)
    assert first == second


def test_different_seeds_give_different_frames():
    first = play(Match(Policy.untrained(), "medium", seed=5), 200)
    second = play(Match(Policy.untrained(), "medium", seed=6), 200)
    assert first != second


def test_score_carries_on_across_points_and_rally_resets():
    match = Match(Policy.untrained(), "hard", seed=2)
    max_rally = 0
    score = (0, 0)
    for frame in play(match, 5000):
        new_score = (frame["score"]["left"], frame["score"]["right"])
        if new_score != score:
            assert frame["rally"] == 0
            score = new_score
        max_rally = max(max_rally, frame["rally"])
    assert sum(score) >= 2  # more than one point in the same match
    assert max_rally >= 1


def test_agent_plays_greedily_from_the_policy():
    config = AgentConfig()
    q = np.zeros((*config.bins, N_ACTIONS))
    q[..., 0] = 1.0  # "up" is best everywhere
    policy = Policy(q, config, trained=True)
    match = Match(policy, seed=0)
    play(match, 100)
    assert match.game.left_y == match.config.paddle_height / 2
    assert match.frame()["agent"] == "trained"


def test_policy_q_is_read_only_and_shared():
    policy = Policy.untrained()
    first, second = Match(policy, seed=0), Match(policy, seed=1)
    assert first.agent.q is policy.q is second.agent.q
    with pytest.raises(ValueError):
        policy.q[0, 0, 0, 0, 0, 0] = 1.0


def test_unknown_difficulty_raises():
    with pytest.raises(ValueError):
        Match(Policy.untrained(), "impossible")


def test_load_policy_without_path_is_untrained(tmp_path):
    assert load_policy(None).trained is False
    assert load_policy(tmp_path / "missing.npz").trained is False


def test_load_policy_reads_a_saved_agent(tmp_path):
    agent = QAgent(seed=0)
    agent.q[...] = np.arange(agent.q.size).reshape(agent.q.shape)
    path = tmp_path / "qtable.npz"
    agent.save(path)
    policy = load_policy(path)
    assert policy.trained is True
    assert policy.config == agent.config
    np.testing.assert_array_equal(policy.q, agent.q)
    assert not policy.q.flags.writeable


def test_policy_keeps_a_private_copy():
    config = AgentConfig()
    source = np.zeros((*config.bins, N_ACTIONS))
    policy = Policy(source, config, trained=True)
    source[...] = 5.0
    assert policy.q.max() == 0.0
    assert source.flags.writeable  # the caller's array is left alone


def test_policy_rejects_a_table_that_does_not_match_the_bins():
    with pytest.raises(ValueError, match="does not match"):
        Policy(np.zeros((2, 2, 2, 3, 2, 3)), AgentConfig(), trained=True)


@pytest.mark.parametrize("content", [b"", b"not a zip file", b"PK\x03\x04truncated"])
def test_load_policy_falls_back_on_a_bad_file(tmp_path, caplog, content):
    path = tmp_path / "bad.npz"
    path.write_bytes(content)
    with caplog.at_level(logging.WARNING, logger="pong_rl.match"):
        policy = load_policy(path)
    assert policy.trained is False
    assert "could not load the Q-table" in caplog.text


def test_load_policy_ignores_a_directory(tmp_path):
    assert load_policy(tmp_path).trained is False
