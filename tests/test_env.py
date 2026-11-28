import random

import numpy as np
import pytest

from pong_rl.engine import Game
from pong_rl.env import N_ACTIONS, PongEnv, observe

UP, STAY, DOWN = 0, 1, 2


def make_env(**kwargs) -> PongEnv:
    """A reset env; shaping is off unless asked for, so rewards are exact."""
    env = PongEnv(**{"seed": 0, "shaping": 0.0, **kwargs})
    env.reset()
    return env


def place_ball(env: PongEnv, x: float, y: float, vx: float, vy: float = 0.0) -> None:
    g = env.game
    g.ball_x, g.ball_y, g.ball_vx, g.ball_vy = x, y, vx, vy
    g.ball_speed = abs(vx)


def run_until_event(env: PongEnv, action: int = STAY, limit: int = 100):
    """Step until the reward is non-zero or the episode ends; return that step's result."""
    for _ in range(limit):
        result = env.step(action)
        _, reward, done, _ = result
        if reward != 0 or done:
            return result
    raise AssertionError("nothing happened")


def test_reset_returns_normalised_state():
    state = PongEnv(seed=0).reset()
    assert len(state) == 5
    assert all(isinstance(v, float) for v in state)
    ball_x, ball_y, vx, vy, paddle_y = state
    for v in (ball_x, ball_y, paddle_y):
        assert 0 <= v <= 1
    for v in (vx, vy):
        assert -1 <= v <= 1


def test_actions_move_the_left_paddle():
    env = make_env()
    start = env.game.left_y
    env.step(UP)
    assert env.game.left_y < start
    env.step(DOWN)
    assert env.game.left_y == start
    env.step(STAY)
    assert env.game.left_y == start
    for bad in (N_ACTIONS, -1, 1.0, "1", None):
        with pytest.raises(ValueError):
            env.step(bad)


def test_return_rewards_plus_one():
    env = make_env()
    place_ball(env, x=50.0, y=env.game.left_y, vx=-5.0)
    _, reward, done, info = run_until_event(env)
    assert reward == 1.0
    assert not done
    assert info["rally"] == 1
    assert info["event"] is None


def test_miss_rewards_minus_one_and_ends():
    env = make_env()
    env.game.left_y = env.config.paddle_height / 2  # paddle at the very top
    place_ball(env, x=50.0, y=350.0, vx=-5.0)
    _, reward, done, info = run_until_event(env)
    assert reward == -1.0
    assert done
    assert info["event"] == "miss"


def test_agent_point_ends_with_zero_reward():
    env = make_env(bot_difficulty="hard")
    env.game.right_y = env.config.height - env.config.paddle_height / 2  # bot at the bottom
    place_ball(env, x=750.0, y=50.0, vx=5.0)
    for _ in range(100):
        _, reward, done, info = env.step(STAY)
        if done:
            break
    assert done
    assert reward == 0.0
    assert info["event"] == "point"


def test_max_steps_truncates():
    env = make_env(max_steps=3)
    results = [env.step(STAY) for _ in range(3)]
    assert [done for _, _, done, _ in results] == [False, False, True]
    assert results[-1][3] == {"rally": 0, "steps": 3, "event": "max_steps", "shaping": 0.0}


def test_step_after_done_raises():
    env = PongEnv(seed=0)
    with pytest.raises(RuntimeError):
        env.step(STAY)  # before the first reset
    env = make_env(max_steps=1)
    env.step(STAY)
    with pytest.raises(RuntimeError):
        env.step(STAY)


def test_rejects_bad_max_steps():
    with pytest.raises(ValueError):
        PongEnv(max_steps=0)


def shaped_step(paddle_y: float, vx: float, shaping: float = 0.001):
    """One STAY step with the ball at y=200 moving horizontally at vx, far from both paddles."""
    env = make_env(shaping=shaping)
    env.game.left_y = paddle_y
    place_ball(env, x=400.0, y=200.0, vx=vx)
    return env, env.step(STAY)


def test_shaping_penalises_distance_while_ball_approaches():
    env, (_, reward, done, info) = shaped_step(paddle_y=100.0, vx=-5.0)
    assert not done
    expected = -0.001 * 100.0 / env.config.height
    assert reward == pytest.approx(expected)
    assert info["shaping"] == pytest.approx(expected)


def test_shaping_grows_with_distance():
    _, (_, near, _, _) = shaped_step(paddle_y=180.0, vx=-5.0)
    _, (_, far, _, _) = shaped_step(paddle_y=60.0, vx=-5.0)
    assert far < near < 0


def test_no_shaping_while_ball_moves_away():
    _, (_, reward, _, info) = shaped_step(paddle_y=100.0, vx=5.0)
    assert reward == 0.0
    assert info["shaping"] == 0.0


def test_shaping_zero_switches_it_off():
    _, (_, reward, _, info) = shaped_step(paddle_y=100.0, vx=-5.0, shaping=0.0)
    assert reward == 0.0
    assert info["shaping"] == 0.0


def test_terminal_rewards_are_not_shaped():
    env = make_env(shaping=0.001)
    env.game.left_y = env.config.paddle_height / 2
    place_ball(env, x=50.0, y=350.0, vx=-5.0)
    for _ in range(100):
        _, reward, done, info = env.step(STAY)
        if done:
            break
    assert info["event"] == "miss"
    assert reward == -1.0
    assert info["shaping"] == 0.0


def test_rejects_negative_shaping():
    with pytest.raises(ValueError):
        PongEnv(shaping=-0.1)


def rollout(env: PongEnv, n_episodes: int = 3, action_seed: int = 1, seed=None) -> list[list]:
    """Play full episodes with seeded random actions; return each episode's step results.

    ``seed`` is passed to the first reset only, so later episodes carry on the stream.
    """
    actions = random.Random(action_seed)
    episodes = []
    for i in range(n_episodes):
        steps = [env.reset(seed=seed if i == 0 else None)]
        done = False
        while not done:
            result = env.step(actions.randrange(N_ACTIONS))
            steps.append(result)
            done = result[2]
        episodes.append(steps)
    return episodes


def test_same_seed_gives_identical_episodes():
    a = rollout(PongEnv(bot_difficulty="hard", seed=7, max_steps=2000))
    b = rollout(PongEnv(bot_difficulty="hard", seed=7, max_steps=2000))
    assert a == b


def test_reset_with_seed_replays_the_episode():
    env = PongEnv(seed=3, max_steps=2000)
    rollout(env, n_episodes=2)  # play a while so the streams have moved on
    replay = rollout(env, seed=5)
    fresh = rollout(PongEnv(seed=5, max_steps=2000))
    assert replay == fresh


def test_different_seeds_give_different_episodes():
    a = rollout(PongEnv(seed=0, max_steps=2000))
    b = rollout(PongEnv(seed=1, max_steps=2000))
    assert a != b


def test_episodes_continue_the_stream():
    first, second = rollout(PongEnv(bot_difficulty="hard", seed=7, max_steps=2000), n_episodes=2)
    assert first[0] != second[0]  # a new serve, not a replay of the first episode
    assert first != second


# --- observe() from either side --------------------------------------------------------


def _game_with(ball_x, ball_y, ball_vx, ball_vy, left_y, right_y):
    game = Game(random.Random(0))
    game.ball_x, game.ball_y, game.ball_vx, game.ball_vy = ball_x, ball_y, ball_vx, ball_vy
    game.left_y, game.right_y = left_y, right_y
    return game


def test_observe_defaults_to_the_left_paddle():
    game = _game_with(200.0, 100.0, -7.0, 3.5, 150.0, 300.0)
    assert observe(game) == observe(game, "left")
    assert observe(game) == (0.25, 0.25, -0.5, 0.25, 0.375)


def test_observe_right_mirrors_x_and_uses_the_right_paddle():
    game = _game_with(200.0, 100.0, 7.0, 3.5, 150.0, 300.0)
    assert observe(game, "right") == (0.75, 0.25, -0.5, 0.25, 0.75)


def test_mirrored_game_looks_the_same_from_the_other_side():
    game = _game_with(200.0, 120.0, -4.0, 2.0, 150.0, 250.0)
    mirror = _game_with(600.0, 120.0, 4.0, 2.0, 250.0, 150.0)
    assert observe(game, "left") == pytest.approx(observe(mirror, "right"))


def test_observe_rejects_an_unknown_side():
    with pytest.raises(ValueError, match="side"):
        observe(Game(random.Random(0)), "top")


def test_frame_is_the_engine_frame():
    env = make_env()
    env.step(STAY)
    assert env.frame() == env.game.to_dict()


def test_numpy_integer_actions_are_accepted():
    env = make_env()
    start = env.game.left_y
    env.step(np.int64(DOWN))
    assert env.game.left_y > start


def test_bot_returns_count_toward_the_rally_but_are_not_rewarded():
    env = make_env()
    cfg = env.config
    contact = cfg.right_face_x - cfg.ball_radius
    place_ball(env, contact - 2, env.game.right_y, 5.0)
    _, reward, done, info = env.step(STAY)
    assert env.game.ball_vx < 0  # the bot returned it
    assert (reward, done, info["rally"], info["event"]) == (0.0, False, 1, None)
