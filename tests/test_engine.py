import json
import random

import pytest

from pong_rl.engine import DOWN, STAY, UP, Game, GameConfig, StepEvents


def make_game(seed: int = 0, **config) -> Game:
    return Game(random.Random(seed), GameConfig(**config))


def place_ball(game: Game, x: float, y: float, vx: float, vy: float) -> None:
    game.ball_x, game.ball_y, game.ball_vx, game.ball_vy = x, y, vx, vy


# --- config -----------------------------------------------------------------------------


def test_default_config_is_800_by_400():
    cfg = GameConfig()
    assert (cfg.width, cfg.height) == (800, 400)


@pytest.mark.parametrize(
    "overrides",
    [
        {"width": 0},
        {"paddle_speed": -1},
        {"speed_up": -0.1},
        {"ball_speed": 20, "max_speed": 10},
        {"paddle_height": 500},
        {"max_bounce_deg": 90},
    ],
)
def test_invalid_config_is_rejected(overrides):
    with pytest.raises(ValueError):
        GameConfig(**overrides)


# --- state and actions ------------------------------------------------------------------


def test_reset_centres_paddles_and_serves_from_centre():
    game = make_game()
    assert game.left_y == game.right_y == 200
    assert (game.ball_x, game.ball_y) == (400, 200)
    assert game.ball_vx != 0
    assert (game.score_left, game.score_right, game.tick) == (0, 0, 0)


@pytest.mark.parametrize("bad", [2, -2, 0.5, None, "up"])
def test_invalid_action_is_rejected(bad):
    game = make_game()
    with pytest.raises(ValueError):
        game.step(bad, STAY)
    with pytest.raises(ValueError):
        game.step(STAY, bad)


def test_paddles_move_by_paddle_speed():
    game = make_game(paddle_speed=6)
    game.step(UP, DOWN)
    assert game.left_y == 194
    assert game.right_y == 206


def test_paddles_are_clamped_to_the_field():
    game = make_game()
    half = game.config.paddle_height / 2
    for _ in range(100):
        game.step(UP, DOWN)
    assert game.left_y == half
    assert game.right_y == game.config.height - half


def test_quiet_step_returns_no_events():
    game = make_game()
    assert game.step(STAY, STAY) == StepEvents()


# --- walls ------------------------------------------------------------------------------


def test_ball_bounces_off_top_wall():
    game = make_game()
    radius = game.config.ball_radius
    place_ball(game, 400, radius + 2, 3, -5)
    game.step(STAY, STAY)
    assert game.ball_y == pytest.approx(radius + 3)  # 2 px up to the wall, 3 px back down
    assert game.ball_vy == 5
    assert game.ball_vx == 3


def test_ball_bounces_off_bottom_wall():
    game = make_game()
    bottom = game.config.height - game.config.ball_radius
    place_ball(game, 400, bottom - 1, -3, 5)
    game.step(STAY, STAY)
    assert game.ball_y == pytest.approx(bottom - 4)
    assert game.ball_vy == -5


# --- frame ------------------------------------------------------------------------------


def test_to_dict_is_json_serialisable():
    game = make_game()
    game.step(UP, DOWN)
    frame = json.loads(json.dumps(game.to_dict()))
    assert frame["tick"] == 1
    assert frame["paddles"] == {"left": game.left_y, "right": game.right_y}
    assert frame["score"] == {"left": 0, "right": 0}
    assert set(frame["ball"]) == {"x", "y", "vx", "vy"}
