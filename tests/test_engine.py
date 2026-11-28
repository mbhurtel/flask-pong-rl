import json
import math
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
        {"serve_angle_deg": -1},
        {"paddle_margin": -1},
        {"ball_radius": 200},  # the ball is as tall as the field
        {"paddle_margin": 390},  # the two paddles meet in the middle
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


# --- paddle collisions ------------------------------------------------------------------


def contact_x(game: Game, side: str) -> float:
    cfg = game.config
    if side == "left":
        return cfg.left_face_x + cfg.ball_radius
    return cfg.right_face_x - cfg.ball_radius


def test_centre_hit_on_left_paddle_bounces_flat_and_speeds_up():
    game = make_game(ball_speed=5, speed_up=0.5)
    place_ball(game, contact_x(game, "left") + 2, game.left_y, -5, 0)
    events = game.step(STAY, STAY)
    assert events.hit_left and not events.hit_right
    assert game.ball_vx == pytest.approx(5.5)
    assert game.ball_vy == pytest.approx(0)
    assert game.ball_x == pytest.approx(contact_x(game, "left"))


def test_edge_hit_on_right_paddle_bounces_steeply():
    game = make_game(max_bounce_deg=60)
    reach = game.config.paddle_height / 2 + game.config.ball_radius
    place_ball(game, contact_x(game, "right") - 2, game.right_y + reach, 5, 0)
    events = game.step(STAY, STAY)
    assert events.hit_right
    speed = game.ball_speed
    assert game.ball_vx == pytest.approx(-speed * 0.5)  # cos 60
    assert game.ball_vy == pytest.approx(speed * 3**0.5 / 2)  # sin 60, downward off the bottom edge


def test_hit_above_centre_sends_ball_upward():
    game = make_game()
    place_ball(game, contact_x(game, "left") + 2, game.left_y - 20, -5, 0)
    assert game.step(STAY, STAY).hit_left
    assert game.ball_vx > 0
    assert game.ball_vy < 0


def test_speed_is_capped_at_max_speed():
    game = make_game(ball_speed=5, speed_up=1, max_speed=6)
    for _ in range(3):
        place_ball(game, contact_x(game, "left") + 2, game.left_y, -game.ball_speed, 0)
        assert game.step(STAY, STAY).hit_left
    assert game.ball_speed == 6
    assert game.ball_vx == pytest.approx(6)


def test_ball_beside_the_paddle_misses():
    game = make_game()
    reach = game.config.paddle_height / 2 + game.config.ball_radius
    place_ball(game, contact_x(game, "left") + 2, game.left_y + reach + 1, -5, 0)
    events = game.step(STAY, STAY)
    assert not events.hit_left
    assert game.ball_vx == -5


def test_fast_ball_cannot_tunnel_through_paddle():
    game = make_game(ball_speed=30, max_speed=40)
    start = contact_x(game, "left") + 5
    place_ball(game, start, game.left_y, -30, 0)
    # Without a sweep the ball would end 25 px past the face, fully behind the 10 px paddle.
    assert start - 30 + game.config.ball_radius < game.config.paddle_margin
    assert game.step(STAY, STAY).hit_left
    assert game.ball_vx > 0


# --- scoring ----------------------------------------------------------------------------


def test_ball_past_left_edge_scores_for_right_and_reserves():
    game = make_game()
    place_ball(game, 2, 50, -5, 0)  # far from the centred left paddle
    events = game.step(STAY, STAY)
    assert events.point_right and not events.point_left
    assert (game.score_left, game.score_right) == (0, 1)
    assert (game.ball_x, game.ball_y) == (400, 200)
    assert game.ball_speed == game.config.ball_speed


def test_ball_past_right_edge_scores_for_left():
    game = make_game()
    place_ball(game, game.config.width - 2, 50, 5, 0)
    events = game.step(STAY, STAY)
    assert events.point_left and not events.point_right
    assert (game.score_left, game.score_right) == (1, 0)


def test_serve_goes_toward_both_sides_and_respects_serve_angle():
    game = make_game(seed=123)
    max_slope = math.tan(math.radians(game.config.serve_angle_deg))
    directions = set()
    for _ in range(50):
        game.reset()
        directions.add(game.ball_vx > 0)
        assert abs(game.ball_vy / game.ball_vx) <= max_slope + 1e-9
        assert math.hypot(game.ball_vx, game.ball_vy) == pytest.approx(game.config.ball_speed)
    assert directions == {True, False}


# --- determinism ------------------------------------------------------------------------


def play(seed: int, ticks: int = 3000) -> list[dict]:
    game = make_game(seed)
    policy = random.Random(seed + 1)  # scripted random actions, also seeded
    frames = []
    for _ in range(ticks):
        game.step(policy.choice((UP, STAY, DOWN)), policy.choice((UP, STAY, DOWN)))
        frames.append(game.to_dict())
    return frames


def test_same_seed_gives_same_trajectory():
    first = play(seed=7)
    assert first == play(seed=7)
    assert first[-1]["score"]["left"] + first[-1]["score"]["right"] > 0  # points were played


def test_different_seeds_give_different_trajectories():
    assert play(seed=1, ticks=200) != play(seed=2, ticks=200)


# --- invariants under random play -------------------------------------------------------


@pytest.mark.parametrize("seed", range(5))
def test_random_play_keeps_the_state_inside_the_field(seed):
    game = make_game(seed)
    cfg = game.config
    policy = random.Random(seed + 100)
    half = cfg.paddle_height / 2
    for _ in range(3000):
        before = (game.score_left, game.score_right)
        events = game.step(policy.choice((UP, STAY, DOWN)), policy.choice((UP, STAY, DOWN)))
        assert cfg.ball_radius <= game.ball_y <= cfg.height - cfg.ball_radius
        assert 0 <= game.ball_x <= cfg.width
        for paddle_y in (game.left_y, game.right_y):
            assert half <= paddle_y <= cfg.height - half
        assert cfg.ball_speed <= game.ball_speed <= cfg.max_speed
        assert math.hypot(game.ball_vx, game.ball_vy) == pytest.approx(game.ball_speed)
        assert game.ball_vx != 0  # the ball always moves sideways
        gained = (game.score_left - before[0], game.score_right - before[1])
        assert gained == (int(events.point_left), int(events.point_right))
        assert sum(gained) <= 1
        assert not (events.hit_left and events.hit_right)


def test_ball_without_horizontal_speed_never_hits_a_paddle():
    game = make_game()
    place_ball(game, contact_x(game, "left"), game.left_y, 0, 3)
    events = game.step(STAY, STAY)
    assert events == StepEvents()
    assert (game.ball_x, game.ball_vx) == (contact_x(game, "left"), 0)
