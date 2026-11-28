import random

import pytest

from pong_rl.bot import DIFFICULTIES, BotProfile, ScriptedBot
from pong_rl.engine import DOWN, STAY, UP


def make_bot(difficulty: str = "hard", seed: int = 0) -> ScriptedBot:
    return ScriptedBot(difficulty, random.Random(seed))


def make_frame(ball_y: float, paddle_y: float, vx: float = 5.0, score=(0, 0)) -> dict:
    return {
        "tick": 0,
        "ball": {"x": 400.0, "y": ball_y, "vx": vx, "vy": 0.0},
        "paddles": {"left": 200.0, "right": paddle_y},
        "score": {"left": score[0], "right": score[1]},
    }


def exact_bot(difficulty: str = "hard", **overrides) -> ScriptedBot:
    """A bot with no aim error, so its target is exactly the (delayed) ball y."""
    bot = make_bot(difficulty)
    fields = {**vars(bot.profile), "aim_sigma": 0.0, **overrides}
    bot.profile = BotProfile(**fields)
    bot.reset()
    return bot


# --- presets ----------------------------------------------------------------------------


def test_presets_exist():
    assert set(DIFFICULTIES) == {"easy", "medium", "hard"}


def test_harder_presets_are_faster():
    speeds = [DIFFICULTIES[d].speed_fraction for d in ("easy", "medium", "hard")]
    assert speeds == sorted(speeds)


def test_unknown_difficulty_raises():
    with pytest.raises(ValueError, match="unknown difficulty"):
        ScriptedBot("impossible", random.Random(0))


@pytest.mark.parametrize(
    "overrides", [{"speed_fraction": 0}, {"speed_fraction": 1.5}, {"reaction_delay": -1}]
)
def test_invalid_profile_is_rejected(overrides):
    fields = {"speed_fraction": 1.0, "reaction_delay": 0, "aim_sigma": 0.0, "dead_zone": 4.0}
    with pytest.raises(ValueError):
        BotProfile(**{**fields, **overrides})


# --- tracking ---------------------------------------------------------------------------


def test_moves_toward_ball_when_approaching():
    assert exact_bot().act(make_frame(ball_y=50, paddle_y=200)) == UP
    assert exact_bot().act(make_frame(ball_y=350, paddle_y=200)) == DOWN


def test_stays_inside_dead_zone():
    bot = exact_bot()
    assert bot.act(make_frame(ball_y=203, paddle_y=200)) == STAY
    assert bot.act(make_frame(ball_y=197, paddle_y=200)) == STAY


def test_returns_to_centre_when_ball_moves_away():
    bot = exact_bot()
    assert bot.act(make_frame(ball_y=50, paddle_y=300, vx=-5)) == UP
    assert bot.act(make_frame(ball_y=350, paddle_y=100, vx=-5)) == DOWN


@pytest.mark.parametrize(("difficulty", "expected"), [("easy", 50), ("hard", 100)])
def test_speed_fraction_limits_moves(difficulty, expected):
    bot = exact_bot(difficulty, reaction_delay=0)
    frame = make_frame(ball_y=10, paddle_y=390)
    moves = sum(bot.act(frame) != STAY for _ in range(100))
    assert moves == expected
