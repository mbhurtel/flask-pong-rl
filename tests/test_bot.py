import math
import random

import pytest

from pong_rl.bot import DIFFICULTIES, BotProfile, ScriptedBot
from pong_rl.engine import DOWN, STAY, UP, Game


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
    """A preset bot with no aim error, so its target is exactly the (delayed) ball y."""
    fields = {**vars(DIFFICULTIES[difficulty]), "aim_sigma": 0.0, **overrides}
    return ScriptedBot(BotProfile(**fields), random.Random(0))


def aim_target(bot: ScriptedBot, ball_y: float = 200.0, score=(0, 0)) -> float:
    """Find the y a bot is aiming at from its actions alone.

    The bot moves DOWN while its paddle is above the target and UP while below it, so
    bisecting on the paddle position finds the target. Needs speed_fraction 1 and no dead zone.
    """
    low, high = -1000.0, 1400.0
    for _ in range(50):
        mid = (low + high) / 2
        if bot.act(make_frame(ball_y=ball_y, paddle_y=mid, score=score)) == DOWN:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def aiming_bot(seed: int, aim_sigma: float = 30.0) -> ScriptedBot:
    profile = BotProfile(speed_fraction=1.0, reaction_delay=0, aim_sigma=aim_sigma, dead_zone=0.0)
    return ScriptedBot(profile, random.Random(seed))


# --- presets ----------------------------------------------------------------------------


def test_presets_exist():
    assert set(DIFFICULTIES) == {"easy", "medium", "hard"}


def test_harder_presets_are_faster():
    speeds = [DIFFICULTIES[d].speed_fraction for d in ("easy", "medium", "hard")]
    assert speeds == sorted(speeds)


def test_custom_profile_is_accepted():
    profile = BotProfile(speed_fraction=0.3, reaction_delay=2, aim_sigma=1.0, dead_zone=2.0)
    bot = ScriptedBot(profile, random.Random(0))
    assert bot.profile is profile
    assert bot.difficulty == "custom"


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


# --- reaction delay and aim error -------------------------------------------------------


def test_reaction_delay_uses_old_ball_position():
    bot = exact_bot(reaction_delay=3)
    # The ball jumps from below the paddle to above it; the bot keeps chasing the old
    # position for 3 more ticks.
    bot.act(make_frame(ball_y=350, paddle_y=200))
    actions = [bot.act(make_frame(ball_y=50, paddle_y=200)) for _ in range(4)]
    assert actions == [DOWN, DOWN, DOWN, UP]


def test_reset_clears_the_history():
    bot = exact_bot(reaction_delay=3)
    bot.act(make_frame(ball_y=350, paddle_y=200))
    bot.reset()
    assert bot.act(make_frame(ball_y=50, paddle_y=200)) == UP


def test_without_aim_error_the_bot_aims_at_the_ball():
    assert aim_target(aiming_bot(seed=0, aim_sigma=0.0)) == pytest.approx(200, abs=1e-6)


def test_aim_offset_is_resampled_only_on_a_new_rally():
    bot = aiming_bot(seed=1)
    first = aim_target(bot) - 200
    assert first != pytest.approx(0)
    assert aim_target(bot, ball_y=250) - 250 == pytest.approx(first)
    assert aim_target(bot, score=(1, 0)) - 200 != pytest.approx(first)


def test_aim_offset_follows_aim_sigma():
    offsets = [aim_target(aiming_bot(seed=seed)) - 200 for seed in range(200)]
    mean = sum(offsets) / len(offsets)
    std = (sum((o - mean) ** 2 for o in offsets) / len(offsets)) ** 0.5
    assert abs(mean) < 5
    assert 25 < std < 35


def test_same_seed_gives_same_actions():
    frames = [
        make_frame(ball_y=50 + 3 * i, paddle_y=200, vx=5 if i % 20 < 10 else -5, score=(i // 30, 0))
        for i in range(120)
    ]

    def run(seed):
        bot = make_bot("medium", seed=seed)
        return [bot.act(f) for f in frames]

    assert run(7) == run(7)


# --- against a fixed server -------------------------------------------------------------


def count_returns(difficulty: str, seed: int, rallies: int = 200) -> int:
    """Serve ``rallies`` balls at the bot from mid-field and count how many it returns.

    Each serve has a seeded random height, angle and speed; the left paddle never moves, and a
    rally ends on the bot's first hit or miss.
    """
    server = random.Random(seed)
    game = Game(random.Random(seed))
    bot = ScriptedBot(difficulty, random.Random(seed), game.config)
    returned = 0
    for _ in range(rallies):
        game.reset()
        bot.reset()
        angle = math.radians(server.uniform(-45, 45))
        speed = server.uniform(5, 10)
        game.ball_x, game.ball_y = game.config.width / 2, server.uniform(50, 350)
        game.ball_vx, game.ball_vy = speed * math.cos(angle), speed * math.sin(angle)
        while True:
            events = game.step(STAY, bot.act(game.to_dict()))
            if events.hit_right:
                returned += 1
                break
            if events.point_left:
                break
    return returned


def test_hard_returns_more_balls_than_easy():
    easy = count_returns("easy", seed=0)
    medium = count_returns("medium", seed=0)
    hard = count_returns("hard", seed=0)
    assert easy < medium <= hard
    assert hard - easy >= 40  # out of 200 rallies: a clear gap, not noise
    assert easy > 0  # beatable, but not useless


def test_rallies_are_deterministic_with_the_same_seed():
    assert count_returns("medium", seed=3) == count_returns("medium", seed=3)
