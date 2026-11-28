"""Scripted opponent that controls the right paddle by tracking the ball.

The bot only reads engine frames (the dict from :meth:`pong_rl.engine.Game.to_dict`) and
returns an action; it never changes game state. Difficulty presets make it beatable by
limiting how fast it moves, delaying what it sees and adding aim error.
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Any

from pong_rl.engine import DOWN, STAY, UP, GameConfig


@dataclass(frozen=True)
class BotProfile:
    """How well the bot plays.

    Attributes:
        speed_fraction: average paddle speed as a fraction of full speed, in (0, 1].
        reaction_delay: how many ticks old the ball position the bot sees is.
        aim_sigma: standard deviation (px) of the Gaussian offset on the target y.
        dead_zone: the bot holds still when its paddle is this close (px) to the target.
    """

    speed_fraction: float
    reaction_delay: int
    aim_sigma: float
    dead_zone: float

    def __post_init__(self) -> None:
        if not 0 < self.speed_fraction <= 1:
            raise ValueError("speed_fraction must be in (0, 1]")
        if self.reaction_delay < 0 or self.aim_sigma < 0 or self.dead_zone < 0:
            raise ValueError("reaction_delay, aim_sigma and dead_zone must not be negative")


DIFFICULTIES: dict[str, BotProfile] = {
    "easy": BotProfile(speed_fraction=0.5, reaction_delay=8, aim_sigma=30.0, dead_zone=4.0),
    "medium": BotProfile(speed_fraction=0.6, reaction_delay=6, aim_sigma=20.0, dead_zone=4.0),
    "hard": BotProfile(speed_fraction=1.0, reaction_delay=1, aim_sigma=5.0, dead_zone=4.0),
}


class ScriptedBot:
    """Ball-tracking opponent for the right paddle.

    Args:
        difficulty: one of the keys of :data:`DIFFICULTIES`, or a custom :class:`BotProfile`.
        rng: the only source of randomness. Pass ``random.Random(seed)`` for a reproducible bot.
        config: field parameters (the frame does not carry the field size); defaults to
            :class:`GameConfig`.
    """

    def __init__(
        self,
        difficulty: str | BotProfile,
        rng: random.Random,
        config: GameConfig | None = None,
    ) -> None:
        if isinstance(difficulty, BotProfile):
            self.difficulty = "custom"
            self.profile = difficulty
        elif difficulty in DIFFICULTIES:
            self.difficulty = difficulty
            self.profile = DIFFICULTIES[difficulty]
        else:
            raise ValueError(
                f"unknown difficulty {difficulty!r}; expected one of {sorted(DIFFICULTIES)}"
            )
        self.rng = rng
        self.config = config or GameConfig()
        self.reset()

    def reset(self) -> None:
        """Forget everything seen so far, for a new episode."""
        self._move_credit = 0.0
        self._seen: deque[tuple[float, float]] = deque(maxlen=self.profile.reaction_delay + 1)
        self._score: tuple[int, int] | None = None
        self._aim_offset = 0.0

    def act(self, frame: dict[str, Any]) -> int:
        """Return -1 (up), 0 (stay) or +1 (down) for the right paddle."""
        ball = frame["ball"]
        paddle_y = frame["paddles"]["right"]

        score = (frame["score"]["left"], frame["score"]["right"])
        if score != self._score:  # first frame, or a point ended the rally
            self._score = score
            self._aim_offset = self.rng.gauss(0.0, self.profile.aim_sigma)

        # The oldest entry is the ball as it was reaction_delay ticks ago (or the first
        # frame seen, until the history fills up). The history is not cleared on a new
        # rally: for reaction_delay ticks after a point the bot still reacts to the last
        # ball, like a player who has not yet noticed the serve.
        self._seen.append((ball["y"], ball["vx"]))
        seen_y, seen_vx = self._seen[0]

        # Track the ball while it approaches; drift back to the centre while it moves away.
        target = seen_y + self._aim_offset if seen_vx > 0 else self.config.height / 2

        error = target - paddle_y
        if abs(error) <= self.profile.dead_zone:
            return STAY

        # Discrete actions move at full speed, so a slower bot moves only on some ticks.
        self._move_credit += self.profile.speed_fraction
        if self._move_credit < 1:
            return STAY
        self._move_credit -= 1
        return DOWN if error > 0 else UP
