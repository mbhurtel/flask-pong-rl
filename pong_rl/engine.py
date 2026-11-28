"""Pure-Python game engine for an original pong-style game.

The engine owns all game state and advances it in fixed timesteps. One call to
:meth:`Game.step` is one tick; every speed is in pixels per tick. It knows nothing about
rendering, RL or Flask.

Coordinates: the origin is the top-left corner, ``x`` grows to the right and ``y`` grows
downwards. Paddle positions are the ``y`` of the paddle centre.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

UP = -1
STAY = 0
DOWN = 1
ACTIONS = (UP, STAY, DOWN)


@dataclass(frozen=True)
class GameConfig:
    """Static parameters of the field, paddles and ball. Distances in px, speeds in px/tick."""

    width: float = 800.0
    height: float = 400.0
    paddle_width: float = 10.0
    paddle_height: float = 80.0
    paddle_margin: float = 20.0
    paddle_speed: float = 6.0
    ball_radius: float = 6.0
    ball_speed: float = 5.0
    speed_up: float = 0.5
    max_speed: float = 14.0
    max_bounce_deg: float = 60.0
    serve_angle_deg: float = 30.0

    def __post_init__(self) -> None:
        positive = (
            "width",
            "height",
            "paddle_width",
            "paddle_height",
            "paddle_speed",
            "ball_radius",
            "ball_speed",
            "max_speed",
        )
        for name in positive:
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.paddle_margin < 0 or self.speed_up < 0:
            raise ValueError("paddle_margin and speed_up must not be negative")
        if self.ball_speed > self.max_speed:
            raise ValueError("ball_speed must not exceed max_speed")
        if self.paddle_height > self.height:
            raise ValueError("paddle_height must fit in the field height")
        if 2 * self.ball_radius >= self.height:
            raise ValueError("the ball must fit in the field height")
        if 2 * (self.paddle_margin + self.paddle_width) >= self.width:
            raise ValueError("the paddles must fit in the field width")
        if not 0 <= self.max_bounce_deg < 90 or not 0 <= self.serve_angle_deg < 90:
            raise ValueError("angles must be in [0, 90) degrees")

    @property
    def left_face_x(self) -> float:
        """x of the left paddle's face (the side the ball hits)."""
        return self.paddle_margin + self.paddle_width

    @property
    def right_face_x(self) -> float:
        """x of the right paddle's face (the side the ball hits)."""
        return self.width - self.paddle_margin - self.paddle_width


@dataclass(frozen=True)
class StepEvents:
    """What happened during one tick, for higher layers to turn into rewards."""

    hit_left: bool = False
    hit_right: bool = False
    point_left: bool = False
    point_right: bool = False


class Game:
    """All game state, advanced by :meth:`step`.

    Args:
        rng: the only source of randomness (serve direction and angle). Pass
            ``random.Random(seed)`` for a reproducible game.
        config: field parameters; defaults to :class:`GameConfig`.
    """

    def __init__(self, rng: random.Random, config: GameConfig | None = None) -> None:
        self.rng = rng
        self.config = config or GameConfig()
        self.reset()

    def reset(self) -> None:
        """Centre both paddles, zero the score and serve a new ball."""
        self.left_y = self.config.height / 2
        self.right_y = self.config.height / 2
        self.score_left = 0
        self.score_right = 0
        self.tick = 0
        self._serve()

    def _serve(self) -> None:
        """Put the ball in the centre, moving toward a random side at a random angle."""
        cfg = self.config
        direction = self.rng.choice((-1, 1))
        angle = math.radians(self.rng.uniform(-cfg.serve_angle_deg, cfg.serve_angle_deg))
        self.ball_x = cfg.width / 2
        self.ball_y = cfg.height / 2
        self.ball_speed = cfg.ball_speed
        self.ball_vx = direction * cfg.ball_speed * math.cos(angle)
        self.ball_vy = cfg.ball_speed * math.sin(angle)

    def step(self, left_action: int, right_action: int) -> StepEvents:
        """Advance one tick. Each action is -1 (up), 0 (stay) or +1 (down)."""
        for action in (left_action, right_action):
            if action not in ACTIONS:
                raise ValueError(f"action must be one of {ACTIONS}, got {action!r}")

        self.left_y = self._move_paddle(self.left_y, left_action)
        self.right_y = self._move_paddle(self.right_y, right_action)

        prev_x, prev_y = self.ball_x, self.ball_y
        self.ball_x += self.ball_vx
        self.ball_y += self.ball_vy
        self._bounce_off_walls()

        hit_left = hit_right = False
        if self.ball_vx < 0:
            hit_left = self._hit_paddle(prev_x, prev_y, self.left_y, side=-1)
        elif self.ball_vx > 0:
            hit_right = self._hit_paddle(prev_x, prev_y, self.right_y, side=1)

        # The ball's centre crossing an edge scores for the opposite side.
        point_left = self.ball_x > self.config.width
        point_right = self.ball_x < 0
        if point_left:
            self.score_left += 1
        if point_right:
            self.score_right += 1
        if point_left or point_right:
            self._serve()

        self.tick += 1
        return StepEvents(
            hit_left=hit_left,
            hit_right=hit_right,
            point_left=point_left,
            point_right=point_right,
        )

    def _move_paddle(self, paddle_y: float, action: int) -> float:
        cfg = self.config
        half = cfg.paddle_height / 2
        return min(max(paddle_y + action * cfg.paddle_speed, half), cfg.height - half)

    def _bounce_off_walls(self) -> None:
        """Mirror the ball back into the field if it went past the top or bottom wall."""
        radius = self.config.ball_radius
        top, bottom = radius, self.config.height - radius
        if self.ball_y < top:
            self.ball_y = 2 * top - self.ball_y
            self.ball_vy = abs(self.ball_vy)
        elif self.ball_y > bottom:
            self.ball_y = 2 * bottom - self.ball_y
            self.ball_vy = -abs(self.ball_vy)

    def _hit_paddle(self, prev_x: float, prev_y: float, paddle_y: float, side: int) -> bool:
        """Swept collision of the ball against one paddle face; bounce it if they meet.

        ``side`` is -1 for the left paddle and +1 for the right one. Instead of checking only
        the end position, this finds where the ball's path crosses the face line during the
        tick, so a ball moving faster than the paddle is wide cannot tunnel through it. Only
        the face is solid: a ball already past the face line goes on to score.
        """
        cfg = self.config
        face_x = cfg.left_face_x if side < 0 else cfg.right_face_x
        contact_x = face_x - side * cfg.ball_radius  # ball centre when its edge touches the face

        before = (prev_x - contact_x) * -side  # >= 0 while the ball is in front of the face
        after = (self.ball_x - contact_x) * -side
        if before < 0 or after >= 0:
            return False

        fraction = before / (before - after)
        contact_y = prev_y + fraction * (self.ball_y - prev_y)
        reach = cfg.paddle_height / 2 + cfg.ball_radius
        offset = (contact_y - paddle_y) / reach  # -1 at the top edge, 0 centre, +1 bottom edge
        if abs(offset) > 1:
            return False

        angle = math.radians(offset * cfg.max_bounce_deg)
        self.ball_speed = min(self.ball_speed + cfg.speed_up, cfg.max_speed)
        self.ball_vx = -side * self.ball_speed * math.cos(angle)
        self.ball_vy = self.ball_speed * math.sin(angle)
        self.ball_x = contact_x
        self.ball_y = contact_y
        return True

    def to_dict(self) -> dict[str, Any]:
        """A JSON-serialisable frame of the dynamic state."""
        return {
            "tick": self.tick,
            "ball": {"x": self.ball_x, "y": self.ball_y, "vx": self.ball_vx, "vy": self.ball_vy},
            "paddles": {"left": self.left_y, "right": self.right_y},
            "score": {"left": self.score_left, "right": self.score_right},
        }
