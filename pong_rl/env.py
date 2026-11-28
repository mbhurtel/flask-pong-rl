"""Gym-style environment: the agent plays the left paddle against the scripted bot.

:class:`PongEnv` wraps :class:`pong_rl.engine.Game` and :class:`pong_rl.bot.ScriptedBot`
behind ``reset()`` / ``step(action)``. One episode is one point, which keeps credit
assignment short for tabular Q-learning.

Rewards:
    * ``+1`` when the agent returns the ball.
    * ``-1`` when the agent misses; the episode ends.
    * ``0`` when the agent scores; the episode ends.
    * The episode is also cut off at ``max_steps`` (reward ``0``).
    * Shaping: ``-shaping * |paddle_y - ball_y| / height`` on every step that does not end
      the episode while the ball moves toward the agent (measured after the tick). It nudges
      the paddle toward the ball before the sparse +/-1 arrives. Pass ``shaping=0`` to switch
      it off. Terminal steps are never shaped, so a miss is exactly -1.

Shaping bound, for the default :class:`GameConfig` (a custom field changes it): the
normalised distance is at most about 0.84 and one approach lasts at most about
748 px / (5 px/tick * cos 60 deg) = ~300 ticks, so at the default 0.001 one approach costs
at most about -0.25 (typically about -0.05). That is far below the +1 for a return, so
shaping guides the agent without changing which outcome is best.

``info["event"]`` says which of these ended the episode, so a truncation at ``max_steps`` can
be told apart from a real ending.
"""

from __future__ import annotations

import operator
import random
from typing import Any, Literal

from pong_rl.bot import BotProfile, ScriptedBot
from pong_rl.engine import DOWN, STAY, UP, Game, GameConfig

ACTIONS = (UP, STAY, DOWN)  # index is the agent action: 0 up, 1 stay, 2 down
N_ACTIONS = len(ACTIONS)

State = tuple[float, float, float, float, float]


class PongEnv:
    """The agent (left paddle) against a :class:`ScriptedBot` (right paddle).

    Args:
        game_config: field parameters; defaults to :class:`GameConfig`.
        bot_difficulty: a key of :data:`pong_rl.bot.DIFFICULTIES` or a custom
            :class:`BotProfile`.
        seed: seeds every source of randomness. Episodes after one :meth:`reset` carry on
            the same streams, so they differ from each other but the sequence is reproducible.
        max_steps: an episode is cut off after this many steps.
        shaping: coefficient of the distance shaping reward; ``0`` switches it off.

    Call :meth:`reset` before the first :meth:`step` and after every episode.
    """

    def __init__(
        self,
        game_config: GameConfig | None = None,
        bot_difficulty: str | BotProfile = "medium",
        seed: int = 0,
        max_steps: int = 5000,
        shaping: float = 0.001,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        if shaping < 0:
            raise ValueError("shaping must not be negative")
        self.shaping = shaping
        self.config = game_config or GameConfig()
        self.max_steps = max_steps
        # Game() serves on construction, which would use up a draw. Build with throwaway RNGs
        # and install the seeded ones after, so reset() here and reset(seed) start alike.
        self.game = Game(random.Random(0), self.config)
        self.bot = ScriptedBot(bot_difficulty, random.Random(0), self.config)
        self.game.rng, self.bot.rng = self._make_rngs(seed)
        self._steps = 0
        self._rally = 0
        self._done = True  # no episode is running until reset()

    @staticmethod
    def _make_rngs(seed: int) -> tuple[random.Random, random.Random]:
        """Separate game and bot streams, both derived from one seed."""
        master = random.Random(seed)
        return random.Random(master.getrandbits(64)), random.Random(master.getrandbits(64))

    def reset(self, seed: int | None = None) -> State:
        """Start a new episode (a fresh serve) and return its first state.

        With ``seed``, re-seed the game and the bot first.
        """
        if seed is not None:
            self.game.rng, self.bot.rng = self._make_rngs(seed)
        self.game.reset()
        self.bot.reset()
        self._steps = 0
        self._rally = 0
        self._done = False
        return self._state()

    def step(self, action: int) -> tuple[State, float, bool, dict[str, Any]]:
        """Advance one tick with the agent's action (0 up, 1 stay, 2 down).

        Returns ``(state, reward, done, info)``. After a point the engine serves the next ball
        within the same tick, so the state returned with ``done=True`` is that new serve. It is
        never bootstrapped from, so this does not affect learning.

        ``info`` keys:
            * ``rally``: paddle hits so far this episode, by both paddles.
            * ``steps``: steps taken so far this episode.
            * ``event``: ``"miss"``, ``"point"`` or ``"max_steps"`` if the episode ended on
              this step, else ``None``.
            * ``shaping``: the shaping term included in ``reward`` (``0.0`` when none).
        """
        if self._done:
            raise RuntimeError("the episode is over; call reset() first")
        try:
            index = operator.index(action)  # ints and NumPy ints; rejects floats such as 1.0
        except TypeError:
            index = None
        if index is None or not 0 <= index < N_ACTIONS:
            raise ValueError(f"action must be an int in range({N_ACTIONS}), got {action!r}")

        bot_action = self.bot.act(self.game.to_dict())
        events = self.game.step(ACTIONS[index], bot_action)
        self._steps += 1
        self._rally += events.hit_left + events.hit_right

        reward = 0.0
        event = None
        if events.hit_left:
            reward = 1.0
        if events.point_right:
            reward, event = -1.0, "miss"
        elif events.point_left:
            event = "point"
        elif self._steps >= self.max_steps:
            event = "max_steps"

        self._done = event is not None
        shaping = 0.0
        if not self._done and self.game.ball_vx < 0:
            distance = abs(self.game.left_y - self.game.ball_y) / self.config.height
            shaping = -self.shaping * distance
            reward += shaping

        info = {"rally": self._rally, "steps": self._steps, "event": event, "shaping": shaping}
        return self._state(), reward, self._done, info

    def frame(self) -> dict[str, Any]:
        """The current engine frame, for viewers."""
        return self.game.to_dict()

    def _state(self) -> State:
        return observe(self.game)


def observe(game: Game, side: Literal["left", "right"] = "left") -> State:
    """One paddle's view of ``game``, as the agent sees it.

    ``(ball_x, ball_y, ball_vx, ball_vy, paddle_y)``, positions in [0, 1], speeds in [-1, 1].
    Shared by :class:`PongEnv` and the viewer's match runner, so a trained agent sees the
    same state in both.

    ``side="right"`` mirrors the field left to right: ``ball_x`` becomes the distance from the
    right edge and ``ball_vx`` flips sign, so a ball coming toward the right paddle looks like
    one coming toward the left paddle in training. ``y`` is not mirrored, so the agent's up and
    down actions keep their meaning and a Q-table trained on the left paddle plays the right
    one unchanged.
    """
    if side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")
    cfg = game.config
    if side == "left":
        ball_x, ball_vx, paddle_y = game.ball_x, game.ball_vx, game.left_y
    else:
        ball_x, ball_vx, paddle_y = cfg.width - game.ball_x, -game.ball_vx, game.right_y
    return (
        ball_x / cfg.width,
        game.ball_y / cfg.height,
        ball_vx / cfg.max_speed,
        game.ball_vy / cfg.max_speed,
        paddle_y / cfg.height,
    )
