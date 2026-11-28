"""A continuous agent-vs-bot match for viewers.

Training plays one point per episode and resets the score. A viewer wants a running game
instead: :class:`Match` keeps the score across points, counts the current rally and produces
JSON frames that carry the field size, so a client can draw them without knowing any
constants. It knows nothing about Flask; the web layer only iterates over its frames.

The agent plays greedily from a :class:`Policy`, a read-only snapshot of a Q-table that any
number of matches (one per viewer) can share. :func:`load_policy` makes one from a saved
Q-table, or an untrained (all-zero) one when there is no usable file. An all-zero table makes
every action tie, so the untrained agent moves at random.
"""

from __future__ import annotations

import logging
import os
import random
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from pong_rl.agent import N_ACTIONS, AgentConfig, QAgent
from pong_rl.bot import BotProfile, ScriptedBot
from pong_rl.engine import Game, GameConfig, StepEvents
from pong_rl.env import ACTIONS, observe

logger = logging.getLogger(__name__)


@dataclass(frozen=True, eq=False)
class Policy:
    """A read-only Q-table and the agent config it was trained with.

    Attributes:
        q: the Q-table. The policy keeps a private read-only copy, so the matches that
            share it cannot change it and later changes to the source array do not leak in.
        config: the agent config (the bins decide how states index ``q``).
        trained: ``False`` for the all-zero fallback table.
    """

    q: np.ndarray
    config: AgentConfig
    trained: bool

    def __post_init__(self) -> None:
        q = np.array(self.q, dtype=np.float64)  # always a private copy
        expected = (*self.config.bins, N_ACTIONS)
        if q.shape != expected:
            raise ValueError(f"Q-table shape {q.shape} does not match the bins {expected}")
        q.setflags(write=False)
        object.__setattr__(self, "q", q)

    @classmethod
    def untrained(cls) -> Policy:
        """An all-zero table: every action ties, so the agent moves at random."""
        config = AgentConfig()
        return cls(np.zeros((*config.bins, N_ACTIONS)), config, trained=False)


def load_policy(path: str | os.PathLike[str] | None) -> Policy:
    """Load the Q-table at ``path``, or fall back to an untrained policy.

    A missing ``path`` (``None`` or no such file) falls back silently. A file that exists but
    cannot be loaded falls back with a warning in the log, so a bad file never takes the
    viewer down.
    """
    if path is None or not Path(path).is_file():
        return Policy.untrained()
    try:
        agent = QAgent.load(path)
    except (OSError, EOFError, ValueError, zipfile.BadZipFile) as error:
        logger.warning(
            "could not load the Q-table at %s, using an untrained agent: %s", path, error
        )
        return Policy.untrained()
    return Policy(agent.q, agent.config, trained=True)


def field_info(config: GameConfig) -> dict[str, float]:
    """The field sizes a client needs to draw a frame, so it knows no game constants."""
    return {
        "width": config.width,
        "height": config.height,
        "paddle_width": config.paddle_width,
        "paddle_height": config.paddle_height,
        "paddle_margin": config.paddle_margin,
        "ball_radius": config.ball_radius,
    }


def next_rally(rally: int, events: StepEvents) -> int:
    """The rally after a tick: it counts paddle hits and restarts at 0 after a point."""
    if events.point_left or events.point_right:
        return 0
    return rally + events.hit_left + events.hit_right


class Match:
    """The greedy agent (left paddle) against a :class:`ScriptedBot` (right paddle).

    Args:
        policy: the agent's Q-table; it is shared, never copied or changed.
        difficulty: a key of :data:`pong_rl.bot.DIFFICULTIES` or a custom :class:`BotProfile`.
        seed: one seed for the game, the bot and the agent's tie-breaking.
        config: field parameters; defaults to :class:`GameConfig`.
    """

    def __init__(
        self,
        policy: Policy,
        difficulty: str | BotProfile = "medium",
        seed: int = 0,
        config: GameConfig | None = None,
    ) -> None:
        self.policy = policy
        self.config = config or GameConfig()
        game_seed, bot_seed, agent_seed = np.random.SeedSequence(seed).generate_state(3)
        self.bot = ScriptedBot(difficulty, random.Random(int(bot_seed)), self.config)
        self.game = Game(random.Random(int(game_seed)), self.config)
        self.agent = QAgent(policy.config, seed=int(agent_seed))
        self.agent.q = policy.q
        self.rally = 0

    def step(self) -> None:
        """Advance one tick. The rally counts paddle hits and restarts at 0 after a point."""
        action = self.agent.act(observe(self.game), greedy=True)
        bot_action = self.bot.act(self.game.to_dict())
        events = self.game.step(ACTIONS[action], bot_action)
        self.rally = next_rally(self.rally, events)

    def frame(self) -> dict[str, Any]:
        """A JSON-serialisable frame: the engine state plus what a viewer needs to draw it."""
        return {
            **self.game.to_dict(),
            "rally": self.rally,
            "field": field_info(self.config),
            "agent": "trained" if self.policy.trained else "untrained",
            "difficulty": self.bot.difficulty,
        }
