"""Human play mode: a person on the left paddle against the bot or the trained agent.

Each browser tab gets its own :class:`PlaySession`: one server-side game, keyed by a random
session id. Two threads touch a session at once: the SSE frame loop advances the game while
``POST /input`` request handlers change the human's action. Every read and write of the game
and the action therefore happens under the session's own :class:`threading.Lock`, and a frame
leaves the session as a freshly built dict, so the stream never holds a reference into it.

The human's action is a held state, not a key press: it stays until the next input, so the
browser only sends a message when a key goes down or up.

:class:`PlayRegistry` owns the sessions. It hands out ids from :mod:`secrets` (an id is a
capability: whoever knows it can steer that paddle, so it must not be guessable from a seed),
drops sessions that have been idle longer than the timeout and caps how many exist at once.
Expired sessions are removed lazily on every create and lookup, so no cleanup thread is needed.
Lock order: the registry lock may be held while taking a session lock, never the reverse.

The module knows nothing about Flask; the web layer only calls these methods.
"""

from __future__ import annotations

import random
import secrets
import threading
import time
from collections.abc import Callable
from typing import Any, Literal

import numpy as np

from pong_rl.agent import QAgent
from pong_rl.bot import DIFFICULTIES, ScriptedBot
from pong_rl.engine import DOWN, STAY, UP, Game, GameConfig
from pong_rl.env import ACTIONS, observe
from pong_rl.match import Policy, field_info, next_rally

Opponent = Literal["bot", "agent"]
OPPONENTS: tuple[Opponent, ...] = ("bot", "agent")
HUMAN_ACTIONS = {"up": UP, "stay": STAY, "down": DOWN}


class PlaySession:
    """One game: the human (left paddle) against a bot or the greedy agent (right paddle).

    Args:
        session_id: the key the registry stores this session under.
        opponent: ``"bot"`` or ``"agent"``. An ``"agent"`` with an untrained policy falls back
            to the bot, and :attr:`fallback` says so.
        difficulty: the bot's difficulty, a key of :data:`pong_rl.bot.DIFFICULTIES`. It is used
            only when the bot plays.
        policy: the agent's read-only Q-table; shared, never copied or changed.
        seed: one seed for the game, the bot and the agent's tie-breaking.
        clock: returns the time in seconds, for the idle timeout.
        config: field parameters; defaults to :class:`GameConfig`.
    """

    def __init__(
        self,
        session_id: str,
        opponent: Opponent,
        difficulty: str,
        policy: Policy,
        seed: int = 0,
        clock: Callable[[], float] = time.monotonic,
        config: GameConfig | None = None,
    ) -> None:
        if opponent not in OPPONENTS:
            raise ValueError(f"opponent must be one of {OPPONENTS}, got {opponent!r}")
        if difficulty not in DIFFICULTIES:
            raise ValueError(f"difficulty must be one of {sorted(DIFFICULTIES)}")
        self.session_id = session_id
        self.requested: Opponent = opponent
        self.fallback = opponent == "agent" and not policy.trained
        self.opponent: Opponent = "bot" if self.fallback else opponent
        self.difficulty = difficulty
        self.config = config or GameConfig()
        self._clock = clock
        game_seed, bot_seed, agent_seed = np.random.SeedSequence(seed).generate_state(3)
        self._lock = threading.Lock()
        # Everything below is shared between the frame loop and input handlers: use _lock.
        self._game = Game(random.Random(int(game_seed)), self.config)
        self._bot = ScriptedBot(difficulty, random.Random(int(bot_seed)), self.config)
        self._agent = QAgent(policy.config, seed=int(agent_seed))
        self._agent.q = policy.q
        self._human_action = STAY
        self._rally = 0
        self._last_seen = clock()
        self._stream = 0  # id of the frame stream allowed to advance the game

    def set_action(self, action: str) -> None:
        """Hold ``"up"``, ``"down"`` or ``"stay"`` until the next call."""
        if action not in HUMAN_ACTIONS:
            raise ValueError(f"action must be one of {sorted(HUMAN_ACTIONS)}, got {action!r}")
        with self._lock:
            self._human_action = HUMAN_ACTIONS[action]
            self._last_seen = self._clock()

    def step(self) -> None:
        """Advance one tick with the human's held action and the opponent's choice."""
        with self._lock:
            if self.opponent == "agent":
                index = self._agent.act(observe(self._game, "right"), greedy=True)
                opponent_action = ACTIONS[index]
            else:
                opponent_action = self._bot.act(self._game.to_dict())
            events = self._game.step(self._human_action, opponent_action)
            self._rally = next_rally(self._rally, events)

    def frame(self) -> dict[str, Any]:
        """A new JSON-serialisable frame; it also marks the session as in use."""
        with self._lock:
            self._last_seen = self._clock()
            return {
                **self._game.to_dict(),
                "rally": self._rally,
                "field": field_info(self.config),
                "opponent": self.opponent,
                "difficulty": self.difficulty if self.opponent == "bot" else None,
            }

    def attach_stream(self) -> int:
        """Register a new frame stream and return its id; any older stream must stop.

        Only one stream may advance the game, or a reconnecting tab would run it twice as
        fast. The newest stream wins, so a reconnect never waits for the old one to notice.
        """
        with self._lock:
            self._stream += 1
            self._last_seen = self._clock()
            return self._stream

    def is_current_stream(self, stream_id: int) -> bool:
        """``True`` while ``stream_id`` is the stream allowed to advance the game."""
        with self._lock:
            return self._stream == stream_id

    def idle_for(self, now: float) -> float:
        """Seconds since the last input, frame or stream attach."""
        with self._lock:
            return now - self._last_seen


class PlayRegistry:
    """Creates play sessions under random ids and expires the idle ones.

    Args:
        idle_timeout: seconds without input or frames after which a session is removed.
        max_sessions: at most this many sessions exist at once.
        clock: returns the time in seconds; shared with the sessions it creates.
        new_id: returns a fresh session id.
    """

    def __init__(
        self,
        idle_timeout: float = 60.0,
        max_sessions: int = 32,
        clock: Callable[[], float] = time.monotonic,
        new_id: Callable[[], str] = lambda: secrets.token_urlsafe(16),
    ) -> None:
        if idle_timeout <= 0:
            raise ValueError("idle_timeout must be positive")
        if max_sessions < 1:
            raise ValueError("max_sessions must be at least 1")
        self.idle_timeout = idle_timeout
        self.max_sessions = max_sessions
        self._clock = clock
        self._new_id = new_id
        self._lock = threading.Lock()
        self._sessions: dict[str, PlaySession] = {}

    def create(
        self, opponent: Opponent, difficulty: str, policy: Policy, seed: int = 0
    ) -> PlaySession | None:
        """A new session, or ``None`` when ``max_sessions`` are already in use."""
        with self._lock:
            self._purge_locked()
            if len(self._sessions) >= self.max_sessions:
                return None
            session_id = self._new_id()
            while session_id in self._sessions:  # only a custom new_id could repeat
                session_id = self._new_id()
            session = PlaySession(session_id, opponent, difficulty, policy, seed, self._clock)
            self._sessions[session_id] = session
            return session

    def get(self, session_id: str) -> PlaySession | None:
        """The live session with ``session_id``, or ``None`` if unknown or expired."""
        with self._lock:
            self._purge_locked()
            return self._sessions.get(session_id)

    def purge(self) -> int:
        """Remove the sessions idle for longer than the timeout; return how many."""
        with self._lock:
            return self._purge_locked()

    def __len__(self) -> int:
        with self._lock:
            return len(self._sessions)

    def _purge_locked(self) -> int:
        now = self._clock()
        expired = [
            session_id
            for session_id, session in self._sessions.items()
            if session.idle_for(now) > self.idle_timeout
        ]
        for session_id in expired:
            del self._sessions[session_id]
        return len(expired)
