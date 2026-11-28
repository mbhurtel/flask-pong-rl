"""Run :func:`pong_rl.training.train` in a background thread and follow it safely.

The web dashboard starts and stops training from request handlers while the training itself
runs in its own thread. :class:`TrainingManager` is the only place they meet, and every piece
of state they share is read and written under one :class:`threading.Lock`:

- the training thread appends one metric point per episode from the ``train()`` callback;
- request handlers read :meth:`TrainingManager.snapshot`, which copies what they need under the
  lock, so they never see a half-updated history or hold a reference into shared state;
- :meth:`TrainingManager.stop` sets a :class:`threading.Event` that the callback checks, so
  training stops cleanly after the current episode.

When a run ends (finished or stopped), its Q-table is wrapped in a read-only :class:`Policy`
and swapped in with a single reference assignment under the lock, so viewers either get the old
policy or the new one, never a table that is still being trained.

The manager knows nothing about Flask; it only takes :class:`TrainingParams` and hands out
dicts and policies.
"""

from __future__ import annotations

import logging
import threading
from collections import deque
from dataclasses import asdict, dataclass
from typing import Any, Literal

from pong_rl.agent import QAgent
from pong_rl.bot import DIFFICULTIES
from pong_rl.env import PongEnv
from pong_rl.match import Policy
from pong_rl.training import WIN_RATE_WINDOW, EpisodeLog, derive_seeds, train

logger = logging.getLogger(__name__)

MAX_HISTORY = 2_000  # metric points kept per run, so memory stays bounded
REWARD_WINDOW = WIN_RATE_WINDOW  # episodes in the rolling mean reward

Status = Literal["idle", "running", "finished", "stopped", "error"]


@dataclass(frozen=True)
class TrainingParams:
    """What to train: ``episodes`` (at least 1) against the ``difficulty`` bot with ``seed``."""

    episodes: int
    difficulty: str
    seed: int

    def __post_init__(self) -> None:
        if isinstance(self.episodes, bool) or not isinstance(self.episodes, int):
            raise ValueError("episodes must be an int")
        if self.episodes < 1:
            raise ValueError("episodes must be at least 1")
        if self.difficulty not in DIFFICULTIES:
            raise ValueError(f"difficulty must be one of {sorted(DIFFICULTIES)}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("seed must be an int")
        if self.seed < 0:
            raise ValueError("seed must not be negative")


class TrainingManager:
    """Owns at most one training run at a time and the policy the last run produced."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        # Everything below is shared with the training thread: touch it only under _lock.
        self._status: Status = "idle"
        self._run = 0
        self._params: TrainingParams | None = None
        self._episode = 0
        self._error: str | None = None
        self._history: deque[dict[str, float | int]] = deque(maxlen=MAX_HISTORY)
        self._policy: Policy | None = None

    def start(self, params: TrainingParams) -> bool:
        """Start a run in a new thread; return ``False`` if one is already running."""
        with self._lock:
            if self._status == "running":
                return False
            self._status = "running"
            self._run += 1
            self._params = params
            self._episode = 0
            self._error = None
            self._history = deque(maxlen=MAX_HISTORY)
            self._stop.clear()
            thread = threading.Thread(
                target=self._run_training,
                args=(params,),
                name=f"training-run-{self._run}",
                daemon=True,
            )
            self._thread = thread
        thread.start()
        return True

    def stop(self) -> bool:
        """Ask the running run to stop after its current episode; ``False`` if none runs."""
        with self._lock:
            if self._status != "running":
                return False
            self._stop.set()
            return True

    def wait(self, timeout: float | None = None) -> bool:
        """Wait for the current run's thread to end; ``True`` if no run is left running."""
        with self._lock:
            thread = self._thread
        if thread is not None:
            thread.join(timeout)
            return not thread.is_alive()
        return True

    def snapshot(self, since: int = 0) -> dict[str, Any]:
        """A copy of the status, params and the metric points with ``episode > since``.

        The result shares nothing with the manager, so callers may keep or change it.
        """
        with self._lock:
            return {
                "status": self._status,
                "run": self._run,
                "params": asdict(self._params) if self._params is not None else None,
                "episode": self._episode,
                "error": self._error,
                "history": [dict(point) for point in self._history if point["episode"] > since],
            }

    def policy(self) -> Policy | None:
        """The read-only policy from the last run that ended, or ``None`` before the first."""
        with self._lock:
            return self._policy

    def _run_training(self, params: TrainingParams) -> None:
        recent_rewards: deque[float] = deque(maxlen=REWARD_WINDOW)

        def on_episode(log: EpisodeLog) -> bool:
            recent_rewards.append(log.total_reward)
            point = {
                "episode": log.episode,
                "reward": sum(recent_rewards) / len(recent_rewards),
                "win_rate": log.win_rate,
                "epsilon": log.epsilon,
            }
            with self._lock:
                self._history.append(point)
                self._episode = log.episode
            return not self._stop.is_set()

        try:
            env_seed, agent_seed = derive_seeds(params.seed)
            env = PongEnv(bot_difficulty=params.difficulty, seed=env_seed)
            agent = QAgent(seed=agent_seed)
            train(env, agent, params.episodes, log_every=0, callback=on_episode)
            policy = Policy(agent.q, agent.config, trained=True)  # copied outside the lock
        except Exception as error:
            logger.exception("training run failed")
            with self._lock:
                self._status = "error"
                self._error = str(error) or type(error).__name__
            return

        with self._lock:
            self._policy = policy
            # A stop that arrives after the last episode does not count: the run completed.
            self._status = "stopped" if self._episode < params.episodes else "finished"
            status, episode = self._status, self._episode
        logger.info("training run %s after %d episodes", status, episode)
