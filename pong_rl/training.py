"""Headless training and evaluation of a :class:`QAgent` in a :class:`PongEnv`.

:func:`train` runs Q-learning episode by episode and returns one :class:`EpisodeLog` per
episode. An optional callback sees every log as it is made, which is how the CLI streams JSONL
and how the web dashboard will follow training; returning ``False`` from it stops training.
:func:`evaluate` plays greedy episodes without learning.

Reproducibility: :func:`derive_seeds` turns one seed into the env seed (which the env splits
further into the game and bot streams) and the agent seed, so a single number fixes every RNG
and two runs with the same seed produce identical logs.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np

from pong_rl.agent import QAgent
from pong_rl.env import PongEnv

Outcome = Literal["win", "loss", "timeout"]
OUTCOMES: dict[str, Outcome] = {"point": "win", "miss": "loss", "max_steps": "timeout"}
WIN_RATE_WINDOW = 100  # episodes in the rolling win rate


@dataclass(frozen=True)
class EpisodeLog:
    """What happened in one training episode.

    Attributes:
        episode: 1-based episode number.
        total_reward: sum of the rewards, shaping included.
        rally: paddle hits by both players during the episode.
        outcome: ``"win"`` (the agent scored), ``"loss"`` (it missed) or ``"timeout"``
            (cut off at ``max_steps``).
        epsilon: the exploration rate used during the episode (before it decayed).
        win_rate: share of wins over the last :data:`WIN_RATE_WINDOW` episodes, this one
            included.
    """

    episode: int
    total_reward: float
    rally: int
    outcome: Outcome
    epsilon: float
    win_rate: float


def derive_seeds(seed: int) -> tuple[int, int]:
    """Split one non-negative seed into independent ``(env_seed, agent_seed)``."""
    env_seed, agent_seed = np.random.SeedSequence(seed).generate_state(2)
    return int(env_seed), int(agent_seed)


def run_episode(env: PongEnv, agent: QAgent, learn: bool) -> tuple[float, int, Outcome]:
    """Play one episode; with ``learn``, act epsilon-greedily and update after every step.

    Returns ``(total_reward, rally, outcome)``.
    """
    state = env.reset()
    total_reward = 0.0
    done = False
    while not done:
        action = agent.act(state, greedy=not learn)
        next_state, reward, done, info = env.step(action)
        if learn:
            agent.update(state, action, reward, next_state, done)
        total_reward += reward
        state = next_state
    return total_reward, info["rally"], OUTCOMES[info["event"]]


def train(
    env: PongEnv,
    agent: QAgent,
    episodes: int,
    log_every: int,
    callback: Callable[[EpisodeLog], bool | None] | None = None,
) -> list[EpisodeLog]:
    """Train ``agent`` for up to ``episodes`` episodes and return their logs.

    Epsilon decays once after every episode. Every ``log_every`` episodes a compact progress
    line is printed (``0`` turns it off). ``callback`` is called with each log; if it returns
    ``False`` (not merely a falsy value such as ``None``), training stops after that episode.
    """
    if episodes < 1:
        raise ValueError("episodes must be at least 1")
    if log_every < 0:
        raise ValueError("log_every must not be negative")

    logs: list[EpisodeLog] = []
    recent_wins: deque[bool] = deque(maxlen=WIN_RATE_WINDOW)
    for episode in range(1, episodes + 1):
        epsilon = agent.epsilon
        total_reward, rally, outcome = run_episode(env, agent, learn=True)
        agent.decay_epsilon()
        recent_wins.append(outcome == "win")
        log = EpisodeLog(
            episode=episode,
            total_reward=total_reward,
            rally=rally,
            outcome=outcome,
            epsilon=epsilon,
            win_rate=sum(recent_wins) / len(recent_wins),
        )
        logs.append(log)
        if log_every and episode % log_every == 0:
            print(_progress_line(logs[-log_every:], episodes))
        if callback is not None and callback(log) is False:
            break
    return logs


def _progress_line(window: list[EpisodeLog], episodes: int) -> str:
    """One line summarising the last ``window`` episodes."""
    last = window[-1]
    mean_reward = sum(log.total_reward for log in window) / len(window)
    mean_rally = sum(log.rally for log in window) / len(window)
    width = len(str(episodes))
    return (
        f"episode {last.episode:>{width}}/{episodes}  reward {mean_reward:+.3f}  "
        f"rally {mean_rally:5.2f}  win {last.win_rate:6.1%}  epsilon {last.epsilon:.3f}"
    )


def evaluate(env: PongEnv, agent: QAgent, episodes: int) -> dict[str, float]:
    """Play ``episodes`` greedy episodes without learning.

    The Q-table and epsilon are left untouched. Returns ``episodes``, ``win_rate``,
    ``loss_rate``, ``timeout_rate`` and ``avg_rally``.
    """
    if episodes < 1:
        raise ValueError("episodes must be at least 1")
    counts = dict.fromkeys(OUTCOMES.values(), 0)
    total_rally = 0
    for _ in range(episodes):
        _, rally, outcome = run_episode(env, agent, learn=False)
        counts[outcome] += 1
        total_rally += rally
    return {
        "episodes": episodes,
        "win_rate": counts["win"] / episodes,
        "loss_rate": counts["loss"] / episodes,
        "timeout_rate": counts["timeout"] / episodes,
        "avg_rally": total_rally / episodes,
    }
