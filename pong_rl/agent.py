"""Tabular Q-learning agent.

The agent knows only state tuples and action indices; it never imports the engine or the
environment. A state is ``(ball_x, ball_y, ball_vx, ball_vy, paddle_y)`` with positions in
``[0, 1]`` and speeds in ``[-1, 1]``. :func:`discretize` rounds it onto a grid that indexes the
Q-table.

Grid size: the default is 12 x 12 x 2 x 3 x 12 = 10,368 states x 3 actions (about 31k
Q-values). Twelve bins per position is about 33 px of the field height, well under the 80 px
paddle, so the agent can tell where the paddle must go. Finer grids split experience across
more cells, so each one is visited rarely and learning slows down; coarser grids merge states
that need different actions. Speeds are reduced to their sign: vx has 2 values (the ball always
moves sideways) and vy has 3 (a flat shot off the paddle centre has vy = 0). That keeps the table
small at the cost of not seeing how fast the ball is.

Persistence: :meth:`QAgent.save` writes the Q-table, every :class:`AgentConfig` field and the
current epsilon to one ``.npz`` file of plain arrays; :meth:`QAgent.load` reads it back with
``allow_pickle=False``, so loading a file cannot run code.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, fields

import numpy as np

N_ACTIONS = 3  # 0 up, 1 stay, 2 down
DEFAULT_BINS = (12, 12, 2, 3, 12)
POSITION_DIMS = (0, 1, 4)  # ball_x, ball_y, paddle_y
SIGN_BINS = {2: 2, 3: 3}  # ball_vx: -/+, ball_vy: -/0/+


@dataclass(frozen=True)
class AgentConfig:
    """Hyperparameters of the Q-learning agent.

    ``epsilon_decay`` is a multiplicative factor applied once per episode; the default reaches
    the ``epsilon_end`` floor after about 3,000 episodes.
    """

    bins: tuple[int, int, int, int, int] = DEFAULT_BINS
    alpha: float = 0.1
    gamma: float = 0.99
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay: float = 0.999

    def __post_init__(self) -> None:
        if len(self.bins) != 5:
            raise ValueError("bins must have one entry per state dimension (5)")
        for dim in POSITION_DIMS:
            if self.bins[dim] < 1:
                raise ValueError("position bins must be at least 1")
        for dim, count in SIGN_BINS.items():
            if self.bins[dim] != count:
                raise ValueError(f"bins[{dim}] is a velocity sign and must be {count}")
        if not 0 < self.alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        if not 0 <= self.gamma <= 1:
            raise ValueError("gamma must be in [0, 1]")
        if not 0 <= self.epsilon_end <= self.epsilon_start <= 1:
            raise ValueError("need 0 <= epsilon_end <= epsilon_start <= 1")
        if not 0 < self.epsilon_decay <= 1:
            raise ValueError("epsilon_decay must be in (0, 1]")


def _position_bin(value: float, n: int) -> int:
    """Bin of a position in [0, 1]; the upper edge and overshoots go into the last bin."""
    return min(max(int(value * n), 0), n - 1)


def discretize(state: tuple[float, ...], bins: tuple[int, ...] = DEFAULT_BINS) -> tuple[int, ...]:
    """Map a continuous state onto Q-table indices.

    Positions are split into ``bins`` equal-width bins and clipped to the grid (a ball that
    has just scored can sit slightly outside the field). ``ball_vx`` becomes 0 (left) or
    1 (right); ``ball_vy`` becomes 0 (up), 1 (flat) or 2 (down).
    """
    ball_x, ball_y, ball_vx, ball_vy, paddle_y = state
    return (
        _position_bin(ball_x, bins[0]),
        _position_bin(ball_y, bins[1]),
        0 if ball_vx < 0 else 1,
        0 if ball_vy < 0 else (1 if ball_vy == 0 else 2),
        _position_bin(paddle_y, bins[4]),
    )


class QAgent:
    """Q-learning agent with a NumPy Q-table and seeded epsilon-greedy exploration.

    Args:
        config: hyperparameters; defaults to :class:`AgentConfig`.
        seed: seeds the generator used for exploration and tie-breaking.
    """

    def __init__(self, config: AgentConfig | None = None, seed: int = 0) -> None:
        self.config = config or AgentConfig()
        self.rng = np.random.default_rng(seed)
        self.q = np.zeros((*self.config.bins, N_ACTIONS), dtype=np.float64)
        self.epsilon = self.config.epsilon_start

    def discretize(self, state: tuple[float, ...]) -> tuple[int, ...]:
        """Q-table index of ``state`` under this agent's bins."""
        return discretize(state, self.config.bins)

    def act(self, state: tuple[float, ...], greedy: bool = False) -> int:
        """Pick an action: random with probability epsilon (unless ``greedy``), else the best.

        Ties between equally valued actions are broken at random, so an untrained agent with
        an all-zero table does not always pick action 0.
        """
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(N_ACTIONS))
        values = self.q[self.discretize(state)]
        best = np.flatnonzero(values == values.max())
        return int(best[0]) if best.size == 1 else int(self.rng.choice(best))

    def update(
        self,
        s: tuple[float, ...],
        a: int,
        r: float,
        s_next: tuple[float, ...],
        done: bool,
    ) -> float:
        """One Q-learning step; returns the TD error.

        ``Q[s, a] += alpha * (r + gamma * max Q[s'] * (1 - done) - Q[s, a])``. On a terminal
        step the next state is ignored, since nothing follows it.
        """
        idx = (*self.discretize(s), a)
        future = 0.0 if done else float(self.q[self.discretize(s_next)].max())
        td_error = r + self.config.gamma * future - float(self.q[idx])
        self.q[idx] += self.config.alpha * td_error
        return td_error

    def decay_epsilon(self) -> float:
        """Shrink epsilon by ``epsilon_decay``, floored at ``epsilon_end``.

        Call once per episode; returns the new epsilon.
        """
        self.epsilon = max(self.config.epsilon_end, self.epsilon * self.config.epsilon_decay)
        return self.epsilon

    def save(self, path: str | os.PathLike[str]) -> None:
        """Write the Q-table, the config and the current epsilon to ``path`` (``.npz``).

        The file is written to exactly ``path``; NumPy does not append ``.npz``.
        """
        config = {name: np.asarray(value) for name, value in asdict(self.config).items()}
        with open(path, "wb") as file:
            np.savez(file, q=self.q, epsilon=np.asarray(self.epsilon), **config)

    @classmethod
    def load(cls, path: str | os.PathLike[str], seed: int = 0) -> QAgent:
        """Rebuild an agent saved with :meth:`save`.

        ``seed`` seeds the new agent's generator (the generator state is not saved). Raises
        ``ValueError`` if a field is missing, the config is invalid, the Q-table shape does not
        match the bins or epsilon is outside [0, 1].
        """
        names = [field.name for field in fields(AgentConfig)]
        with np.load(path, allow_pickle=False) as data:
            missing = sorted({"q", "epsilon", *names} - set(data.files))
            if missing:
                raise ValueError(f"{os.fspath(path)} is missing {', '.join(missing)}")
            q = data["q"]
            epsilon = float(data["epsilon"])
            values = {name: data[name] for name in names}
        values["bins"] = tuple(int(n) for n in np.ravel(values["bins"]))
        for name in names:
            if name != "bins":
                values[name] = float(values[name])
        config = AgentConfig(**values)
        expected = (*config.bins, N_ACTIONS)
        if q.shape != expected:
            raise ValueError(f"Q-table shape {q.shape} does not match the bins {expected}")
        if not 0 <= epsilon <= 1:
            raise ValueError(f"epsilon must be in [0, 1], got {epsilon}")
        agent = cls(config, seed=seed)
        agent.q = q.astype(np.float64, copy=False)
        agent.epsilon = epsilon
        return agent
