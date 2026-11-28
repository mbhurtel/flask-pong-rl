"""Training smoke test: a short run must show that the agent actually learns.

Setup: 300 episodes against the ``easy`` bot with seed 0, the same seed pipeline as
``pong-rl train`` (:func:`derive_seeds`).

Choices, made deliberately so the test is deterministic and means something:

* ``epsilon_decay=0.99`` instead of the default 0.999. With the default, epsilon is still 0.74
  after 300 episodes, so the training win rate barely moves (seed 0: 0.20 in the first window,
  0.18 in the last) even though the greedy agent has learned. At 0.99 epsilon reaches its 0.05
  floor near episode 300, so the last window is played mostly greedily.
* The windows are the 100-episode rolling win rate that :func:`train` already logs
  (:data:`WIN_RATE_WINDOW`): the first 100 episodes against the last 100.
* The random-policy baseline is an untrained agent played greedily: its all-zero Q-table
  makes every action tie, and ties are broken uniformly at random. Both the trained and the
  baseline agent play 200 evaluation episodes from a freshly seeded env.
* The margins (0.05 and 0.10) make "greater" mean "clearly greater". With seed 0 the measured
  values are 0.21 -> 0.36 and 0.425 vs. 0.175, so both margins have room to spare. Across
  seeds 0-19 the last window beat the first in 19 runs and the greedy agent beat the baseline
  in all 20: the signal is real, and the fixed seed keeps it from being flaky.

Everything is seeded, so on a given platform the result is the same on every run; if a change
to the engine, env or agent makes it fail, that change altered how the agent learns. Python's
``random`` and NumPy's PCG64 are bit-identical everywhere, but the engine's ``math.sin`` and
``math.cos`` come from the platform C library, which may round differently on Windows and
Linux. Seed 0 passes on both (Windows locally, Linux in CI, about 2-3 s). If it ever fails on
only one platform, look for a diverging trajectory instead of retrying or loosening the margins.
"""

import time

import pytest

from pong_rl.agent import AgentConfig, QAgent
from pong_rl.env import PongEnv
from pong_rl.training import WIN_RATE_WINDOW, derive_seeds, evaluate, train

SEED = 0
EPISODES = 300
DIFFICULTY = "easy"
EVAL_EPISODES = 200
TIME_LIMIT_S = 60.0


@pytest.mark.slow
def test_short_training_run_learns_to_beat_a_random_policy():
    started = time.perf_counter()
    env_seed, agent_seed = derive_seeds(SEED)
    agent = QAgent(AgentConfig(epsilon_decay=0.99), seed=agent_seed)

    logs = train(PongEnv(bot_difficulty=DIFFICULTY, seed=env_seed), agent, EPISODES, log_every=0)
    first_window = logs[WIN_RATE_WINDOW - 1].win_rate
    last_window = logs[-1].win_rate

    trained = evaluate(PongEnv(bot_difficulty=DIFFICULTY, seed=env_seed), agent, EVAL_EPISODES)
    baseline = evaluate(
        PongEnv(bot_difficulty=DIFFICULTY, seed=env_seed), QAgent(seed=agent_seed), EVAL_EPISODES
    )
    elapsed = time.perf_counter() - started

    assert len(logs) == EPISODES
    assert agent.epsilon == pytest.approx(0.05, abs=0.01)  # exploration has annealed
    assert last_window > first_window + 0.05, (first_window, last_window)
    assert trained["win_rate"] > baseline["win_rate"] + 0.10, (trained, baseline)
    assert elapsed < TIME_LIMIT_S, f"the smoke test took {elapsed:.1f} s"
