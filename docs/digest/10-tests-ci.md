# #10: Tests across all layers and GitHub Actions CI with a training smoke test

PR: #23 · Branch: `feat/10-tests-ci`

## Must Understand

**A smoke test proves learning, not just that the code runs.** `tests/test_smoke.py` trains 300
episodes with seed 0 against the `easy` bot and makes three claims. First, the rolling win rate
over the last 100 episodes beats the first 100 by more than 0.05 (measured: 0.21 → 0.36).
Second, the greedy agent beats a random policy by more than 0.10 over 200 evaluation episodes
(0.425 vs. 0.175). Third, it finishes in under 60 s (about 2 s locally, 2.84 s on CI). Each
unit test checks one piece, such as the Bellman update or the reward. Only this test fails if
the pieces stop adding up, for example a reward sign flip that every unit test still accepts.
The windows are the `win_rate` field `train()` already logs (`WIN_RATE_WINDOW = 100`):
`logs[99].win_rate` against `logs[-1].win_rate`.

**Pick the test's hyperparameters so it measures something.** With the default
`epsilon_decay=0.999`, epsilon is still `0.999^300 ≈ 0.74` at episode 300. The agent acts
mostly at random during training, so the training win rate goes from 0.20 to 0.18 even though
the greedy agent has learned. A test written that way would pass or fail on noise. The smoke
test uses `AgentConfig(epsilon_decay=0.99)`, where `0.99^300 ≈ 0.049` reaches the 0.05 floor
right at the end. The test asserts this (`agent.epsilon ≈ 0.05`), so a later change to the
decay can't quietly undo the reasoning. The issue said: don't retry a flaky test, fix the seed
or the thresholds deliberately and write down why. A seed sweep showed how much signal there is:
over seeds 0-19 the window check passed 19 times and the baseline check 20 times. Seed 0 has
room on both margins.

**A random baseline for free: an untrained agent with random tie-breaks.** `QAgent.act()`
breaks ties between equal Q-values at random (`rng.choice(best)`). An agent with an all-zero
table therefore ties on every action and plays uniformly at random, even with `greedy=True`.
So `evaluate(env, QAgent(seed=agent_seed), 200)` is the random-policy baseline, run through the
same `evaluate()` path as the trained agent. Both play from a freshly seeded
`PongEnv(seed=env_seed)`, so they face the same first serve and the same bot RNG stream.

**Invariants catch what example tests miss.** Most engine tests place the ball by hand and check
one bounce. `test_random_play_keeps_the_state_inside_the_field` (`tests/test_engine.py`) instead
plays 3,000 ticks of seeded random actions on 5 seeds. After every tick it checks the rules
that must always hold: the ball between the walls, the paddles inside the field, the speed
between the serve speed and `max_speed` (matching `hypot(vx, vy)`), `ball_vx != 0`, and at most
one point per tick, matching the `StepEvents`. That covers wall-and-paddle combinations nobody
would write out by hand. The agent tests apply the same idea to learning:
`test_repeated_updates_converge_to_a_fixed_target` checks `Q_n = r(1 - (1-α)^n)`, and the
one-state bandit checks that greedy `act()` picks the action with the highest reward.

**CI runs the exact local checks on a clean Linux machine.** `.github/workflows/ci.yml` runs on
every pull request and every push to `main` (ubuntu-latest, Python 3.12). It installs with
`pip install -e ".[dev]"`, then runs `pre-commit run --all-files` and the full `pytest`, smoke
test included. These are the same two commands as AGENTS.md step 5, so "passes locally" and
"passes CI" mean the same thing, apart from the OS. The pip cache is keyed on `pyproject.toml`,
and `~/.cache/pre-commit` is cached on the config hash, so repeat runs skip downloads. Branch
pushes don't trigger it, because the PR already runs it. A new push to the same ref cancels
the older run (`concurrency`), and the token is read-only (`permissions: contents: read`).

## Good to Know

- **Markers and `--strict-markers`.** `slow` is registered in `pyproject.toml`, and `addopts`
  includes `--strict-markers`, so a typo like `@pytest.mark.slwo` is an error, not a silently
  unmarked test. `pytest -m "not slow"` skips the smoke test locally, and CI runs everything.
- **Determinism is per platform.** `random.Random` and NumPy's PCG64 give the same bits on every
  OS. The engine's `math.sin`/`math.cos` come from the platform C library (MSVC CRT on Windows,
  glibc on Linux), and those are not guaranteed to round identically. The first draft of the
  smoke test promised the same result "on every machine". The review flagged it, and `8d2c814`
  narrowed it: seed 0 is verified on Windows and on Linux CI. If the test ever fails on only one
  OS, look for a diverging trajectory, not a retry.
- **Coverage was already 99%, so the work was about behaviour.** Measured with
  `coverage run --branch` (used locally, not added as a dependency). The only branches never
  reached were two `GameConfig` guards, `PongEnv.frame()` and the `sse_frames` path where the
  stream is already dead. Now only `if __name__ == "__main__"` in `cli.py` is uncovered. Most new
  tests check things coverage can't measure: invariants, convergence and the HTTP surface.
- **One test for the whole HTTP surface.** `test_read_only_routes_refuse_post` and
  `test_control_routes_refuse_other_methods` cover all 11 endpoints, so a new route is checked as
  soon as it is added to `GET_ROUTES` or `POST_ROUTES`. Other tests check that the three SSE
  endpoints send `Cache-Control: no-cache` and `X-Accel-Buffering: no`, so a proxy such as
  nginx doesn't buffer frames, and that `application/json; charset=utf-8` passes the CSRF guard,
  since `request.is_json` ignores the parameters.
- **Wall-clock asserts need a wide margin.** The 60 s limit is about 20 times the measured
  2.8 s on CI. A tight timing limit is a classic source of flaky CI on shared runners.

## Questions to explore

- Run the smoke test with the default `epsilon_decay=0.999` and 3,000 episodes instead of 300.
  How long does it take, and how far apart are the first and last windows then?
- Change the seed sweep to the `medium` bot. Does a 300-episode run still beat the random
  baseline on most seeds, or does the harder opponent need more episodes?
- Break the reward on purpose: give `+1` for a miss in `PongEnv.step`. Which tests fail: only
  the smoke test, or unit tests too? What does that say about which tests guard learning?
