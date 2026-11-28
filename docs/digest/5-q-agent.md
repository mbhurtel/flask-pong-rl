# #5: Q-learning agent: state discretisation, Q-table, epsilon-greedy with decay

PR: #16 · Branch: `feat/5-q-agent`

## Must Understand

**Turning a continuous state into a grid.** A Q-table needs a finite set of states, but
`PongEnv` gives five floats `(ball_x, ball_y, ball_vx, ball_vy, paddle_y)`.
`discretize()` in `pong_rl/agent.py` rounds them onto a grid. Each position is split into
equal-width bins: `min(max(int(x * n), 0), n - 1)`. Without the `min`, the upper edge 1.0 would
land in bin `n` and be out of range. The clip also handles a ball that has just scored and sits
slightly outside the field. The speeds keep only their sign. `vx` has 2 bins, since the ball
never stops moving sideways. `vy` has 3 bins (up, flat, down), since a hit off the paddle centre
can give `vy = 0`. `test_discretize_upper_edge_is_last_bin` and
`test_discretize_interior_boundary` (0.25 → 3, 0.2499 → 2) pin these edges down.

**Grid size is a trade-off.** The default grid is 12 x 12 x 2 x 3 x 12 = 10,368 states x 3
actions, about 31k Q-values (`AgentConfig.bins`). Twelve bins over 400 px is about 33 px per
bin, less than half the 80 px paddle, so the agent can still tell where to move. Each extra bin
multiplies the table size, so each cell gets visited less often and learns more slowly. Too few
bins and states that need different actions fall into the same cell, so the agent can't learn
to tell them apart. Keeping only the sign of the speeds is part of the same trade: the agent
can't see that the ball speeds up after each hit (5 → 14 px/tick).

**The Q-table and the Bellman update.** `QAgent.q` is `np.zeros((*bins, 3))`, so
`q[discretize(s)]` is the row of three action values for that state. `QAgent.update` moves one
value toward its target:

```
Q[s, a] += alpha * (r + gamma * max Q[s'] * (1 - done) - Q[s, a])
```

The part in brackets is the TD error, and `update` returns it so training can log it. On a
terminal step (a miss or a point) nothing follows, so `max Q[s']` is dropped. That matters here
because the env returns the *next serve* as `s'` after a point, and that state has nothing to do
with the action that ended the episode. `test_update_matches_hand_computed_bellman_step` checks
one step by hand (alpha 0.5, gamma 0.9): target 1 + 0.9 · 4 = 4.6, TD error 2.6, new Q 3.3.
`test_terminal_update_ignores_next_state` fills `s'` with 100s and expects only `-0.5`.

**Exploration vs. exploitation with epsilon decay.** `QAgent.act` picks a random action with
probability `epsilon`, and otherwise the best known one. The agent starts at `epsilon = 1.0`,
fully random, because an all-zero table has nothing to exploit yet. After every episode,
`decay_epsilon()` multiplies it by 0.999 and floors it at 0.05, which takes about 3,000 episodes
(0.999^3000 ≈ 0.05). The floor keeps a little exploration forever, so states the agent rarely
reaches still get updated. `greedy=True` skips exploration entirely, for evaluation and for
watching the trained agent play.

**Random tie-breaking.** `np.argmax` always returns the first maximum. On a fresh zero table
that means the agent would always pick action 0 (up) until something moved the values. `act`
instead collects every action with the top value (`np.flatnonzero(values == values.max())`)
and picks one with the seeded generator. `test_greedy_breaks_ties_randomly` sets
`[0.3, -1.0, 0.3]` and expects both 0 and 2 over 100 greedy calls.

## Good to Know

- **The agent knows nothing about the game.** `agent.py` imports only NumPy and never imports
  `engine` or `env`, as the layering rule in `AGENTS.md` requires. That is why this PR could
  branch from `main` without waiting for the env PR (#15). The only shared contract is the
  5-tuple state and the action order 0 up, 1 stay, 2 down (`N_ACTIONS = 3`).
- **Two paddle bins are never used.** The engine keeps the paddle centre in [40, 360] px, which
  normalises to [0.1, 0.9], so `paddle_y` only reaches bins 1–10. 8,640 of the 10,368 states can
  actually be visited. This was flagged in the review as a follow-up: the env could normalise
  `paddle_y` over the paddle's travel range instead of the field height.
- **The sign bins can't be changed.** `bins[2]` and `bins[3]` stay in the tuple so the Q-table
  shape is simply `(*bins, 3)`, but `AgentConfig.__post_init__` requires them to be 2 and 3. A
  sign has a fixed number of values, so "more bins" would mean nothing there.
- **One seeded generator per agent.** `np.random.default_rng(seed)` drives both the exploration
  coin flips and the tie-breaks. With the same seed and the same states, two agents choose the
  same actions (`test_same_seed_gives_same_actions`). Every non-greedy `act` call uses up a draw
  even when it then exploits, so changing how often `act` is called changes every action that
  follows.
- **Plain ints, not NumPy scalars.** `discretize` returns a tuple of Python ints and `act`
  returns an `int`. The tuple indexes the table directly, and an `int` can go straight into JSON
  for the web viewer later.
- **CRLF on Windows.** Writing files with Python's `Path.write_text` on Windows produced CRLF
  line endings, and the `mixed-line-ending` hook rejected the commit. Pass `newline="\n"`, or
  re-stage after the hook fixes the files.

## Questions to explore

- Try 6 or 24 position bins instead of 12. Once the training loop exists, how does the number
  of episodes needed to reach a 50% return rate against the medium bot change?
- Replace random tie-breaking with plain `np.argmax`. Does the untrained agent get stuck at the
  top wall, and how much longer does early training take?
- Split `vx` into 4 bins (slow or fast, in each direction; this means relaxing the sign-bin
  check in `AgentConfig`). Does seeing how fast the ball comes in improve returns late in a
  rally, enough to justify a table twice the size?
