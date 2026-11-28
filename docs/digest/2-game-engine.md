# #2: Game engine: pure-Python physics, collisions and scoring

PR: #13 · Branch: `feat/2-game-engine`

## Must Understand

**Fixed-timestep physics: one `step()` is one tick.** `Game.step(left_action, right_action)` in
`pong_rl/engine.py` advances the world by exactly one tick. Every speed in `GameConfig` is in
pixels per tick, not per second: the ball serves at 5 px/tick, gains 0.5 per paddle hit and is
capped at 14, and paddles move 6 px/tick. Nothing reads a clock, so training can run thousands of
ticks per second headless while the viewer later replays them at, say, 60 ticks/s. The same
inputs always give the same outputs, no matter how fast the machine is. The order inside a tick
is fixed: validate actions → move and clamp paddles → move the ball → wall bounce → paddle
collision → scoring → `tick += 1`.

**Swept collision, so the ball can't tunnel.** A naive engine checks only whether the ball
overlaps a paddle *after* moving. When the ball moves further in one tick than the overlap
window, it can jump from in front of the paddle to behind it. `Game._hit_paddle` instead treats
the ball's motion as a line segment and asks whether it crossed the paddle's *contact line* (the
face x shifted by the ball radius) during the tick. If it did, the fraction of the tick at which
it crossed gives the contact y:

```python
fraction = before / (before - after)  # 0..1, where in the tick the crossing happened
contact_y = prev_y + fraction * (self.ball_y - prev_y)
```

At the default 14 px/tick, a naive overlap check would still usually catch the ball (ball
diameter 12 + paddle width 10 = 22 px). The sweep matters because it works at any speed, and
`test_fast_ball_cannot_tunnel_through_paddle` proves it at 30 px/tick. It also gives an exact
contact point instead of "somewhere inside the paddle".

**Bounce angle from the hit offset.** Where the ball hits decides where it goes, which is what
gives a player (or the RL agent) control. `offset = (contact_y - paddle_y) / reach` runs from -1
at the top edge, through 0 at the centre, to +1 at the bottom edge, where
`reach = paddle_height / 2 + ball_radius` (46 px by default). The outgoing angle is
`offset * max_bounce_deg` (±60°), and the velocity is rebuilt from the speed:
`vx = ±speed·cos(angle)`, `vy = speed·sin(angle)`. A centre hit returns flat; an edge hit leaves
at 60°, so `vx` is half the speed (`test_edge_hit_on_right_paddle_bounces_steeply`). The speed is
stored on its own in `ball_speed` instead of being recomputed with `hypot(vx, vy)`, so float
error never builds up across a long rally.

**Events are the engine's interface to RL.** `step()` returns a frozen
`StepEvents(hit_left, hit_right, point_left, point_right)`. The engine has no notion of reward.
The env layer (next issue) will turn these flags into rewards, e.g. +1 for `point_right`, -1 for
`point_left`, and maybe a small bonus for `hit_right`. Keeping the engine reward-free is the
layering rule from AGENTS.md: `engine.py` imports only `math`, `random`, `dataclasses` and
`typing`.

**Determinism by injection.** `Game(rng, config)` takes the `random.Random` as a *required*
argument, and the only random calls are `self.rng.choice` and `self.rng.uniform` in `_serve()`
(serve side and an angle within ±30°). Because there is no default, nobody can accidentally fall
back to the global RNG. `test_same_seed_gives_same_trajectory` plays 3000 ticks with seeded random
actions twice and compares every frame.

## Good to Know

- **Coordinates are screen-style:** the origin is top-left and `y` grows *downwards*, so action -1
  (`UP`) subtracts from `y`. Paddle positions are their centre `y`, clamped to
  `[paddle_height / 2, height - paddle_height / 2]`.
- **Wall bounce mirrors the position** (`y = 2 * top - y`) instead of just clamping it, so the
  ball keeps the distance it would have travelled. It reflects only once per tick, which is fine
  while `vy` stays far below the field height (388 px/tick by default). The PR review noted this.
- **Only the face is solid.** A ball already past the face line (e.g. one coming in over the top
  of the paddle) goes on to score. On a tick that hits both a wall and a paddle, `contact_y` is
  interpolated from the mirrored position, which is slightly off. After a hit the ball is placed
  at the contact point, so it loses the rest of that tick's travel. All three are accepted
  simplifications.
- **A point is scored when the ball's centre leaves the field** (`ball_x < 0` or
  `ball_x > width`), not when its edge touches the boundary.
- **`GameConfig` is frozen and validated** in `__post_init__`: an invalid config (zero width, a
  paddle taller than the field, `ball_speed > max_speed`, angles of 90° or more) fails at
  construction, not mid-game.
- **Windows gotcha:** rewriting a file with Python's `Path.write_text` on Windows writes CRLF line
  endings. The `mixed-line-ending --fix=lf` hook caught and fixed this during commit 2.

## Questions to explore

- Set `max_bounce_deg=0`. Every return is now flat. How does that change how long rallies last
  between two random-action paddles in `play()`?
- Replace `_hit_paddle`'s sweep with a plain overlap check on the end position and raise
  `max_speed` to 30. Which test fails first, and at what speed does tunnelling start with the
  default paddle?
- Count ticks per point over 10,000 ticks of random play with `speed_up=0` versus `speed_up=1`.
  How much does the speed-up shorten points?
