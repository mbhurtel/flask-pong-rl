# #4: Gym-style environment with reset/step and reward design

PR: #15 · Branch: `feat/4-env`

## Must Understand

**The env is the only thing the agent talks to.** `PongEnv` in `pong_rl/env.py` wraps a `Game`
and a `ScriptedBot`. The agent plays the left paddle and the bot plays the right one. Each
`step(action)` does three things in order: the bot reads the current frame, both actions go into
one engine tick, and the resulting `StepEvents` become a reward:
`events = self.game.step(ACTIONS[index], self.bot.act(self.game.to_dict()))`. The agent sees
only integers 0/1/2 (`ACTIONS = (UP, STAY, DOWN)` maps them to the engine's -1/0/+1) and a state
tuple. That keeps the layering from AGENTS.md: the agent (#5) never imports the engine or the bot.

**One episode is one point.** `step` ends the episode on a miss (`point_right`, reward -1), on an
agent point (`point_left`, reward 0) or at `max_steps` (default 5000, reward 0). A return
(`hit_left`) gives +1 and play goes on. Short episodes keep credit assignment easy for tabular
Q-learning: the -1 for a miss lands within one field crossing (typically ~150 ticks) of the action
that caused it, not hundreds of ticks into a long match. `info["event"]` (`"miss"`, `"point"`,
`"max_steps"` or `None`) says why an episode ended. This matters because of the old Gym 4-tuple:
`done=True` alone can't tell a real ending from a truncation, and the trainer (#6) may want to
bootstrap from a truncated state.

**The state is five normalised floats.** `_state()` returns
`(ball_x/width, ball_y/height, ball_vx/max_speed, ball_vy/max_speed, paddle_y/height)`. Positions
fall in [0, 1] and speeds in [-1, 1]. Velocities are divided by `max_speed` (14), not the serve
speed (5), so they stay in range after the ball speeds up by +0.5 per hit. The Q-agent (#5) will
cut these ranges into bins, so known, fixed bounds matter more than how evenly the values spread.

**Shaping is small, one-sided and off on terminal steps.** On a step that does not end the
episode, while the ball moves toward the agent (`ball_vx < 0`, after the tick):

```
reward += -shaping * |paddle_y - ball_y| / height      # shaping = 0.001 by default
```

Without it the agent hears nothing for most of an approach. With it, every tick spent away
from the ball costs a little. The coefficient was picked from a bound: the distance is ≤ ~0.84 and
an approach lasts ≤ ~300 ticks (748 px at 5·cos 60° = 2.5 px/tick), so one approach costs at
most ~-0.25. That is far below the +1 for a return, so shaping can't make missing look better.
0.01 was rejected because its worst case (~-2.5) could outweigh ±1. Terminal steps are not
shaped, so a miss is exactly -1. `shaping=0` turns it off, and `info["shaping"]` reports the
term so logs can separate it from the real reward.

**One seed, two independent streams.** `_make_rngs(seed)` draws two 64-bit seeds from
`random.Random(seed)`, one for the game (serves) and one for the bot (aim error). Separate streams
mean a change in how often the bot draws can't shift the serves. `reset()` with no seed carries
on the streams, so episode 2 differs from episode 1 but the whole sequence repeats.
`reset(seed=s)` re-seeds. The tests compare whole trajectories over three episodes
(`test_same_seed_gives_identical_episodes`), not only the first state.

## Good to Know

- **The determinism test found a real bug (`f9f5df1`).** `Game()` calls `reset()` and serves in
  its constructor, which uses up one RNG draw. A fresh `PongEnv(seed=5)` then served its first
  episode from the *second* draw, while `env.reset(seed=5)` used the *first*. The fix builds the
  game and bot with throwaway `random.Random(0)` generators and installs the seeded ones
  afterwards. The throwaway is seeded too, so it never breaks the "no unseeded RNG" rule.
- **The state returned with `done=True` after a point is the next serve.** The engine scores
  and serves within one tick. That's harmless because Q-learning doesn't bootstrap from terminal
  states. The alternative was changing the engine, and that was rejected.
- **`operator.index` for action validation (`51ed803`).** `1.0 in range(3)` is `True` in Python,
  so the first check let floats through until `ACTIONS[1.0]` raised `TypeError`.
  `operator.index` accepts ints and NumPy ints (from `argmax`) and rejects floats and strings.
- **`step` before `reset` raises `RuntimeError`.** That's the Gym convention: `_done` starts as
  `True`.
- **The score in `frame()` resets every episode**, because `Game.reset()` zeroes it. The viewer
  (#7/#8) will need to count wins from `info["event"]` to show a running score.
- **Windows encoding gotcha.** A scripted `Path.write_text(...)` with no encoding used cp1252,
  failed on a `≈` character, and left `env.py` truncated to 0 bytes. It also wrote CRLF line
  endings. Pass `encoding="utf-8"` and write bytes (or `newline="\n"`) when scripting edits here.

## Questions to explore

- Set `shaping=0` and train against `"medium"` (after #6). How many more episodes does it take
  to reach a 50% return rate, and does the final win rate change?
- Raise `shaping` to 0.01. Does the agent learn to hug the ball's height so closely that it
  misses angled shots it should have chased?
- Drop `paddle_y` from the state and use `ball_y - paddle_y` instead (4 values). Does the
  smaller table learn faster with the same number of bins?
