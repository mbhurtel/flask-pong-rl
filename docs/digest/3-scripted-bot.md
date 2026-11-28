# #3: Scripted bot opponent with difficulty levels

PR: #14 Â· Branch: `feat/3-scripted-bot`

## Must Understand

**The bot reads frames and returns actions.** `ScriptedBot.act(frame)` in `pong_rl/bot.py`
takes the dict from `Game.to_dict()` and returns `UP`, `STAY` or `DOWN` (-1, 0, +1). It never
touches the `Game` object, so the env (#4) can drive the right paddle with one line:
`game.step(agent_action, bot.act(game.to_dict()))`. Because the bot depends only on the frame
format, the same bot can later play against the agent in training, in the `/watch` stream and
against a human. `bot.py` imports only the action constants and `GameConfig` from the engine. It
needs the config for `height / 2`, the point it drifts back to while the ball moves away.

**Difficulty is a bundle of four flaws.** A `BotProfile` holds the four knobs, and
`DIFFICULTIES` maps each preset name to its profile:

| preset | speed_fraction | reaction_delay | aim_sigma | dead_zone |
|--------|----------------|----------------|-----------|-----------|
| easy   | 0.5            | 8 ticks        | 30 px     | 4 px      |
| medium | 0.6            | 6 ticks        | 20 px     | 4 px      |
| hard   | 1.0            | 1 tick         | 5 px      | 4 px      |

The ball moves at 5â€“14 px/tick and the paddle reach is 46 px either side of its centre, so the
effects are easy to estimate. At 8 ticks of delay the easy bot is reacting to a ball that has
since moved 40+ px. A 30 px aim error is often enough on its own to miss.

**Speed cap with discrete actions: a move-credit accumulator.** The engine moves a paddle at a
fixed 6 px/tick, so "half speed" can't mean moving 3 px. Instead, the bot adds `speed_fraction`
to `_move_credit` on every tick it wants to move, and it moves only when the credit reaches 1:

```python
self._move_credit += self.profile.speed_fraction
if self._move_credit < 1:
    return STAY
self._move_credit -= 1
```

At 0.5 this moves every other tick, and at 0.6 it moves three ticks out of five. The average
speed is exact and uses no randomness. `test_speed_fraction_limits_moves` checks that easy moves
50 times in 100 ticks and hard moves 100 times. The credit only builds up outside the dead zone,
so a bot resting at its target can't save up moves.

**Reaction delay is a bounded history.** `_seen` is a `deque(maxlen=reaction_delay + 1)` of
`(ball_y, ball_vx)`. Each tick appends the newest entry, and the bot acts on `_seen[0]`, the
ball as it was `reaction_delay` ticks ago. Until the deque fills, `_seen[0]` is simply the first
frame seen. The bot also reads `vx` from the delayed entry, so it notices late when the ball
turns toward it. `test_reaction_delay_uses_old_ball_position` jumps the ball from below the
paddle to above it and checks that a 3-tick bot keeps moving down for exactly 3 more ticks.

**Aim error is drawn once per rally.** The frame carries no rally id, so the bot treats a score
change as the start of a new rally (and its first frame after `reset()` too). At that moment it
draws `rng.gauss(0, aim_sigma)` and adds it to the target y for the whole rally. Drawing it once
per rally makes the error a consistent misjudgement, not jitter. Drawing it every tick would
mostly average out, and the dead zone would hide it.

## Good to Know

- **The dead zone stops buzzing.** Without it, a paddle within 6 px of its target overshoots on
  every tick and flips between `UP` and `DOWN`. A 4 px dead zone is smaller than one paddle step,
  so the bot settles within one step of its target.
- **The strength test plays real games.** `count_returns` in `tests/test_bot.py` resets a `Game`,
  places the ball mid-field with a seeded random height (50â€“350), angle (Â±45Â°) and speed
  (5â€“10), and plays until the bot's first hit or miss. With seed 0 and 200 serves, the bot
  returns 125 on easy, 162 on medium and 200 on hard. Medium started at
  0.75 / 4 ticks / 15 px and returned 190, nearly as many as hard, so review retuned it to sit
  near 80%. The test asserts `easy < medium <= hard`,
  a gap of at least 40, and that easy still returns some balls.
- **Each bot gets its own RNG.** The bot takes its own `random.Random`, separate from the
  game's. If they shared one, a change to how often the bot samples would shift the serve
  sequence, and seeded comparisons across difficulties would stop being like-for-like.
- **Custom profiles for tests and tuning.** `ScriptedBot` also accepts a `BotProfile` in
  place of a preset name (its `difficulty` is then `"custom"`). The tests use this to switch off
  aim error or the dead zone. They find where the bot is aiming without reading private
  attributes: `aim_target` bisects on the paddle position until `act` flips from `DOWN` to `UP`.
- **The history is not cleared when a rally ends.** After a point, the bot keeps reacting to the
  old ball for `reaction_delay` ticks (8 on easy) before it sees the new serve. This is
  deliberate: it is one more source of delay.
- **Call `reset()` between episodes.** It clears the history, the move credit and the remembered
  score. Without it, the first frames of a new episode would see the last ball of the old one.
- **CRLF on Windows.** `Path.write_text` on Windows writes `\r\n`, and the `mixed-line-ending`
  hook rejected the commit. The fix is to re-stage after the hook rewrites the file, or to write
  bytes with `\n`.

## Questions to explore

- Set every preset's `reaction_delay` to 0 and rerun `count_returns`. How much of the gap between
  easy and hard comes from the delay, and how much from speed and aim?
- Medium returns 81% of these serves, easy about 62% and hard 100%. Which single knob moves
  medium the most: speed, delay or aim? Try changing each one alone.
- Change the bot to predict where the ball will cross its face line, including wall bounces,
  instead of chasing the current y. Does hard become unbeatable, and how would that affect what
  the Q-learning agent can learn?
