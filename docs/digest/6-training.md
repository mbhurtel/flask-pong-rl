# #6: Headless training loop with Q-table save/load, seeding and per-episode logging

PR: #17 · Branch: `feat/6-training`

## Must Understand

**The training loop.** `train()` in `pong_rl/training.py` is the place where the env and the
agent finally meet. Each episode, `run_episode()` resets the env and repeats
`act → step → update` until `done`, then `train()` calls `agent.decay_epsilon()` once. The
order inside a step matters: `agent.update(state, action, reward, next_state, done)` must see
the state the action was *chosen in*, so `state = next_state` comes after the update. With the
defaults (3,000 episodes against the medium bot) the run takes about 11 s. The rolling win rate
climbs from 15% at episode 500 to around 50% by episode 2,500, and the greedy agent then wins
56 of 100 evaluation points.

**One seed for every RNG.** The issue asks that a single `--seed` fixes everything.
`derive_seeds(seed)` uses `np.random.SeedSequence(seed).generate_state(2)` to turn it into two
unrelated seeds: one for `PongEnv` (which splits its seed again into the game and bot streams)
and one for `QAgent`. Using the same number for both would also be deterministic, but then the
env's and the agent's streams would start from related seeds. `SeedSequence` is NumPy's tool
for spreading one seed over several generators. The proof is
`test_train_same_seed_gives_identical_files`: two CLI runs with `--seed 7` write byte-identical
JSONL and equal Q-tables.

**What an episode log records.** `EpisodeLog` is a frozen dataclass: `episode`,
`total_reward`, `rally`, `outcome`, `epsilon`, `win_rate`. `outcome` maps the env's
`info["event"]` through `OUTCOMES`: `point` → win, `miss` → loss, `max_steps` → timeout.
`epsilon` is the value used *during* the episode, captured before `decay_epsilon()`, so episode 1
logs 1.0 (`test_epsilon_is_logged_before_decay`). `win_rate` is the share of wins over a
`deque(maxlen=100)` of recent outcomes. In the first 99 episodes the window is shorter, so it
divides by `len(recent_wins)`, not by 100. Because the log is a frozen dataclass, two runs can be
compared with a plain `==`, and `dataclasses.asdict()` turns one into a JSON line.

**The callback is the hook for the dashboard.** `train(..., callback=fn)` calls `fn(log)` after
every episode. The CLI uses it to stream JSONL, so a run you stop with Ctrl-C still leaves its log
on disk. The web dashboard (#8) will use it to push progress and to stop training. Only a
return value of exactly `False` stops training (`callback(log) is False`). A plain `if not
callback(log)` would also stop on `None`, which is what `list.append` and most functions return
(`test_callback_returning_none_does_not_stop`).

**Saving without pickle.** `QAgent.save()` writes only plain arrays to the `.npz`: `q`,
`epsilon` and one array per `AgentConfig` field. `QAgent.load()` opens the file with
`np.load(path, allow_pickle=False)`. A pickled object array inside an `.npz` can run arbitrary
code when it is loaded, and a Q-table is exactly the kind of file people download and share. The
load then rebuilds `AgentConfig` (so its validation runs again), checks that `q.shape ==
(*bins, 3)` and that epsilon is in [0, 1]. `test_load_refuses_pickled_objects` swaps in an object
array and expects a `ValueError`.

## Good to Know

- **`np.savez(path)` adds `.npz` to the name.** Called with the path `table.bin`, it writes
  `table.bin.npz`. `save()` opens the file itself and passes the file handle, so the Q-table
  lands at exactly `--out` (`test_save_writes_exact_path`).
- **The generator state is not saved.** `load(path, seed=...)` starts a fresh generator. That is
  fine for watching or evaluating an agent. Resuming a run bit-for-bit would also need
  `rng.bit_generator.state`.
- **Evaluation reuses the training env.** `evaluate()` plays on the same `PongEnv`, so it carries
  on the seeded streams and is reproducible too (`test_evaluate_is_deterministic`). It calls
  `act(greedy=True)` and never calls `update()` or `decay_epsilon()`. Greedy `act` still draws
  from the agent's generator to break ties.
- **Fail before the run, not after it.** The review found that `--out <existing directory>`
  trained to the end and then crashed in `save()`. The fix was the argparse type
  `_output_file`, which rejects directories while the arguments are parsed (exit code 2). The CLI
  also creates missing parent folders before training. Any check that can run before training
  should run there.
- **`print` inside `train()`.** The issue asks for a progress line every `log_every` episodes, so
  `train()` prints. That is acceptable for a CLI, but the dashboard should pass `log_every=0` and
  read the callback instead.
- **Tests run real episodes.** 50 episodes take about 0.1 s, so the tests train for real instead
  of mocking the env. The whole suite (161 tests) still runs in about 2 s.

## Questions to explore

- Train 3,000 episodes against the `easy`, `medium` and `hard` bots with the same seed. Then
  evaluate each Q-table against each bot. Does an agent trained on `hard` do better against
  `easy` than one trained on `easy`?
- Rerun the default command with `--seed 0` through `--seed 4` and plot `win_rate` from the
  JSONL files. How much do runs with different seeds differ at episode 3,000? How many
  evaluation episodes do you need before a 5-point difference in win rate means something?
- Set `epsilon_decay` to 0.998, so epsilon hits its floor after about 1,500 episodes. Does the
  greedy win rate after 3,000 episodes go up or down?
