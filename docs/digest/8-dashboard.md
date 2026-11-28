# #8: Training dashboard: start/stop from the browser with live reward and win-rate chart

PR: #19 · Branch: `feat/8-dashboard`

## Must Understand

**One owner for state that two threads touch.** Training now runs on its own thread while Flask
request handlers read its progress. `TrainingManager` (`pong_rl/manager.py`) is the only place
they meet. Every shared field (`_status`, `_run`, `_params`, `_episode`, `_error`, `_history`,
`_policy`) is read and written inside `with self._lock:`. The training thread takes the lock
once per episode, in `on_episode` inside `_run_training`, to append one point. `snapshot()`
takes it to build new dicts, so a caller never holds a reference into the live `deque`.
`test_snapshot_is_a_copy` changes every part of a snapshot and checks that the next snapshot is
untouched. The expensive work stays outside the lock: the episode itself, and
`Policy(agent.q, ...)` (a copy of 31k floats).

**Stopping with an Event through the callback.** `train()` already stopped when its callback
returned `False` (issue #6). The manager's callback ends with
`return not self._stop.is_set()`. `stop()` only sets the `threading.Event`, and training ends
cleanly at the next episode boundary. Nothing kills the thread or interrupts it in the middle of
an episode. The final status is decided by the episode count, not by the event:
`"stopped" if self._episode < params.episodes else "finished"`. A Stop click that arrives after
the last episode still reports a completed run.

**Atomic publish by swapping a reference.** When a run ends, the thread builds a read-only
`Policy` (issue #7 made `Policy` copy the array and call `setflags(write=False)`), then does
`self._policy = policy` under the lock. `/stream` calls `_current_policy()`
(`pong_rl/web/routes.py`), which returns `manager.policy() or load_policy(QTABLE_PATH)`. A viewer
therefore gets either the old policy or the new one, never a table that is still being trained.
Matches that are already running keep the policy they started with. The table lives in memory
only, as agreed in the plan review, so it never overwrites the CLI's `qtable.npz`.

**An SSE stream that sends deltas and never sleeps holding the lock.** `sse_metrics()` polls
`manager.snapshot(since=last_episode)` every `TRAIN_STREAM_INTERVAL` (0.5 s). Each event carries
only the new points, so only the first event carries the whole history (up to 2,000 points).
When `run` changes, it sends the whole history again with `"reset": true`, and `dashboard.js`
replaces its points instead of appending. When nothing changed it yields `: ping` (an SSE
comment). A disconnect only shows up when the generator writes, so an idle dashboard tab with
no `yield` would keep its server thread forever. On a live server the stream sent a reset with
131 points, then deltas of about 200 points every 0.5 s.
`test_sse_metrics_never_sleeps_holding_the_lock` passes a fake manager and records
`lock.locked()` inside the fake `sleep`.

**CSRF on localhost, and why `application/json` fixes it.** The review found the blocking bug of
this PR. The first `/train/start` used `get_json(force=True)`, which accepts any content type. A
browser lets any page send a "simple" cross-origin POST (`text/plain`, form or multipart) with
no preflight. Any site open in the browser could therefore run
`fetch("http://127.0.0.1:5000/train/start", {method: "POST", mode: "no-cors", body: "{}"})` and
start training. The fix, `_not_json()`, returns 415 unless `request.is_json`. A JSON content
type makes the request non-simple, so the browser first sends an `OPTIONS` preflight. Flask
answers it without CORS headers, and the browser never sends the POST.
`test_control_endpoints_refuse_non_json_requests` covers every simple content type on both
endpoints.

## Good to Know

- **Validation happens twice, on purpose.** `TrainingParams.__post_init__` guards the manager
  against bad values from any caller. `_parse_training_params` applies the HTTP rules: unknown
  keys, the `TRAIN_MAX_EPISODES` cap (20,000, about a minute of training) and a seed in
  0..2^32-1. Both reject `bool` explicitly, because `isinstance(True, int)` is true. A test also
  caught `["easy"] in DIFFICULTIES` raising `TypeError` (a list is unhashable), so a
  `str` check now runs first.
- **Request size.** `MAX_CONTENT_LENGTH = 16 KiB` makes Flask answer 413 before reading a huge
  body. Without it, `request.get_data()` would load any upload into memory.
- **Bounded memory, twice.** The server keeps `deque(maxlen=MAX_HISTORY)` with
  `MAX_HISTORY = 2_000`. `dashboard.js` trims its own array to 2,000 points, because it keeps
  appending deltas. The control responses (202, 409, stop) leave the history out; that was a
  review nit, because the 409 body was about 150 KB.
- **The threaded dev server.** `app.run(threaded=True)` gives each stream, each request and (via
  the manager) the training run its own thread. That is fine for a local demo. Flask's
  development server is not hardened and does not scale, so the README and `cmd_serve` say so.
- **Tests and threads.** The `app` fixture in `tests/conftest.py` stops and joins any run at
  teardown, so a test that starts a 20,000-episode run can't leak a thread into the next test.
  Runs in tests are 5 to 20 episodes. The suite is 286 tests in about 4 s.
- **The smoke test that looked broken.** `curl -sN .../train/stream | cut | head` printed nothing
  because the pipe buffered until curl was killed. Writing the output to a file with
  `curl --max-time 3 -o` showed the events. Check the tooling before you suspect the server.

## Questions to explore

- Set `TRAIN_STREAM_INTERVAL` to 0.05 and open three dashboard tabs during a 20,000-episode run.
  Does training slow down measurably from the extra `snapshot()` calls holding the lock?
- Start a run on `easy`, let it finish, open `/watch` on `hard`, then train on `hard`. How much
  does the greedy win rate on `/watch` change between the two published policies?
- Change `REWARD_WINDOW` from 100 to 10. The reward line gets noisier, but does it make the
  epsilon floor (`epsilon_end = 0.05`, reached after about 3,000 episodes) easier or harder to
  see on the chart?
