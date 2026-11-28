# #9: Human play mode: keyboard input against the bot or the trained agent

PR: #20 · Branch: `feat/9-play`

## Must Understand

**One server-side game per tab, under one lock.** `PlaySession` (`pong_rl/play.py`) holds a
`Game`, the bot, the agent and the human's held action. Two threads touch it at once: the
`/play/stream` generator calls `step()` and `frame()` about 30 times a second, and every
`POST /input` request calls `set_action()` from a different server thread. Each of those
methods does all its work inside `with self._lock:`, and `frame()` builds a new dict, so
`json.dumps` runs on a copy outside the lock and the stream never holds the lock across a
`yield` or a `sleep`. `test_concurrent_input_and_steps_do_not_corrupt_the_game` runs 2,000
inputs on a second thread against 2,000 steps. The registry has its own lock for the dict of
sessions. The lock order is fixed (registry, then session, never the reverse), so the two locks
can't deadlock.

**Held state, not key presses.** The human's action is a state that lasts until the next input:
`set_action("up")` sets `_human_action = UP`, and every `step()` until the next input uses it.
That is why `play.js` sends a request only when the direction changes (a key goes down or up),
not every frame. The browser keeps a list of held keys, and the last key pressed wins, so
pressing S while W is still held moves down, and letting go of S moves up again. Three details
make it reliable:
- keys are matched on `event.code` (`KeyW`), not `event.key` (`w`/`W`), so releasing Shift
  before W can't leave a key stuck;
- only one request is in flight at a time, because the threaded server could otherwise handle a
  quick `stay` before the `up` sent just before it and leave the paddle moving;
- `blur` clears the held keys, because a key released in another window never sends `keyup`.

**Sessions: random ids, idle timeout, a cap, no cleanup thread.** `PlayRegistry` creates ids with
`secrets.token_urlsafe(16)` (22 characters). This is the one place where randomness is
deliberately not seeded. Whoever knows an id can steer that paddle, so it must not be derivable
from a seed. The game, bot and agent are still seeded from `seed` (`test_same_seed_gives_the_same_game`).
A session is removed after `PLAY_IDLE_TIMEOUT` (60 s) without an input, a frame or a stream
attach. Expired sessions are dropped lazily at the start of every `create()` and `get()`, which
costs at most 32 comparisons (`PLAY_MAX_SESSIONS`) and needs no background thread. An open
stream refreshes the session with every frame, so a session stays alive while its tab is open
even when nobody presses a key. After the tab closes, the generator gets `GeneratorExit` at its
next `yield`, frames stop, and the session expires a minute later.

**The agent on the other side: a mirrored observation.** The Q-table was learned from the left
paddle's view, so `observe(game, side="right")` (`pong_rl/env.py`) mirrors the field
horizontally: `ball_x -> width - ball_x`, `ball_vx -> -ball_vx`, and the right paddle's `y`. A
ball moving toward the right paddle then looks exactly like a training ball moving toward the
left one (`test_mirrored_game_looks_the_same_from_the_other_side`). `y` is not mirrored, so the
agent's "up" still means up and the table works unchanged. If `opponent=agent` is asked for but
`_current_policy()` returns the untrained all-zero table, `PlaySession` sets `fallback = True`
and plays the bot, and `play.html` shows "No trained Q-table yet".

**One stream drives the game: the newest one wins.** Every `/play/stream` connection calls
`attach_stream()`, which increments a counter and returns it as the stream's id. The stream
passes `alive()` to the shared `sse_frames` loop, and `alive()` is true only while that id is
still the current one and the registry still holds the session. Without this, an `EventSource`
that reconnects after a network blip would run alongside the old generator, and the game would
advance at double speed. The review found that `sse_frames` checked `alive()` only at the top
of its loop, after it had already stepped the game. A replaced stream could therefore advance
the game one more frame (2 ticks) when it resumed. `b1dac84` adds a second check right after
the `yield`, and `test_a_superseded_stream_never_steps_the_game` checks that the new stream's
ticks go 0, 2 with nothing in between.

## Good to Know

- **Reusing `sse_frames` through a Protocol.** `/stream` and `/play/stream` share one frame
  loop. `FrameSource` (`pong_rl/web/routes.py`) only asks for `step()` and `frame()`, so `Match`
  and `PlaySession` both fit without a shared base class. `field_info()` and `next_rally()`
  moved out of `Match` so both frame shapes match, and `render.js` draws either one unchanged.
- **Status codes.** `POST /input` returns 204 (no body) on success, 400 for any other body
  (missing or extra keys, `"UP"`, `["up"]`, a number), 404 for an unknown or expired session
  and 415 without `Content-Type: application/json`. The issue says "anything else → 400", but a
  wrong content type is 415 to match the existing CSRF guard on `/train/*`: a form or
  `text/plain` POST from another site is a "simple" request that skips the CORS preflight.
- **`GET /play` creates state.** Each load starts a new session, so the page is sent with
  `Cache-Control: no-store` (a cached copy would carry an expired id). The downside: any page,
  or a link prefetch, can fill the 32 sessions for a minute, after which `/play` returns 503.
  That is acceptable for a demo bound to `127.0.0.1`. A public server would create sessions
  with a POST, then redirect.
- **The generator outlives the request.** Flask runs a streamed response's generator after the
  request context is gone, so `current_app` can't be used inside it. `play_stream()` looks up
  the registry first and the `alive()` closure captures it.
- **Testing a stream by hand.** The web tests iterate `response.response` one chunk at a time
  with `fast_client` (`STREAM_FPS=1000`), so a test can read a frame, post an input, then read
  more frames: `test_input_changes_the_paddle_direction` checks that each later frame moves the
  paddle by exactly `2 ticks x 6 px = 12 px`. Expiry tests swap in a `PlayRegistry` with a fake
  clock instead of sleeping. The whole suite (364 tests) runs in about 5 s.

## Questions to explore

- Train for 3,000 episodes, then play `/play?opponent=agent` and `/play?opponent=bot&difficulty=medium`.
  Which one is harder to score against, and does the agent miss balls the bot would reach?
- Remove the mirroring (use `observe(game)` for the right paddle in `PlaySession.step`). What does
  the agent do, and why does a left-paddle state make it ignore balls coming at it?
- Remove the one-request-at-a-time loop in `play.js` and tap W very quickly while watching the
  network tab. Can you get the paddle to keep moving after you let go?
