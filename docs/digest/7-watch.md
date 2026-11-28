# #7: Canvas renderer and /watch page with SSE streaming of agent vs. bot

PR: #18 · Branch: `feat/7-watch`

## Must Understand

**Server-Sent Events, and why not polling or WebSockets.** `/stream` in
`pong_rl/web/routes.py` returns a `Response` built from a generator with
`mimetype="text/event-stream"`. Every frame is one event, a line `data: {json}` followed by a
blank line:

```
data: {"tick":0,"ball":{...},"paddles":{...},"score":{...},"rally":0,"field":{...},...}

```

The browser reads it with `new EventSource(url)` (`static/js/watch.js`), which calls
`onmessage` once per event and reconnects on its own if the connection drops. Polling would
mean 30 HTTP requests a second per viewer. WebSockets are two-way, but the viewer only listens,
and plain Flask has no WebSocket support. SSE is one long HTTP response: it needs no extra
library and is easy to test.

**A generator's lifecycle is the stream's lifecycle.** `sse_frames()` is an endless
`while True` loop around a `yield`. Werkzeug sends each yielded string to the client. When the
client goes away, the next write fails and the server calls `close()` on the generator. Python
then raises `GeneratorExit` *at the `yield`*, so the `finally` block runs and logs
`stream ended after N frames`. That is also why `sent += 1` comes *before* the `yield`: a frame
counted after it would be lost on the frame where the disconnect happened. The first test
version expected 3 frames and got 2 for that reason. On a real server, closing the connection
after 2 s logged `stream ended after 59 frames`.

**One match per viewer, one read-only Q-table for all.** The issue asks that viewers don't
share state, so each `/stream` request builds its own `Match` (`pong_rl/match.py`), with its
own `Game`, `ScriptedBot` and `QAgent`. Only the Q-table is shared, and `Policy.__post_init__`
makes it safe to share: it copies the array and calls `q.setflags(write=False)`, so writing to
it raises `ValueError` (`test_policy_q_is_read_only_and_shared`). Nothing mutable is shared, so
there are no locks, and the generator never holds a lock while it sleeps. The review found that
the first independence test read the two streams one after the other, which proved nothing. The
fixed test keeps both open and interleaves them.

**Pacing: ticks per frame and a fixed deadline.** The engine counts speed in px per tick, so
the viewer's speed depends on how many ticks run per second. `TICKS_PER_FRAME = 2` at
`STREAM_FPS = 30` gives 60 ticks/s, so a serve takes about 2.5–2.9 s to cross the 800 px
field. `sse_frames()` schedules against a deadline (`deadline += interval; sleep(deadline -
clock())`) instead of sleeping a fixed `1/fps`, so the time spent simulating and sending does
not slow the rate. When it falls behind, it resets `deadline = clock()` instead of sending a
burst of frames to catch up. `clock` and `sleep` are parameters, so
`test_sse_frames_paces_on_a_fixed_deadline` checks the timing with a fake clock and no real
waiting. Measured on a real server: 58 events in 2.00 s.

**Python owns the game; the JS only draws.** `Match.frame()` adds a `field` block (width,
height, paddle sizes, margin, ball radius) to every frame, so `static/js/render.js` holds no game
constants. `drawFrame()` computes one uniform scale
`min(canvas.width / field.width, canvas.height / field.height)`, sets it with
`ctx.setTransform(scale, 0, 0, scale, offsetX, offsetY)` and then draws in the server's pixel
coordinates. If the server's field changes, the drawing follows. Sending the field in every
frame costs bytes (a frame is about 360 B, about 11 KB/s per viewer) but keeps the client
stateless: it can start reading at any event.

**The viewer's agent must see the training state.** A Q-table only makes sense with the same
state encoding it was trained on. `PongEnv._state` was turned into a public `env.observe(game)`
that both `PongEnv` and `Match` call, so the two cannot drift apart
(`test_observe_matches_env_state`). `Match` exists at all because `PongEnv` plays one point per
episode and resets the score, while a viewer wants a running game. It lives in
`pong_rl/match.py`, not `web/`, so Flask only iterates over frames.

## Good to Know

- **`int()` has a digit limit.** Since Python 3.11, `int()` refuses strings longer than 4300
  digits with a `ValueError`. `?seed=` followed by 5000 digits passed `isdecimal()` and then
  crashed the route with a 500. The review caught it. The route now checks the length first
  (`len(seed_text) > len(str(MAX_SEED))`), and `isdecimal()` plus `isascii()` rejects `-1`,
  ` 1`, `1.5` and non-ASCII digits that `int()` would accept.
- **Fallback instead of failure.** `load_policy()` returns an untrained, all-zero table when
  the path is `None`, missing or a directory, or when the file is corrupt (`EOFError`,
  `BadZipFile`, `ValueError`, each with a warning). With all-zero Q-values every action ties, and
  `QAgent.act` breaks ties at random, so "untrained" really is random. The file is read again
  for each stream (about 1 ms), so `pong-rl train` followed by a page reload shows the trained
  agent.
- **The back/forward cache.** Closing the EventSource on `pagehide` is polite, but a page the
  browser restores from its back/forward cache does not run its scripts again, so the canvas
  froze. `pageshow` with `event.persisted` reconnects.
- **Testing a streaming response.** The Flask test client does not read a streamed body
  until you ask, so the tests iterate `response.response` for a few events and then call
  `response.close()`, which is the same disconnect the real server performs.
  `STREAM_FPS=1000` keeps them fast. `create_app()` checks it is a number in (0, 1000].
- **Proxy buffering.** `X-Accel-Buffering: no` tells nginx not to buffer the response (a
  buffered SSE stream arrives in bursts), and `Cache-Control: no-cache` keeps it out of caches.
  Neither matters for the dev server, but they cost nothing.
- **One thread per viewer.** With `threaded=True`, each open `/watch` tab holds one dev-server
  thread for as long as it stays open, with no limit. That is fine for a local viewer on
  127.0.0.1; a production server would need an async or gevent worker.

## Questions to explore

- Set `TICKS_PER_FRAME = 1` and then `4`. At which value does the game look smooth but still
  fast enough to follow, and what does `STREAM_FPS` have to be to keep the speed with 1 tick?
- Train with `--episodes 500` and then `--episodes 5000`, and watch both against the hard
  bot. How long is a typical rally in each? (A `last_rally` field in the frame would make this
  easier to read off the HUD.)
- Remove `field` from all but the first event and send it as a separate `event: init`
  message. How much bandwidth does that save, and what goes wrong when `EventSource`
  reconnects in the middle?
