# #21: Home page: styled landing page with page cards and agent status

PR: #22 · Branch: `feat/21-home-page`

## Must Understand

**The page names the agent new games will actually use.** `index()` (`pong_rl/web/routes.py`)
decides where the agent comes from in the same order as `_current_policy()`: the last dashboard
run's policy if there is one, otherwise the `--qtable` file if it loads as a trained table,
otherwise nothing. Using that order matters. If the page checked the file first, it would say
"loaded from `qtable.npz`" while `/watch` was really playing the dashboard run's table.
`test_index_prefers_the_dashboard_run_over_the_qtable_file` saves a file *and* finishes a run,
then checks that the page names the run. The route keeps only a label
(`"dashboard"`/`"file"`/`"none"`), not the policy itself, so the template never handles a Q-table.

**Read-only access to shared state.** The home page reads two things that the training thread
writes: `manager.policy()` (taken under the manager's lock, and the `Policy` is immutable) and
`_control_snapshot(manager)`, a copy of the status made under the lock, with the history dropped.
The route holds no lock while it renders and changes nothing, so it can't slow down or corrupt a
run. The two reads are separate, so a run that ends between them can show "file" and "finished"
on the same load. The review accepted that: the next reload is consistent, and a combined lock
just for a status line would add coupling.

**Server-rendered status instead of a live one.** The status is filled in by Jinja when the
page renders, and the page has no `<script>` at all (`test_index_uses_no_external_assets`). To
see a change you reload. A live status would need a script and another SSE stream like
`/train/stream`, which the issue didn't ask for. Because the content changes, the response is
sent with `Cache-Control: no-store` (`test_index_is_not_cached`). Without it, Back/Forward could
show an old copy that still says "running" after the run has finished. `/play` uses the same
header for a different reason: its page embeds a one-off session id.

**Every training state has a test, and the error text is escaped.** The status strip has four
branches: idle, running (episode N of M), error (with `training.error`), and stopped or finished
(after N episodes). The first version showed an error as "error after N episodes", with no
reason. The review flagged that, and also that only three of the five states had tests.
`757bb31` shows the message, and adds `test_index_shows_a_stopped_run` (start 20,000 episodes,
then stop) and `test_index_shows_why_a_run_failed`. The failing-run test monkeypatches
`pong_rl.manager.train` to raise `RuntimeError("boom <b>")` and checks that the page contains
`boom &lt;b&gt;`. That shows the message is displayed, and that Jinja's autoescape stops an
exception message from injecting HTML.

## Good to Know

- **A static illustration, not a game.** The hero's field is inline SVG: two `<rect>` paddles,
  a dashed centre `<line>` and four `<circle>`s fading in opacity to suggest a moving ball. An
  animated preview would have needed JavaScript running its own physics, which breaks the
  project's rule that Python owns all game state. The paddle colours are set by CSS classes
  (`.field .agent { fill: var(--agent) }`) rather than `fill="var(--agent)"`, because browsers
  don't reliably support `var()` inside SVG presentation attributes.
- **File name only, never the path.** The status shows `Path(QTABLE_PATH).name`, for example
  `hard.npz`, so the page never shows a local directory like `C:\Users\...`.
  `test_index_names_the_qtable_file` checks that `tmp_path` does not appear in the output.
  `QTABLE_PATH` defaults to `None` in `create_app`, and the CLI passes `qtable.npz`, so the route
  handles both cases.
- **Cost of a page load.** When there's no dashboard policy, every home page hit calls
  `load_policy()`, which reads the `.npz` file with `allow_pickle=False`. That's the same cost as
  opening a `/watch` stream. `_control_snapshot()` copies up to 2,000 history points only to
  delete them, which takes well under a millisecond. The review left both as they are; a
  `snapshot(include_history=False)` would be a separate refactor.
- **Responsive with one breakpoint.** The hero is a two-column grid and the cards are three
  columns; below 720px both become one column. Headless Chrome won't make a window narrower than
  about 500px, so a `--window-size=420,...` screenshot looks cut off even when the page is fine.
  The check was done at 1280px and 600px instead.
- **Real numbers.** The test suite went from 364 to 377 tests: 3 for the layout, 7 for the agent
  and training status, and 3 from the review fix. It runs in about 5 s.

## Questions to explore

- Add a small script that subscribes to `/train/stream` and updates the training status line
  live. What would you have to change in the "the page has no `<script>`" test, and is the
  live status worth one more open SSE connection per visitor?
- Train with `pong-rl train --out hard.npz --difficulty hard`, run `pong-rl serve --qtable hard.npz`,
  then finish a dashboard run. The home page switches to "last dashboard run". Restart the
  server: what does it say now, and why?
- Remove the `no-store` header, start a dashboard run, open `/`, click through to `/dashboard`,
  wait for the run to finish, then press Back. What does the home page say?
