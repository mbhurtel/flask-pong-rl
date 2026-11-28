# flask-pong-rl

[![CI](https://github.com/mbhurtel/flask-pong-rl/actions/workflows/ci.yml/badge.svg)](https://github.com/mbhurtel/flask-pong-rl/actions/workflows/ci.yml)

A tabular Q-learning agent that learns an original pong-style game against a scripted bot.
Everything is pure Python + NumPy: no GPU, no data files. Python owns all game state and training
runs headless from the command line. Flask is only a viewing/control layer: frames are streamed to
the browser over Server-Sent Events as JSON, and the JavaScript just draws them on a canvas.

This is a practice project for learning agentic AI workflows: every issue is planned, implemented
and reviewed by an AI coding agent under the maintainer's approval (see [AGENTS.md](AGENTS.md)).

## Status

The game engine, scripted bot, environment, Q-learning agent and headless training are in place:
`pong-rl train` trains an agent and saves its Q-table, and `pong-rl serve` lets you watch it play
the bot in the browser at `/watch`, train it from the browser at `/dashboard` and play
against the bot or the agent yourself at `/play`.

## Requirements

- Python 3.11 or newer

## Install

```bash
git clone https://github.com/mbhurtel/flask-pong-rl.git
cd flask-pong-rl
python -m venv .venv

# Windows
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\pre-commit install

# Linux / macOS
.venv/bin/python -m pip install -e ".[dev]"
.venv/bin/pre-commit install
```

Activate the virtual environment to put the `pong-rl` command on your `PATH`:

```bash
.venv\Scripts\activate        # Windows (cmd or PowerShell)
source .venv/Scripts/activate # Windows (Git Bash)
source .venv/bin/activate     # Linux / macOS
```

Without activating, call it by path instead: `.venv/Scripts/pong-rl` or `.venv/bin/pong-rl`.

## Usage

```bash
pong-rl --help
pong-rl train                               # 3000 episodes vs. the medium bot -> qtable.npz
pong-rl train --episodes 5000 --seed 1 --difficulty hard --out hard.npz --log train.jsonl
pong-rl serve                               # http://127.0.0.1:5000: /watch, /dashboard, /play
pong-rl serve --qtable hard.npz             # watch the agent from a specific Q-table
pong-rl serve --host 0.0.0.0 --port 8080    # custom interface and port
```

`train` options: `--episodes N`, `--seed S` (one seed fixes the game, bot and agent, so the same
seed gives the same run), `--difficulty easy|medium|hard`, `--out PATH` (the Q-table and its
config as `.npz`), `--log PATH` (one JSON line per episode), `--log-every K` (a progress line
every K episodes, `0` for none) and `--eval-episodes M` (greedy games played after training to
report the win rate, `0` to skip). With the defaults, training takes about 10 seconds and the
greedy agent wins about half its points against the medium bot.

## Home page

Open <http://127.0.0.1:5000/> after `pong-rl serve`. It has a card for each page (Watch, Train,
Play) and a status line that says:

- **Agent:** where new games get the agent from: the last dashboard run, the `--qtable` file (by
  name), or neither, in which case the agent is untrained and moves at random.
- **Training:** whether a dashboard run is idle, running (with its episode count), finished,
  stopped or failed.

The status is read once when the page loads: reload it to see a change. The page loads no
scripts and no external assets; the field illustration is inline SVG.

## Watching the agent

Open <http://127.0.0.1:5000/watch> after `pong-rl serve`. The page shows the agent (left paddle)
playing the bot (right paddle) with the score, the current rally and which agent is playing. The
bot difficulty can be changed on the page.

The server runs the match and streams it with Server-Sent Events: `GET /stream?difficulty=medium`
returns `text/event-stream` with one `data: {json frame}` event at about 30 FPS (two engine ticks
per frame). An optional `seed` (0 to 2^32 - 1, default 0) picks the game, and an unknown
difficulty or a bad seed returns 400. Each viewer gets its own game. The agent plays greedily
with the Q-table from `--qtable` (default `qtable.npz`, the file `train` writes). Without that
file it is an untrained agent that moves at random, and the page says so. The file is read again
for every new stream, so after training finishes a page reload picks it up.

The browser only draws: `pong_rl/web/static/js/render.js` paints the field, paddles, ball and
score from each frame, scaled from the field size the server sends.

## Training from the browser

Open <http://127.0.0.1:5000/dashboard> after `pong-rl serve`. Pick the number of episodes, the
bot difficulty and a seed, then press Start. The page shows the episode count, epsilon and two
live line charts: the rolling mean reward and the rolling win rate, both over the last 100
episodes. Stop ends the run after the current episode. Only one run can be active at a time.

When a run finishes or is stopped, its Q-table is published to the viewer: new `/watch` streams
play with it instead of the `--qtable` file. It lives in memory only, so it is gone after a
server restart; use `pong-rl train` to keep a Q-table on disk.

Training runs in a background thread of the server. The browser only sends commands and draws
the metrics it receives; the charts are drawn on a canvas by `static/js/chart.js`, with no
chart library or CDN.

| Endpoint | Does |
| --- | --- |
| `POST /train/start` | JSON body `{"episodes": 3000, "difficulty": "medium", "seed": 0}`, every key optional. Returns 202 with the status (without the history), 400 for a bad body (episodes 1 to 20,000, seed 0 to 2^32 - 1) and 409 while a run is active. |
| `POST /train/stop` | Asks the active run to stop; `stopping` says whether there was one. Returns the status without the history. |
| `GET /train/status` | Status, params, last episode and the metric history (the last 2,000 episodes). |
| `GET /train/stream` | Server-Sent Events: the full history first, then only the new points about twice a second. |

Both POSTs need `Content-Type: application/json` and return 415 without it, and request bodies
over 16 KiB return 413. A cross-origin page can POST `text/plain` or form data without the
browser asking the server first, so without the JSON requirement any site open in your browser
could start or stop training on localhost. `POST /input` has the same guard.

## Playing against the bot or the agent

Open <http://127.0.0.1:5000/play> after `pong-rl serve`. You play the left paddle with W/S or the
arrow keys. `/play?opponent=bot&difficulty=hard` picks the scripted bot and its difficulty, and
`/play?opponent=agent` the trained agent (the dashboard's last run, or else the `--qtable` file).
The agent learned on the left paddle, so it sees the field mirrored when it plays the right one.
Without a trained Q-table the page says so and you play the bot instead. An optional `seed` (0 to
2^32 - 1, default 0) picks the game.

Every page load starts its own game on the server under a random session id. The page draws it
with the same renderer as `/watch` and sends a key only when it goes down or up:

| Endpoint | Does |
| --- | --- |
| `GET /play` | Starts a session and serves the page. 400 for a bad `opponent`, `difficulty` or `seed`; 503 when 32 sessions are already open. |
| `GET /play/stream?session=ID` | Server-Sent Events: the session's frames at about 30 FPS. 404 for an unknown or expired session. A new stream for the same session ends the old one. |
| `POST /input` | JSON body `{"session": ID, "action": "up"}` (`up`, `down` or `stay`); the paddle keeps moving that way until the next input. 204 on success, 400 for any other body, 404 for an unknown or expired session, 415 without `Content-Type: application/json`. |

A session with no input and no open stream for 60 seconds is removed, so closing the tab cleans
it up. Press New game for a fresh session.

## Running the server

`serve` uses the Flask development server with `threaded=True`, so each viewer stream, the
metric stream, each play request and the training run get their own thread. That is enough for a local demo, but it
is not a production server: it is not hardened and does not scale. Run it on your own machine.

`serve` binds to `127.0.0.1` by default and always runs with `debug=False`. Binding to `0.0.0.0`
makes the server reachable from other machines on your network, so only do that on a network you
trust.

## Development

```bash
pytest -q                  # the whole suite, about 10 s
pytest -q -m "not slow"    # skip the training smoke test
pre-commit run --all-files
```

`tests/test_smoke.py` is marked `slow`: it trains 300 episodes against the easy bot with seed 0
and checks that the win rate goes up and beats a random policy (about 2 s locally, under 60 s
by assertion).

CI (`.github/workflows/ci.yml`) runs on every pull request and every push to `main`: Ubuntu,
Python 3.12, `pip install -e ".[dev]"`, `pre-commit run --all-files`, then the full `pytest`
suite, smoke test included. pip downloads and the pre-commit environments are cached.

The per-issue workflow (commit plan, approvals, PR, review, digest) is described in
[AGENTS.md](AGENTS.md).

## Repository layout

```
pong_rl/
  __init__.py        package version
  engine.py          game state and physics
  bot.py             scripted opponent with difficulty levels
  env.py             Gym-style environment (reset/step, rewards)
  agent.py           tabular Q-learning agent, Q-table save/load
  training.py        training loop, episode logs, greedy evaluation
  match.py           continuous agent-vs-bot match for the viewer
  manager.py         TrainingManager: one background training run, thread-safe snapshots
  play.py            PlaySession and PlayRegistry: human play games with an idle timeout
  cli.py             pong-rl console script (train, serve)
  web/
    __init__.py      create_app() Flask app factory
    routes.py        HTTP routes: /, /watch, /stream, /dashboard, /train/*, /play, /input
    templates/       HTML templates
    static/js/       render.js and watch.js (viewer), chart.js and dashboard.js (training),
                     play.js (human play)
tests/               pytest suite
docs/digest/         one learning digest per issue
pyproject.toml       package metadata, dependencies, ruff and pytest config
.github/workflows/   ci.yml: lint and tests on every pull request and push to main
AGENTS.md            workflow for AI agents and humans
.claude/skills/      agent skills: git-commit, pr-description, pr-review, digest
```
