# flask-pong-rl

A tabular Q-learning agent that learns an original pong-style game against a scripted bot.
Everything is pure Python + NumPy: no GPU, no data files. Python owns all game state and training
runs headless from the command line. Flask is only a viewing/control layer: frames are streamed to
the browser over Server-Sent Events as JSON, and the JavaScript just draws them on a canvas.

This is a practice project for learning agentic AI workflows: every issue is planned, implemented
and reviewed by an AI coding agent under the maintainer's approval (see [AGENTS.md](AGENTS.md)).

## Status

The game engine, scripted bot, environment, Q-learning agent and headless training are in place:
`pong-rl train` trains an agent and saves its Q-table, and `pong-rl serve` lets you watch it play
the bot in the browser at `/watch`. The training dashboard arrives in a later issue.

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
pong-rl serve                               # http://127.0.0.1:5000, watch at /watch
pong-rl serve --qtable hard.npz             # watch the agent from a specific Q-table
pong-rl serve --host 0.0.0.0 --port 8080    # custom interface and port
```

`train` options: `--episodes N`, `--seed S` (one seed fixes the game, bot and agent, so the same
seed gives the same run), `--difficulty easy|medium|hard`, `--out PATH` (the Q-table and its
config as `.npz`), `--log PATH` (one JSON line per episode), `--log-every K` (a progress line
every K episodes, `0` for none) and `--eval-episodes M` (greedy games played after training to
report the win rate, `0` to skip). With the defaults, training takes about 10 seconds and the
greedy agent wins about half its points against the medium bot.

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

`serve` binds to `127.0.0.1` by default and always runs with `debug=False`. Binding to `0.0.0.0`
makes the server reachable from other machines on your network, so only do that on a network you
trust.

## Development

```bash
pytest -q
pre-commit run --all-files
```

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
  cli.py             pong-rl console script (train, serve)
  web/
    __init__.py      create_app() Flask app factory
    routes.py        HTTP routes: /, /watch, /stream (SSE)
    templates/       HTML templates
    static/js/       render.js (canvas drawing) and watch.js (stream + HUD)
tests/               pytest suite
docs/digest/         one learning digest per issue
pyproject.toml       package metadata, dependencies, ruff and pytest config
AGENTS.md            workflow for AI agents and humans
.claude/skills/      agent skills: git-commit, pr-description, pr-review, digest
```
