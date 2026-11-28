# flask-pong-rl

A tabular Q-learning agent that learns an original pong-style game against a scripted bot.
Everything is pure Python + NumPy: no GPU, no data files. Python owns all game state and training
runs headless from the command line. Flask is only a viewing/control layer: frames are streamed to
the browser over Server-Sent Events as JSON, and the JavaScript just draws them on a canvas.

This is a practice project for learning agentic AI workflows: every issue is planned, implemented
and reviewed by an AI coding agent under the maintainer's approval (see [AGENTS.md](AGENTS.md)).

## Status

The game engine, scripted bot, environment, Q-learning agent and headless training are in place:
`pong-rl train` trains an agent and saves its Q-table. The web app still serves a simple index
page; the live viewer and training dashboard arrive in later issues.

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
pong-rl serve                               # http://127.0.0.1:5000
pong-rl serve --host 0.0.0.0 --port 8080    # custom interface and port
```

`train` options: `--episodes N`, `--seed S` (one seed fixes the game, bot and agent, so the same
seed gives the same run), `--difficulty easy|medium|hard`, `--out PATH` (the Q-table and its
config as `.npz`), `--log PATH` (one JSON line per episode), `--log-every K` (a progress line
every K episodes, `0` for none) and `--eval-episodes M` (greedy games played after training to
report the win rate, `0` to skip). With the defaults, training takes about 10 seconds and the
greedy agent wins about half its points against the medium bot.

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
  cli.py             pong-rl console script (train, serve)
  web/
    __init__.py      create_app() Flask app factory
    routes.py        HTTP routes
    templates/       HTML templates
tests/               pytest suite
docs/digest/         one learning digest per issue
pyproject.toml       package metadata, dependencies, ruff and pytest config
AGENTS.md            workflow for AI agents and humans
.claude/skills/      agent skills: git-commit, pr-description, pr-review, digest
```
