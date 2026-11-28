# flask-pong-rl

A tabular Q-learning agent that learns an original pong-style game against a scripted bot.
Everything is pure Python + NumPy: no GPU, no data files. Python owns all game state and training
runs headless from the command line. Flask is only a viewing/control layer: frames are streamed to
the browser over Server-Sent Events as JSON, and the JavaScript just draws them on a canvas.

This is a practice project for learning agentic AI workflows: every issue is planned, implemented
and reviewed by an AI coding agent under the maintainer's approval (see [AGENTS.md](AGENTS.md)).

## Status

Scaffold only. `pong-rl train` is a placeholder and the web app serves a simple index page. The
game engine, bot, environment, agent and live viewer arrive in later issues.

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
pong-rl train                               # placeholder: prints "not implemented yet"
pong-rl serve                               # http://127.0.0.1:5000
pong-rl serve --host 0.0.0.0 --port 8080    # custom interface and port
```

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

Coming in later issues: `pong_rl/engine.py`, `bot.py`, `env.py`, `agent.py` and `training.py`.
