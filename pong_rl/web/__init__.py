"""Flask viewing/control layer: an app factory with no module-level state."""

from flask import Flask

from pong_rl.manager import TrainingManager
from pong_rl.play import PlayRegistry
from pong_rl.web.routes import MANAGER_KEY, PLAY_KEY, bp

DEFAULT_CONFIG = {
    "TESTING": False,
    # Q-table the viewer's agent plays with; None or a missing file means an untrained agent.
    "QTABLE_PATH": None,
    "STREAM_FPS": 30,
    # Request bodies are tiny JSON objects; anything bigger is refused with 413 unread.
    "MAX_CONTENT_LENGTH": 16 * 1024,
    # Upper bound on the episodes one dashboard run may ask for (about a minute of training).
    "TRAIN_MAX_EPISODES": 20_000,
    # Seconds between checks for new metrics in /train/stream.
    "TRAIN_STREAM_INTERVAL": 0.5,
    # A play session with no input, frame or stream for this many seconds is removed.
    "PLAY_IDLE_TIMEOUT": 60.0,
    # At most this many play sessions (about one per open /play tab) exist at once.
    "PLAY_MAX_SESSIONS": 32,
}


def _is_number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, int | float)


def create_app(config: dict | None = None) -> Flask:
    """Build a new Flask app, applying ``config`` on top of the defaults.

    Each app gets its own :class:`TrainingManager` and :class:`PlayRegistry`, so apps (and
    tests) never share a training run or a play session.
    """
    app = Flask(__name__)
    app.config.from_mapping(DEFAULT_CONFIG)
    app.config.from_mapping(config or {})
    fps = app.config["STREAM_FPS"]
    if not _is_number(fps) or not 0 < fps <= 1000:
        raise ValueError(f"STREAM_FPS must be a number in (0, 1000], got {fps!r}")
    max_episodes = app.config["TRAIN_MAX_EPISODES"]
    if isinstance(max_episodes, bool) or not isinstance(max_episodes, int) or max_episodes < 1:
        raise ValueError(f"TRAIN_MAX_EPISODES must be an int of at least 1, got {max_episodes!r}")
    interval = app.config["TRAIN_STREAM_INTERVAL"]
    if not _is_number(interval) or not 0 < interval <= 60:
        raise ValueError(f"TRAIN_STREAM_INTERVAL must be a number in (0, 60], got {interval!r}")
    idle_timeout = app.config["PLAY_IDLE_TIMEOUT"]
    if not _is_number(idle_timeout) or idle_timeout <= 0:
        raise ValueError(f"PLAY_IDLE_TIMEOUT must be a positive number, got {idle_timeout!r}")
    max_sessions = app.config["PLAY_MAX_SESSIONS"]
    if isinstance(max_sessions, bool) or not isinstance(max_sessions, int) or max_sessions < 1:
        raise ValueError(f"PLAY_MAX_SESSIONS must be an int of at least 1, got {max_sessions!r}")
    app.extensions[MANAGER_KEY] = TrainingManager()
    app.extensions[PLAY_KEY] = PlayRegistry(idle_timeout, max_sessions)
    app.register_blueprint(bp)
    return app
