"""Flask viewing/control layer: an app factory with no module-level state."""

from flask import Flask

from pong_rl.web.routes import bp

DEFAULT_CONFIG = {
    "TESTING": False,
    # Q-table the viewer's agent plays with; None or a missing file means an untrained agent.
    "QTABLE_PATH": None,
    "STREAM_FPS": 30,
}


def create_app(config: dict | None = None) -> Flask:
    """Build a new Flask app, applying ``config`` on top of the defaults."""
    app = Flask(__name__)
    app.config.from_mapping(DEFAULT_CONFIG)
    app.config.from_mapping(config or {})
    fps = app.config["STREAM_FPS"]
    if isinstance(fps, bool) or not isinstance(fps, int | float) or not 0 < fps <= 1000:
        raise ValueError(f"STREAM_FPS must be a number in (0, 1000], got {fps!r}")
    app.register_blueprint(bp)
    return app
