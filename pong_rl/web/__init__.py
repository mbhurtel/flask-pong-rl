"""Flask viewing/control layer: an app factory with no module-level state."""

from flask import Flask

from pong_rl.web.routes import bp

DEFAULT_CONFIG = {"TESTING": False}


def create_app(config: dict | None = None) -> Flask:
    """Build a new Flask app, applying ``config`` on top of the defaults."""
    app = Flask(__name__)
    app.config.from_mapping(DEFAULT_CONFIG)
    app.config.from_mapping(config or {})
    app.register_blueprint(bp)
    return app
