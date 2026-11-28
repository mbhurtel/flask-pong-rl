import pytest

from pong_rl.web import create_app
from pong_rl.web.routes import MANAGER_KEY


@pytest.fixture
def app():
    app = create_app({"TESTING": True})
    yield app
    stop_training(app)


@pytest.fixture
def client(app):
    return app.test_client()


def stop_training(app, timeout=10.0):
    """Stop the app's training run, if any, and wait for its thread to end."""
    manager = app.extensions[MANAGER_KEY]
    manager.stop()
    assert manager.wait(timeout), "the training thread did not stop"
