from pong_rl import __version__
from pong_rl.web import create_app


def test_index_returns_html_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.mimetype == "text/html"
    body = response.get_data(as_text=True)
    assert "flask-pong-rl" in body
    assert __version__ in body


def test_create_app_applies_config_override():
    app = create_app({"TESTING": True, "CUSTOM_KEY": 42})
    assert app.config["TESTING"] is True
    assert app.config["CUSTOM_KEY"] == 42


def test_create_app_defaults_without_config():
    app = create_app()
    assert app.config["TESTING"] is False


def test_apps_are_independent():
    first = create_app({"TESTING": True})
    second = create_app({"TESTING": True})
    assert first is not second
    first.config["CUSTOM_KEY"] = "changed"
    assert "CUSTOM_KEY" not in second.config
