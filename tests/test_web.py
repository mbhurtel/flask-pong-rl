import json
import logging

import pytest

from pong_rl import __version__
from pong_rl.agent import QAgent
from pong_rl.bot import DIFFICULTIES
from pong_rl.engine import GameConfig
from pong_rl.match import Match, Policy
from pong_rl.web import create_app
from pong_rl.web.routes import TICKS_PER_FRAME, sse_frames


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


# --- /watch and /stream ------------------------------------------------------------------

STREAM_KEYS = {"tick", "ball", "paddles", "score", "rally", "field", "agent", "difficulty"}


@pytest.fixture
def fast_client():
    """A client whose stream does not wait between frames."""
    return create_app({"TESTING": True, "STREAM_FPS": 1000}).test_client()


def read_events(response, count):
    """Parse the first ``count`` SSE events of a streamed response, then disconnect."""
    events = []
    chunks = iter(response.response)
    try:
        while len(events) < count:
            chunk = next(chunks)
            text = chunk.decode() if isinstance(chunk, bytes) else chunk
            assert text.startswith("data: ") and text.endswith("\n\n")
            events.append(json.loads(text[len("data: ") : -2]))
    finally:
        response.close()
    return events


def test_watch_serves_canvas_hud_and_scripts(client):
    response = client.get("/watch")
    assert response.status_code == 200
    body = response.get_data(as_text=True)
    assert "<canvas" in body
    for element in ('id="score-left"', 'id="score-right"', 'id="rally"', 'id="agent"'):
        assert element in body
    for difficulty in DIFFICULTIES:
        assert f'value="{difficulty}"' in body
    assert "/static/js/render.js" in body
    assert "/static/js/watch.js" in body
    assert 'data-stream-url="/stream"' in body


def test_index_links_to_watch(client):
    assert 'href="/watch"' in client.get("/").get_data(as_text=True)


@pytest.mark.parametrize("name", ["render.js", "watch.js"])
def test_static_scripts_are_served(client, name):
    response = client.get(f"/static/js/{name}")
    assert response.status_code == 200
    assert "javascript" in response.mimetype
    response.close()


def test_stream_is_event_stream_with_json_frames(fast_client):
    response = fast_client.get("/stream?difficulty=easy")
    assert response.status_code == 200
    assert response.mimetype == "text/event-stream"
    assert response.headers["Cache-Control"] == "no-cache"
    (frame,) = read_events(response, 1)
    assert set(frame) == STREAM_KEYS
    assert frame["difficulty"] == "easy"
    assert frame["agent"] == "untrained"
    assert frame["field"]["width"] == GameConfig().width


def test_stream_defaults_to_medium(fast_client):
    (frame,) = read_events(fast_client.get("/stream"), 1)
    assert frame["difficulty"] == "medium"


def test_stream_advances_ticks_per_frame(fast_client):
    frames = read_events(fast_client.get("/stream"), 4)
    assert [frame["tick"] for frame in frames] == [n * TICKS_PER_FRAME for n in range(4)]


def test_stream_is_reproducible_per_seed(fast_client):
    first = read_events(fast_client.get("/stream?seed=9"), 20)
    second = read_events(fast_client.get("/stream?seed=9"), 20)
    other = read_events(fast_client.get("/stream?seed=10"), 20)
    assert first == second
    assert first != other


@pytest.mark.parametrize(
    "query",
    [
        "difficulty=impossible",
        "difficulty=",
        "difficulty=EASY",
        "seed=abc",
        "seed=-1",
        "seed=1.5",
        "seed=%201",
        f"seed={2**32}",
        "seed=" + "1" * 5000,
        "seed=" + "0" * 11,
        "seed=",
    ],
)
def test_stream_rejects_bad_parameters(fast_client, query):
    response = fast_client.get(f"/stream?{query}")
    assert response.status_code == 400
    assert response.is_json
    assert "error" in response.get_json()


def test_stream_accepts_the_largest_seed(fast_client):
    response = fast_client.get(f"/stream?seed={2**32 - 1}")
    assert response.status_code == 200
    read_events(response, 1)


def test_stream_uses_the_configured_qtable(tmp_path):
    path = tmp_path / "qtable.npz"
    QAgent(seed=0).save(path)
    app = create_app({"TESTING": True, "STREAM_FPS": 1000, "QTABLE_PATH": str(path)})
    (frame,) = read_events(app.test_client().get("/stream"), 1)
    assert frame["agent"] == "trained"


def test_stream_falls_back_when_the_qtable_is_missing(tmp_path):
    app = create_app({"TESTING": True, "STREAM_FPS": 1000, "QTABLE_PATH": tmp_path / "no.npz"})
    (frame,) = read_events(app.test_client().get("/stream"), 1)
    assert frame["agent"] == "untrained"


def test_stream_picks_up_a_qtable_saved_after_startup(tmp_path):
    path = tmp_path / "qtable.npz"
    client = create_app({"TESTING": True, "STREAM_FPS": 1000, "QTABLE_PATH": path}).test_client()
    assert read_events(client.get("/stream"), 1)[0]["agent"] == "untrained"
    QAgent(seed=0).save(path)
    assert read_events(client.get("/stream"), 1)[0]["agent"] == "trained"


def test_client_disconnect_ends_the_stream(fast_client, caplog):
    with caplog.at_level(logging.INFO, logger="pong_rl.web.routes"):
        read_events(fast_client.get("/stream"), 3)
    assert "stream ended after 3 frames" in caplog.text


def test_viewers_get_independent_matches(fast_client):
    first, second = fast_client.get("/stream"), fast_client.get("/stream")
    first_events, second_events = iter(first.response), iter(second.response)
    try:
        first_ticks = [json.loads(next(first_events)[6:])["tick"] for _ in range(5)]
        second_tick = json.loads(next(second_events)[6:])["tick"]
        first_next = json.loads(next(first_events)[6:])["tick"]
    finally:
        first.close()
        second.close()
    assert first_ticks == [n * TICKS_PER_FRAME for n in range(5)]
    assert second_tick == 0  # the second viewer starts its own game
    assert first_next == 5 * TICKS_PER_FRAME  # and did not advance the first one


def test_sse_frames_paces_on_a_fixed_deadline():
    now = [0.0]
    sleeps = []

    def clock():
        return now[0]

    def sleep(seconds):
        sleeps.append(round(seconds, 6))
        now[0] += seconds

    frames = sse_frames(Match(Policy.untrained()), fps=10, sleep=sleep, clock=clock)
    for _ in range(4):
        next(frames)
        now[0] += 0.03  # simulating and sending took 30 ms
    frames.close()
    assert sleeps == [0.07, 0.07, 0.07]


def test_sse_frames_does_not_burst_after_falling_behind():
    now = [0.0]
    sleeps = []

    def sleep(seconds):
        sleeps.append(round(seconds, 6))
        now[0] += seconds

    frames = sse_frames(Match(Policy.untrained()), fps=10, sleep=sleep, clock=lambda: now[0])
    next(frames)
    now[0] += 1.0  # a 1 s stall
    next(frames)  # behind schedule: no sleep, and the deadline restarts from now
    next(frames)
    frames.close()
    assert sleeps == [0.1]


@pytest.mark.parametrize("fps", [0, -1, 1001, "30", True, None])
def test_create_app_rejects_a_bad_stream_fps(fps):
    with pytest.raises(ValueError, match="STREAM_FPS"):
        create_app({"STREAM_FPS": fps})
