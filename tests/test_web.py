import itertools
import json
import logging
import re
import threading

import pytest

from pong_rl import __version__
from pong_rl.agent import QAgent
from pong_rl.bot import DIFFICULTIES
from pong_rl.engine import GameConfig
from pong_rl.manager import TrainingManager
from pong_rl.match import Match, Policy
from pong_rl.play import PlayRegistry
from pong_rl.web import create_app
from pong_rl.web.routes import (
    MANAGER_KEY,
    PLAY_KEY,
    TICKS_PER_FRAME,
    TRAIN_DEFAULTS,
    sse_frames,
    sse_metrics,
)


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


# --- training dashboard ------------------------------------------------------------------

LONG_RUN = 20_000  # the default TRAIN_MAX_EPISODES: never finishes within a test
SNAPSHOT_KEYS = {"status", "run", "params", "episode", "error", "history"}


def manager_of(app):
    return app.extensions[MANAGER_KEY]


def finish_run(client, app, **params):
    response = client.post("/train/start", json=params)
    assert response.status_code == 202
    assert manager_of(app).wait(10.0)
    return client.get("/train/status").get_json()


def test_dashboard_serves_controls_charts_and_scripts(client):
    response = client.get("/dashboard")
    assert response.status_code == 200
    body = response.get_data(as_text=True)
    for element in (
        'id="start"',
        'id="stop"',
        'id="episodes"',
        'id="seed"',
        'id="reward-chart"',
        'id="win-chart"',
        'data-start-url="/train/start"',
        'data-stop-url="/train/stop"',
        'data-stream-url="/train/stream"',
        f'max="{LONG_RUN}"',
        "/static/js/chart.js",
        "/static/js/dashboard.js",
    ):
        assert element in body
    for difficulty in DIFFICULTIES:
        assert f'value="{difficulty}"' in body
    assert '<script src="http' not in body  # no CDN: every script is served locally


def test_index_links_to_dashboard(client):
    assert 'href="/dashboard"' in client.get("/").get_data(as_text=True)


@pytest.mark.parametrize("name", ["chart.js", "dashboard.js"])
def test_dashboard_scripts_are_served(client, name):
    response = client.get(f"/static/js/{name}")
    assert response.status_code == 200
    assert "javascript" in response.mimetype
    response.close()


def test_each_app_has_its_own_manager():
    first, second = create_app({"TESTING": True}), create_app({"TESTING": True})
    assert isinstance(manager_of(first), TrainingManager)
    assert manager_of(first) is not manager_of(second)


def test_status_starts_idle(client):
    response = client.get("/train/status")
    assert response.status_code == 200
    snapshot = response.get_json()
    assert set(snapshot) == SNAPSHOT_KEYS
    assert snapshot["status"] == "idle"
    assert snapshot["history"] == []


def test_start_returns_202_and_runs_to_the_end(client, app):
    response = client.post("/train/start", json={"episodes": 10, "difficulty": "easy", "seed": 3})
    assert response.status_code == 202
    assert response.get_json()["params"] == {"episodes": 10, "difficulty": "easy", "seed": 3}
    assert "history" not in response.get_json()  # only /train/status and the stream send it
    snapshot = finish_run_status(client, app)
    assert snapshot["status"] == "finished"
    assert len(snapshot["history"]) == 10


def finish_run_status(client, app):
    assert manager_of(app).wait(10.0)
    return client.get("/train/status").get_json()


def test_start_without_a_body_uses_the_defaults(client):
    response = client.post("/train/start", content_type="application/json")
    assert response.status_code == 202
    assert response.get_json()["params"] == TRAIN_DEFAULTS


@pytest.mark.parametrize("url", ["/train/start", "/train/stop"])
@pytest.mark.parametrize(
    "content_type", [None, "text/plain", "application/x-www-form-urlencoded", "multipart/form-data"]
)
def test_control_endpoints_refuse_non_json_requests(client, app, url, content_type):
    # Content types a cross-origin page may POST without a CORS preflight (CSRF).
    response = client.post(url, data='{"episodes": 10}', content_type=content_type)
    assert response.status_code == 415
    assert "application/json" in response.get_json()["error"]
    assert manager_of(app).snapshot()["status"] == "idle"


def test_stop_refuses_a_non_json_request_while_running(client, app):
    client.post("/train/start", json={"episodes": LONG_RUN})
    assert client.post("/train/stop", data="", content_type="text/plain").status_code == 415
    assert manager_of(app).snapshot()["status"] == "running"


def test_start_refuses_an_oversized_body(client, app):
    body = json.dumps({"episodes": 10, "padding": "x" * 20_000})
    response = client.post("/train/start", data=body, content_type="application/json")
    assert response.status_code == 413
    assert manager_of(app).snapshot()["status"] == "idle"


def test_second_start_while_running_returns_409(client):
    assert client.post("/train/start", json={"episodes": LONG_RUN}).status_code == 202
    response = client.post("/train/start", json={"episodes": 5})
    assert response.status_code == 409
    body = response.get_json()
    assert "error" in body
    assert body["status"] == "running"
    assert body["params"]["episodes"] == LONG_RUN
    assert "history" not in body


def test_stop_ends_a_running_run(client, app):
    client.post("/train/start", json={"episodes": LONG_RUN})
    response = client.post("/train/stop", json={})
    assert response.status_code == 200
    assert response.get_json()["stopping"] is True
    assert "history" not in response.get_json()
    snapshot = finish_run_status(client, app)
    assert snapshot["status"] == "stopped"
    assert snapshot["episode"] < LONG_RUN


def test_stop_without_a_run_is_harmless(client):
    response = client.post("/train/stop", content_type="application/json")
    assert response.status_code == 200
    assert response.get_json()["stopping"] is False
    assert response.get_json()["status"] == "idle"


@pytest.mark.parametrize(
    "body",
    [
        {"episodes": 0},
        {"episodes": LONG_RUN + 1},
        {"episodes": "10"},
        {"episodes": 1.5},
        {"episodes": True},
        {"episodes": None},
        {"difficulty": "impossible"},
        {"difficulty": 1},
        {"difficulty": ["easy"]},
        {"seed": -1},
        {"seed": 2**32},
        {"seed": False},
        {"speed": 2},
        [1, 2],
        "text",
        None,
    ],
)
def test_start_rejects_bad_bodies(client, app, body):
    response = client.post("/train/start", data=json.dumps(body), content_type="application/json")
    assert response.status_code == 400
    assert "error" in response.get_json()
    assert manager_of(app).snapshot()["status"] == "idle"


def test_start_rejects_invalid_json(client):
    response = client.post("/train/start", data="{not json", content_type="application/json")
    assert response.status_code == 400
    assert "error" in response.get_json()


def test_start_respects_a_configured_episode_cap():
    app = create_app({"TESTING": True, "TRAIN_MAX_EPISODES": 50})
    response = app.test_client().post("/train/start", json={"episodes": 51})
    assert response.status_code == 400
    assert "1..50" in response.get_json()["error"]


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("TRAIN_MAX_EPISODES", 0),
        ("TRAIN_MAX_EPISODES", 1.5),
        ("TRAIN_MAX_EPISODES", True),
        ("TRAIN_STREAM_INTERVAL", 0),
        ("TRAIN_STREAM_INTERVAL", 61),
        ("TRAIN_STREAM_INTERVAL", "1"),
    ],
)
def test_create_app_rejects_bad_training_config(key, value):
    with pytest.raises(ValueError, match=key):
        create_app({key: value})


def test_watch_uses_the_policy_of_a_finished_dashboard_run(client, app):
    app.config["STREAM_FPS"] = 1000
    assert read_events(client.get("/stream"), 1)[0]["agent"] == "untrained"
    finish_run(client, app, episodes=5, difficulty="easy")
    assert read_events(client.get("/stream"), 1)[0]["agent"] == "trained"


def test_train_stream_starts_with_the_full_snapshot(client, app):
    finish_run(client, app, episodes=6, difficulty="easy")
    response = client.get("/train/stream")
    assert response.status_code == 200
    assert response.mimetype == "text/event-stream"
    assert response.headers["Cache-Control"] == "no-cache"
    (event,) = read_events(response, 1)
    assert event["reset"] is True
    assert event["status"] == "finished"
    assert [point["episode"] for point in event["points"]] == list(range(1, 7))
    assert "history" not in event


def test_train_stream_disconnect_ends_the_generator(client, caplog):
    with caplog.at_level(logging.INFO, logger="pong_rl.web.routes"):
        read_events(client.get("/train/stream"), 1)
    assert "training stream ended" in caplog.text


class FakeManager:
    """Hands out queued snapshots (the last one repeats) and exposes its lock."""

    def __init__(self, snapshots):
        self.snapshots = list(snapshots)
        self.calls = []
        self.lock = threading.Lock()

    def snapshot(self, since=0):
        with self.lock:
            self.calls.append(since)
            snap = self.snapshots[0] if len(self.snapshots) == 1 else self.snapshots.pop(0)
            history = [dict(point) for point in snap["history"] if point["episode"] > since]
            return {**snap, "history": history}


def fake_snapshot(run, status, episodes):
    return {
        "status": status,
        "run": run,
        "params": None,
        "episode": episodes[-1] if episodes else 0,
        "error": None,
        "history": [
            {"episode": n, "reward": 0.0, "win_rate": 0.0, "epsilon": 1.0} for n in episodes
        ],
    }


def collect(generator, count):
    items = [next(generator) for _ in range(count)]
    generator.close()
    return [json.loads(item[6:]) if item.startswith("data: ") else item for item in items]


def test_sse_metrics_sends_deltas_pings_and_resets():
    manager = FakeManager(
        [
            fake_snapshot(1, "running", [1, 2]),
            fake_snapshot(1, "running", [1, 2, 3]),
            fake_snapshot(1, "running", [1, 2, 3]),  # nothing new
            fake_snapshot(1, "finished", [1, 2, 3]),  # only the status changed
            fake_snapshot(2, "running", [1]),  # a new run: asked once with since, once without
            fake_snapshot(2, "running", [1]),
        ]
    )
    first, delta, ping, finished, reset = collect(
        sse_metrics(manager, 0.5, sleep=lambda _: None), 5
    )
    assert first["reset"] is True
    assert [point["episode"] for point in first["points"]] == [1, 2]
    assert delta["reset"] is False
    assert [point["episode"] for point in delta["points"]] == [3]
    assert ping == ": ping\n\n"
    assert finished["status"] == "finished"
    assert finished["points"] == []
    assert reset["reset"] is True
    assert reset["run"] == 2
    assert [point["episode"] for point in reset["points"]] == [1]
    assert manager.calls == [0, 2, 3, 3, 3, 0]


def test_sse_metrics_never_sleeps_holding_the_lock():
    manager = FakeManager([fake_snapshot(1, "running", [1])])
    held = []
    collect(sse_metrics(manager, 0.5, sleep=lambda _: held.append(manager.lock.locked())), 4)
    assert held
    assert not any(held)


def test_sse_metrics_sleeps_the_configured_interval():
    sleeps = []
    manager = FakeManager([fake_snapshot(1, "idle", [])])
    collect(sse_metrics(manager, 0.25, sleep=sleeps.append), 3)
    assert sleeps == [0.25, 0.25]


# --- /play, /play/stream and POST /input -------------------------------------------------


def play_registry(client) -> PlayRegistry:
    return client.application.extensions[PLAY_KEY]


def session_id_in(response):
    match = re.search(r'data-session="([^"]+)"', response.get_data(as_text=True))
    assert match, "the page carries no session id"
    return match.group(1)


def start_play(client, query=""):
    """Load /play and return the new session id (read from the page)."""
    response = client.get(f"/play{query}")
    assert response.status_code == 200, response.get_data(as_text=True)
    return session_id_in(response)


def post_input(client, body, content_type="application/json"):
    data = body if isinstance(body, str) else json.dumps(body)
    return client.post("/input", data=data, content_type=content_type)


def frame_of(chunk):
    text = chunk.decode() if isinstance(chunk, bytes) else chunk
    return json.loads(text[len("data: ") :])


def test_play_serves_canvas_keys_and_scripts(fast_client):
    response = fast_client.get("/play")
    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"
    body = response.get_data(as_text=True)
    assert "<canvas" in body
    assert "/static/js/render.js" in body  # the /watch renderer
    assert "/static/js/play.js" in body
    assert 'data-input-url="/input"' in body
    assert "<kbd>W</kbd>" in body
    assert 'id="fallback"' not in body


def test_play_creates_one_session_per_load(fast_client):
    first, second = start_play(fast_client), start_play(fast_client)
    assert first != second
    assert len(play_registry(fast_client)) == 2


@pytest.mark.parametrize(
    "query", ["?opponent=human", "?opponent=", "?difficulty=impossible", "?seed=-1", "?seed=x"]
)
def test_play_rejects_bad_parameters(fast_client, query):
    response = fast_client.get(f"/play{query}")
    assert response.status_code == 400
    assert "error" in response.get_json()
    assert len(play_registry(fast_client)) == 0


def test_play_with_agent_and_no_qtable_falls_back_to_the_bot(fast_client):
    response = fast_client.get("/play?opponent=agent&difficulty=hard")
    body = response.get_data(as_text=True)
    assert 'id="fallback"' in body
    assert "No trained Q-table yet" in body
    session_id = session_id_in(response)
    (frame,) = read_events(fast_client.get(f"/play/stream?session={session_id}"), 1)
    assert frame["opponent"] == "bot"
    assert frame["difficulty"] == "hard"


def test_play_with_a_trained_agent(tmp_path):
    path = tmp_path / "qtable.npz"
    QAgent(seed=0).save(path)
    app = create_app({"TESTING": True, "STREAM_FPS": 1000, "QTABLE_PATH": str(path)})
    client = app.test_client()
    response = client.get("/play?opponent=agent")
    assert 'id="fallback"' not in response.get_data(as_text=True)
    session_id = session_id_in(response)
    (frame,) = read_events(client.get(f"/play/stream?session={session_id}"), 1)
    assert frame["opponent"] == "agent"
    assert frame["difficulty"] is None


def test_play_refuses_new_sessions_over_the_cap():
    client = create_app({"TESTING": True, "PLAY_MAX_SESSIONS": 1}).test_client()
    start_play(client)
    response = client.get("/play")
    assert response.status_code == 503
    assert "error" in response.get_json()


def test_play_stream_sends_renderer_frames(fast_client):
    session_id = start_play(fast_client, "?difficulty=easy")
    response = fast_client.get(f"/play/stream?session={session_id}")
    assert response.mimetype == "text/event-stream"
    frames = read_events(response, 3)
    assert {"tick", "ball", "paddles", "score", "rally", "field"} <= set(frames[0])
    assert [frame["tick"] for frame in frames] == [0, TICKS_PER_FRAME, 2 * TICKS_PER_FRAME]


@pytest.mark.parametrize("query", ["?session=nope", ""])
def test_play_stream_with_an_unknown_session_returns_404(fast_client, query):
    response = fast_client.get(f"/play/stream{query}")
    assert response.status_code == 404
    assert "error" in response.get_json()


def test_a_new_stream_ends_the_old_one(fast_client):
    session_id = start_play(fast_client)
    old = fast_client.get(f"/play/stream?session={session_id}")
    old_events = iter(old.response)
    next(old_events)
    new = fast_client.get(f"/play/stream?session={session_id}")
    try:
        read_events(new, 1)
        with pytest.raises(StopIteration):  # the old stream stops instead of stepping too
            next(old_events)
    finally:
        old.close()


@pytest.mark.parametrize(("action", "sign"), [("up", -1), ("down", 1), ("stay", 0)])
def test_input_changes_the_paddle_direction(fast_client, action, sign):
    session_id = start_play(fast_client)
    response = fast_client.get(f"/play/stream?session={session_id}")
    events = iter(response.response)
    try:
        positions = [frame_of(next(events))["paddles"]["left"]]
        reply = post_input(fast_client, {"session": session_id, "action": action})
        assert reply.status_code == 204
        positions += [frame_of(next(events))["paddles"]["left"] for _ in range(3)]
    finally:
        response.close()
    moves = [after - before for before, after in itertools.pairwise(positions)]
    speed = TICKS_PER_FRAME * GameConfig().paddle_speed
    assert moves == [sign * speed] * 3


def test_input_with_an_unknown_session_returns_404(fast_client):
    response = post_input(fast_client, {"session": "nope", "action": "up"})
    assert response.status_code == 404
    assert "error" in response.get_json()


def test_input_for_an_expired_session_returns_404():
    clock = {"now": 0.0}
    app = create_app({"TESTING": True})
    app.extensions[PLAY_KEY] = PlayRegistry(idle_timeout=60, clock=lambda: clock["now"])
    client = app.test_client()
    session_id = start_play(client)
    clock["now"] = 61
    assert post_input(client, {"session": session_id, "action": "up"}).status_code == 404
    assert client.get(f"/play/stream?session={session_id}").status_code == 404
    assert len(play_registry(client)) == 0


@pytest.mark.parametrize(
    "body",
    [
        {"action": "up"},
        {"session": "SID"},
        {"session": "SID", "action": "up", "extra": 1},
        {"session": "SID", "action": "UP"},
        {"session": "SID", "action": "jump"},
        {"session": "SID", "action": ""},
        {"session": "SID", "action": None},
        {"session": "SID", "action": 1},
        {"session": "SID", "action": ["up"]},
        {"session": "SID", "action": {"up": 1}},
        {"session": 1, "action": "up"},
        {"session": None, "action": "up"},
        ["SID", "up"],
        "up",
        None,
    ],
)
def test_input_rejects_bad_bodies(fast_client, body):
    session_id = start_play(fast_client)
    if isinstance(body, dict):
        body = {key: session_id if value == "SID" else value for key, value in body.items()}
    response = post_input(fast_client, json.dumps(body))
    assert response.status_code == 400
    assert "error" in response.get_json()


def test_input_rejects_invalid_json(fast_client):
    response = post_input(fast_client, "{not json")
    assert response.status_code == 400


@pytest.mark.parametrize("content_type", ["text/plain", "application/x-www-form-urlencoded"])
def test_input_refuses_non_json_requests(fast_client, content_type):
    session_id = start_play(fast_client)
    body = json.dumps({"session": session_id, "action": "up"})
    assert post_input(fast_client, body, content_type).status_code == 415


def test_input_is_post_only(fast_client):
    assert fast_client.get("/input").status_code == 405


def test_index_links_to_play(client):
    body = client.get("/").get_data(as_text=True)
    assert 'href="/play"' in body
    assert 'href="/play?opponent=agent"' in body


def test_index_has_a_card_per_page(client):
    body = client.get("/").get_data(as_text=True)
    assert body.count('<article class="card">') == 3
    for heading in ("<h2>Watch</h2>", "<h2>Train</h2>", "<h2>Play</h2>"):
        assert heading in body


def test_index_has_field_illustration(client):
    body = client.get("/").get_data(as_text=True)
    assert '<svg class="field"' in body
    assert 'role="img"' in body


def test_index_uses_no_external_assets(client):
    body = client.get("/").get_data(as_text=True)
    assert "http://" not in body
    assert "https://" not in body
    assert "<script" not in body


def agent_status(client):
    body = client.get("/").get_data(as_text=True)
    start = body.index('id="agent-status"')
    return body[start : body.index("</p>", start)]


def training_status(client):
    body = client.get("/").get_data(as_text=True)
    start = body.index('id="training-status"')
    return body[start : body.index("</p>", start)]


def test_index_says_the_agent_is_untrained_without_a_qtable(tmp_path):
    client = create_app({"TESTING": True, "QTABLE_PATH": tmp_path / "no.npz"}).test_client()
    status = agent_status(client)
    assert "<strong>untrained</strong>" in status
    assert 'href="/dashboard"' in status


def test_index_says_the_agent_is_untrained_without_a_qtable_path(client):
    assert "<strong>untrained</strong>" in agent_status(client)


def test_index_names_the_qtable_file(tmp_path):
    path = tmp_path / "hard.npz"
    QAgent(seed=0).save(path)
    client = create_app({"TESTING": True, "QTABLE_PATH": str(path)}).test_client()
    status = agent_status(client)
    assert "<strong>trained</strong>" in status
    assert "<code>hard.npz</code>" in status
    assert str(tmp_path) not in status  # only the file name, never the directory


def test_index_prefers_the_dashboard_run_over_the_qtable_file(client, app, tmp_path):
    path = tmp_path / "qtable.npz"
    QAgent(seed=0).save(path)
    app.config["QTABLE_PATH"] = str(path)
    finish_run(client, app, episodes=5, difficulty="easy")
    status = agent_status(client)
    assert "last dashboard run" in status
    assert "qtable.npz" not in status


def test_index_shows_idle_training_before_any_run(client):
    assert "<strong>idle</strong>" in training_status(client)


def test_index_shows_a_finished_run(client, app):
    finish_run(client, app, episodes=5, difficulty="easy")
    status = training_status(client)
    assert "<strong>finished</strong>" in status
    assert "after 5 episodes" in status


def test_index_shows_a_running_run(client, app):
    response = client.post("/train/start", json={"episodes": 20_000})
    assert response.status_code == 202
    status = training_status(client)
    assert "<strong>running</strong>" in status
    assert "of 20000" in status


def test_index_shows_a_stopped_run(client, app):
    assert client.post("/train/start", json={"episodes": 20_000}).status_code == 202
    client.post("/train/stop", json={})
    assert manager_of(app).wait(10.0)
    assert "<strong>stopped</strong> after" in training_status(client)


def test_index_shows_why_a_run_failed(client, app, monkeypatch):
    def broken_train(*args, **kwargs):
        raise RuntimeError("boom <b>")

    monkeypatch.setattr("pong_rl.manager.train", broken_train)
    finish_run(client, app, episodes=5, difficulty="easy")
    status = training_status(client)
    assert "<strong>error</strong>" in status
    assert "boom &lt;b&gt;" in status  # the message is shown, and escaped


def test_index_is_not_cached(client):
    assert client.get("/").headers["Cache-Control"] == "no-store"


def test_play_script_is_served(client):
    response = client.get("/static/js/play.js")
    assert response.status_code == 200
    assert "javascript" in response.mimetype
    response.close()


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("PLAY_IDLE_TIMEOUT", 0),
        ("PLAY_IDLE_TIMEOUT", "60"),
        ("PLAY_IDLE_TIMEOUT", True),
        ("PLAY_MAX_SESSIONS", 0),
        ("PLAY_MAX_SESSIONS", 1.5),
        ("PLAY_MAX_SESSIONS", True),
    ],
)
def test_create_app_rejects_bad_play_config(key, value):
    with pytest.raises(ValueError, match=key):
        create_app({"TESTING": True, key: value})


def test_sse_frames_stops_when_no_longer_alive():
    match = Match(Policy.untrained(), "easy", seed=0)
    alive = {"value": True}
    frames = sse_frames(match, 1000, sleep=lambda _: None, alive=lambda: alive["value"])
    next(frames)
    next(frames)
    assert match.game.tick == TICKS_PER_FRAME
    alive["value"] = False  # e.g. a newer stream took over while this one waited at the yield
    with pytest.raises(StopIteration):
        next(frames)
    assert match.game.tick == TICKS_PER_FRAME  # not stepped once it stopped being alive


def test_a_superseded_stream_never_steps_the_game(fast_client):
    session_id = start_play(fast_client)
    old = fast_client.get(f"/play/stream?session={session_id}")
    old_events = iter(old.response)
    next(old_events)
    new = fast_client.get(f"/play/stream?session={session_id}")
    new_events = iter(new.response)
    try:
        assert frame_of(next(new_events))["tick"] == 0
        with pytest.raises(StopIteration):
            next(old_events)
        assert frame_of(next(new_events))["tick"] == TICKS_PER_FRAME
    finally:
        old.close()
        new.close()


def test_stream_ends_when_its_session_expires():
    clock = {"now": 0.0}
    app = create_app({"TESTING": True, "STREAM_FPS": 1000})
    app.extensions[PLAY_KEY] = PlayRegistry(idle_timeout=60, clock=lambda: clock["now"])
    client = app.test_client()
    session_id = start_play(client)
    response = client.get(f"/play/stream?session={session_id}")
    events = iter(response.response)
    try:
        next(events)
        clock["now"] = 61  # the client stalled at the yield for longer than the timeout
        with pytest.raises(StopIteration):
            next(events)
    finally:
        response.close()
    assert len(play_registry(client)) == 0


# --- HTTP surface across all endpoints ---------------------------------------------------

GET_ROUTES = [
    "/",
    "/watch",
    "/stream",
    "/dashboard",
    "/train/status",
    "/train/stream",
    "/play",
    "/play/stream",
]
POST_ROUTES = ["/train/start", "/train/stop", "/input"]


@pytest.mark.parametrize("url", GET_ROUTES)
def test_read_only_routes_refuse_post(fast_client, url):
    response = fast_client.post(url, json={})
    assert response.status_code == 405
    assert "GET" in response.headers["Allow"]


@pytest.mark.parametrize("url", POST_ROUTES)
@pytest.mark.parametrize("method", ["get", "put", "delete"])
def test_control_routes_refuse_other_methods(fast_client, url, method):
    response = getattr(fast_client, method)(url)
    assert response.status_code == 405
    assert "POST" in response.headers["Allow"]


def test_unknown_route_returns_404(fast_client):
    assert fast_client.get("/no-such-page").status_code == 404


@pytest.mark.parametrize("url", ["/stream", "/train/stream", "/play/stream?session={session}"])
def test_sse_endpoints_disable_caching_and_proxy_buffering(fast_client, url):
    response = fast_client.get(url.format(session=start_play(fast_client)))
    try:
        assert response.status_code == 200
        assert response.mimetype == "text/event-stream"
        assert response.headers["Cache-Control"] == "no-cache"
        assert response.headers["X-Accel-Buffering"] == "no"
    finally:
        response.close()


@pytest.mark.parametrize(
    ("method", "url", "body"),
    [
        ("get", "/stream?difficulty=impossible", None),
        ("get", "/play?opponent=nobody", None),
        ("post", "/train/start", {"episodes": 0}),
        ("post", "/input", {"session": "x"}),
    ],
)
def test_bad_requests_answer_with_a_json_error(fast_client, method, url, body):
    response = getattr(fast_client, method)(url, json=body)
    assert response.status_code == 400
    assert response.mimetype == "application/json"
    assert isinstance(response.get_json()["error"], str)


def test_json_with_a_charset_is_accepted(fast_client):
    session_id = start_play(fast_client)
    body = {"session": session_id, "action": "up"}
    assert post_input(fast_client, body, "application/json; charset=utf-8").status_code == 204
    response = fast_client.post(
        "/train/stop", data="{}", content_type="application/json; charset=utf-8"
    )
    assert response.status_code == 200


def test_sse_frames_sends_nothing_when_dead_from_the_start():
    class CountingSource:
        steps = 0

        def step(self):
            self.steps += 1

        def frame(self):
            raise AssertionError("no frame should be read")

    def fail_sleep(_):
        raise AssertionError("a dead stream must not sleep")

    source = CountingSource()
    assert list(sse_frames(source, 30, sleep=fail_sleep, alive=lambda: False)) == []
    assert source.steps == 0
