"""HTTP routes for the viewer and the training dashboard.

``/stream`` is a Server-Sent Events endpoint. Each client gets its own :class:`Match`, so
viewers never share game state; only the read-only Q-table snapshot is shared. The generator
yields one ``data: {json}`` event per frame and sleeps between frames. When the client goes
away, the WSGI server closes the generator, which raises ``GeneratorExit`` at the ``yield``
and ends it cleanly.

The ``/train/*`` routes control the app's :class:`TrainingManager`. They never touch training
state directly: they send commands (start, stop) and read copies (:meth:`snapshot`), and
``/train/stream`` holds the manager's lock only inside ``snapshot()``, never while it sleeps.

``/play`` gives each page load its own :class:`PlaySession` from the app's
:class:`PlayRegistry`. ``/play/stream`` advances it with the same :func:`sse_frames` loop as
``/stream`` (the session takes its own lock inside ``step()`` and ``frame()``), and
``POST /input`` changes the human's held action from another request thread.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Protocol

from flask import Blueprint, Response, current_app, jsonify, render_template, request

from pong_rl import __version__
from pong_rl.bot import DIFFICULTIES
from pong_rl.manager import TrainingManager, TrainingParams
from pong_rl.match import Match, Policy, load_policy
from pong_rl.play import HUMAN_ACTIONS, OPPONENTS, PlayRegistry

bp = Blueprint("main", __name__)
logger = logging.getLogger(__name__)

DEFAULT_DIFFICULTY = "medium"
TICKS_PER_FRAME = 2  # 30 FPS x 2 ticks = 60 engine ticks per second
MAX_SEED = 2**32 - 1
MANAGER_KEY = "training_manager"  # where create_app keeps the app's TrainingManager
PLAY_KEY = "play_registry"  # where create_app keeps the app's PlayRegistry
DEFAULT_OPPONENT = "bot"
INPUT_KEYS = {"session", "action"}
TRAIN_DEFAULTS = {"episodes": 3000, "difficulty": DEFAULT_DIFFICULTY, "seed": 0}
SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


@bp.get("/")
def index() -> Response:
    """The home page, with where the agent comes from and the training status.

    It only reads: the manager's policy and a history-free snapshot, and the Q-table file in
    the same order as :func:`_current_policy`, so the page names the agent new games will use.
    The status is fixed when the page renders, so it is sent with ``no-store``: going back to
    the page renders it again instead of showing a stale cached copy.
    """
    manager = _manager()
    qtable_path = current_app.config["QTABLE_PATH"]
    if manager.policy() is not None:
        agent_source = "dashboard"
    elif load_policy(qtable_path).trained:
        agent_source = "file"
    else:
        agent_source = "none"
    page = render_template(
        "index.html",
        version=__version__,
        agent_source=agent_source,
        qtable_name=Path(qtable_path).name if qtable_path is not None else None,
        training=_control_snapshot(manager),
    )
    return Response(page, mimetype="text/html", headers={"Cache-Control": "no-store"})


@bp.get("/watch")
def watch() -> str:
    return render_template(
        "watch.html", difficulties=sorted(DIFFICULTIES), default_difficulty=DEFAULT_DIFFICULTY
    )


def _bad_request(message: str) -> tuple[Response, int]:
    return jsonify(error=message), 400


@bp.get("/stream")
def stream() -> Response | tuple[Response, int]:
    difficulty = request.args.get("difficulty", DEFAULT_DIFFICULTY)
    if difficulty not in DIFFICULTIES:
        return _bad_request(f"difficulty must be one of {sorted(DIFFICULTIES)}")
    seed = _parse_seed(request.args.get("seed", "0"))
    if seed is None:
        return _bad_request(f"seed must be an integer in 0..{MAX_SEED}")

    match = Match(_current_policy(), difficulty, seed=seed)
    frames = sse_frames(match, current_app.config["STREAM_FPS"])
    return Response(frames, mimetype="text/event-stream", headers=SSE_HEADERS)


def _parse_seed(text: str) -> int | None:
    """The seed in a query string, or ``None`` unless it is a plain integer in 0..MAX_SEED."""
    # isdecimal() rejects signs, spaces and non-ASCII digits that int() would accept. The
    # length check comes first: int() refuses strings over 4300 digits with a ValueError.
    is_digits = text.isascii() and text.isdecimal()
    if not is_digits or len(text) > len(str(MAX_SEED)) or int(text) > MAX_SEED:
        return None
    return int(text)


def _manager() -> TrainingManager:
    return current_app.extensions[MANAGER_KEY]


def _current_policy() -> Policy:
    """The policy of the last dashboard run, or else the Q-table file (read on every call)."""
    return _manager().policy() or load_policy(current_app.config["QTABLE_PATH"])


class FrameSource(Protocol):
    """Anything :func:`sse_frames` can stream: a :class:`Match` or a :class:`PlaySession`."""

    def step(self) -> None: ...

    def frame(self) -> dict[str, Any]: ...


def sse_frames(
    match: FrameSource,
    fps: float,
    ticks_per_frame: int = TICKS_PER_FRAME,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    alive: Callable[[], bool] = lambda: True,
) -> Iterator[str]:
    """Yield the match as SSE events at ``fps``, advancing ``ticks_per_frame`` ticks each.

    Frames are scheduled on a fixed deadline, so the rate does not drift with the time spent
    simulating. If the generator falls behind (a slow client), it waits one interval from now
    instead of sending a burst to catch up.

    ``alive()`` is checked before every frame and again right after each ``yield``, before
    the match is stepped: the generator may have waited on the client at the ``yield`` for a
    long time, and a stream that is no longer alive must not advance the match even once.
    """
    interval = 1.0 / fps
    sent = 0
    deadline = clock()
    try:
        while alive():
            sent += 1  # counted when handed over: a disconnect raises at the yield
            yield f"data: {json.dumps(match.frame(), separators=(',', ':'))}\n\n"
            if not alive():
                break
            for _ in range(ticks_per_frame):
                match.step()
            deadline += interval
            delay = deadline - clock()
            if delay > 0:
                sleep(delay)
            else:
                deadline = clock()
    finally:
        logger.info("stream ended after %d frames", sent)


# --- training dashboard ------------------------------------------------------------------


@bp.get("/dashboard")
def dashboard() -> str:
    return render_template(
        "dashboard.html",
        difficulties=sorted(DIFFICULTIES),
        defaults=TRAIN_DEFAULTS,
        max_episodes=current_app.config["TRAIN_MAX_EPISODES"],
        max_seed=MAX_SEED,
    )


def _int_in(value: object, low: int, high: int) -> bool:
    """True for an int (not a bool) in ``low..high``."""
    return not isinstance(value, bool) and isinstance(value, int) and low <= value <= high


def _control_snapshot(manager: TrainingManager) -> dict:
    """The snapshot without its history: the control endpoints answer with the status only,
    and the history (up to MAX_HISTORY points) comes from /train/status or /train/stream."""
    snapshot = manager.snapshot()
    del snapshot["history"]
    return snapshot


def _parse_training_params(body: object) -> TrainingParams | str:
    """Validate a /train/start body; return the params or an error message."""
    if body is None:
        body = {}
    if not isinstance(body, dict):
        return "the body must be a JSON object"
    unknown = sorted(set(body) - set(TRAIN_DEFAULTS))
    if unknown:
        return f"unknown keys: {unknown}; allowed: {sorted(TRAIN_DEFAULTS)}"
    values = {**TRAIN_DEFAULTS, **body}
    max_episodes = current_app.config["TRAIN_MAX_EPISODES"]
    if not _int_in(values["episodes"], 1, max_episodes):
        return f"episodes must be an integer in 1..{max_episodes}"
    # The str check comes first: a list or dict is unhashable and would raise on `in`.
    if not isinstance(values["difficulty"], str) or values["difficulty"] not in DIFFICULTIES:
        return f"difficulty must be one of {sorted(DIFFICULTIES)}"
    if not _int_in(values["seed"], 0, MAX_SEED):
        return f"seed must be an integer in 0..{MAX_SEED}"
    return TrainingParams(**values)


def _not_json() -> tuple[Response, int] | None:
    """A 415 response unless the request says its body is JSON.

    This is the CSRF guard for the POST endpoints. A cross-origin page can send a "simple"
    POST (``text/plain`` or a form) without asking first, so any site open in the browser
    could start or stop training, or steer a play session's paddle, on localhost. A JSON
    content type makes the request non-simple: the browser sends a CORS preflight first, and
    this app answers it without CORS headers, so the browser never sends the POST itself.
    """
    if request.is_json:
        return None
    return jsonify(error="the request must have Content-Type: application/json"), 415


@bp.post("/train/start")
def train_start() -> tuple[Response, int]:
    if (refused := _not_json()) is not None:
        return refused
    # An empty body means "all defaults"; anything else must parse as JSON. Its size is
    # bounded by MAX_CONTENT_LENGTH (413 beyond it).
    if request.get_data():
        body = request.get_json(silent=True)
        if body is None:
            return _bad_request("the body must be valid JSON")
    else:
        body = None
    params = _parse_training_params(body)
    if isinstance(params, str):
        return _bad_request(params)
    manager = _manager()
    if not manager.start(params):
        # The snapshot's own "error" (about a failed run) is None while a run is active.
        snapshot = {**_control_snapshot(manager), "error": "a training run is already active"}
        return jsonify(snapshot), 409
    return jsonify(_control_snapshot(manager)), 202


@bp.post("/train/stop")
def train_stop() -> Response | tuple[Response, int]:
    if (refused := _not_json()) is not None:
        return refused
    manager = _manager()
    stopping = manager.stop()
    return jsonify(stopping=stopping, **_control_snapshot(manager))


@bp.get("/train/status")
def train_status() -> Response:
    return jsonify(_manager().snapshot())


@bp.get("/train/stream")
def train_stream() -> Response:
    metrics = sse_metrics(_manager(), current_app.config["TRAIN_STREAM_INTERVAL"])
    return Response(metrics, mimetype="text/event-stream", headers=SSE_HEADERS)


def sse_metrics(
    manager: TrainingManager,
    interval: float,
    sleep: Callable[[float], None] = time.sleep,
) -> Iterator[str]:
    """Yield the manager's metrics as SSE events, checking for news every ``interval`` s.

    The first event carries the whole snapshot with ``"reset": true``. Later events carry only
    the points that are new since the last one (``"reset": false``), and a new run sends the
    whole history again with ``"reset": true``, so a client clears its chart. When nothing
    changed, a ``: ping`` comment is sent instead: it keeps proxies from timing out and lets the
    server notice a closed tab, since a disconnect only surfaces at a ``yield``.

    The manager's lock is held only inside :meth:`TrainingManager.snapshot`, never while this
    generator sleeps or waits on the client.
    """
    last: dict | None = None
    try:
        while True:
            if last is None:
                snapshot, reset = manager.snapshot(), True
            else:
                snapshot = manager.snapshot(since=last["episode"])
                reset = snapshot["run"] != last["run"]
                if reset:  # a new run started: its points restart at episode 1
                    snapshot = manager.snapshot()
            changed = reset or snapshot["history"] or snapshot["status"] != last["status"]
            if changed:
                points = snapshot.pop("history")
                event = {**snapshot, "points": points, "reset": reset}
                yield f"data: {json.dumps(event, separators=(',', ':'))}\n\n"
                last = snapshot
            else:
                yield ": ping\n\n"
            sleep(interval)
    finally:
        logger.info("training stream ended")


# --- human play --------------------------------------------------------------------------


def _play_registry() -> PlayRegistry:
    return current_app.extensions[PLAY_KEY]


def _not_found(message: str) -> tuple[Response, int]:
    return jsonify(error=message), 404


@bp.get("/play")
def play() -> Response | tuple[Response, int]:
    """Start a new play session and serve the page that plays it.

    Every load is a new game under a new session id; the previous one expires on its own.
    """
    opponent = request.args.get("opponent", DEFAULT_OPPONENT)
    if opponent not in OPPONENTS:
        return _bad_request(f"opponent must be one of {list(OPPONENTS)}")
    difficulty = request.args.get("difficulty", DEFAULT_DIFFICULTY)
    if difficulty not in DIFFICULTIES:
        return _bad_request(f"difficulty must be one of {sorted(DIFFICULTIES)}")
    seed = _parse_seed(request.args.get("seed", "0"))
    if seed is None:
        return _bad_request(f"seed must be an integer in 0..{MAX_SEED}")

    session = _play_registry().create(opponent, difficulty, _current_policy(), seed)
    if session is None:
        return jsonify(error="too many play sessions; try again in a minute"), 503
    page = render_template(
        "play.html",
        session=session,
        opponents=OPPONENTS,
        difficulties=sorted(DIFFICULTIES),
        seed=seed,
    )
    # The page embeds a one-off session id: a cached copy would point at an expired game.
    return Response(page, mimetype="text/html", headers={"Cache-Control": "no-store"})


@bp.get("/play/stream")
def play_stream() -> Response | tuple[Response, int]:
    registry = _play_registry()  # looked up now: the generator runs after the request context
    session = registry.get(request.args.get("session", ""))
    if session is None:
        return _not_found("unknown or expired play session")
    stream_id = session.attach_stream()

    def alive() -> bool:
        # Ends the stream when a newer one took over, or when the session expired while this
        # stream was stuck on a stalled client (POST /input could no longer reach it).
        return session.is_current_stream(stream_id) and registry.get(session.session_id) is session

    frames = sse_frames(session, current_app.config["STREAM_FPS"], alive=alive)
    return Response(frames, mimetype="text/event-stream", headers=SSE_HEADERS)


@bp.post("/input")
def play_input() -> Response | tuple[Response, int]:
    """Set the human's held action: ``{"session": id, "action": "up"|"down"|"stay"}``."""
    if (refused := _not_json()) is not None:
        return refused
    body = request.get_json(silent=True)
    if not isinstance(body, dict) or set(body) != INPUT_KEYS:
        return _bad_request(f"the body must be a JSON object with the keys {sorted(INPUT_KEYS)}")
    session_id, action = body["session"], body["action"]
    if not isinstance(session_id, str):
        return _bad_request("session must be a string")
    # The str check comes first: a list or dict is unhashable and would raise on `in`.
    if not isinstance(action, str) or action not in HUMAN_ACTIONS:
        return _bad_request(f"action must be one of {sorted(HUMAN_ACTIONS)}")
    session = _play_registry().get(session_id)
    if session is None:
        return _not_found("unknown or expired play session")
    session.set_action(action)
    return Response(status=204)
