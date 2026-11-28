"""HTTP routes for the viewer.

``/stream`` is a Server-Sent Events endpoint. Each client gets its own :class:`Match`, so
viewers never share game state; only the read-only Q-table snapshot is shared. The generator
yields one ``data: {json}`` event per frame and sleeps between frames. When the client goes
away, the WSGI server closes the generator, which raises ``GeneratorExit`` at the ``yield``
and ends it cleanly.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Iterator

from flask import Blueprint, Response, current_app, jsonify, render_template, request

from pong_rl import __version__
from pong_rl.bot import DIFFICULTIES
from pong_rl.match import Match, load_policy

bp = Blueprint("main", __name__)
logger = logging.getLogger(__name__)

DEFAULT_DIFFICULTY = "medium"
TICKS_PER_FRAME = 2  # 30 FPS x 2 ticks = 60 engine ticks per second
MAX_SEED = 2**32 - 1


@bp.get("/")
def index() -> str:
    return render_template("index.html", version=__version__)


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
    seed_text = request.args.get("seed", "0")
    # isdecimal() rejects signs, spaces and non-ASCII digits that int() would accept. The
    # length check comes first: int() refuses strings over 4300 digits with a ValueError.
    is_digits = seed_text.isascii() and seed_text.isdecimal()
    if not is_digits or len(seed_text) > len(str(MAX_SEED)) or int(seed_text) > MAX_SEED:
        return _bad_request(f"seed must be an integer in 0..{MAX_SEED}")

    policy = load_policy(current_app.config["QTABLE_PATH"])
    match = Match(policy, difficulty, seed=int(seed_text))
    frames = sse_frames(match, current_app.config["STREAM_FPS"])
    return Response(
        frames,
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def sse_frames(
    match: Match,
    fps: float,
    ticks_per_frame: int = TICKS_PER_FRAME,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> Iterator[str]:
    """Yield the match as SSE events at ``fps``, advancing ``ticks_per_frame`` ticks each.

    Frames are scheduled on a fixed deadline, so the rate does not drift with the time spent
    simulating. If the generator falls behind (a slow client), it waits one interval from now
    instead of sending a burst to catch up.
    """
    interval = 1.0 / fps
    sent = 0
    deadline = clock()
    try:
        while True:
            sent += 1  # counted when handed over: a disconnect raises at the yield
            yield f"data: {json.dumps(match.frame(), separators=(',', ':'))}\n\n"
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
