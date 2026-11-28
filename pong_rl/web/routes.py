"""HTTP routes for the viewer."""

from flask import Blueprint, render_template

from pong_rl import __version__

bp = Blueprint("main", __name__)


@bp.get("/")
def index() -> str:
    return render_template("index.html", version=__version__)
