import threading

import numpy as np
import pytest

from pong_rl.agent import N_ACTIONS, AgentConfig
from pong_rl.engine import GameConfig
from pong_rl.match import Policy
from pong_rl.play import PlayRegistry, PlaySession


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def trained_policy(prefer: int = 1) -> Policy:
    """A 'trained' policy that always prefers action index ``prefer``."""
    config = AgentConfig()
    q = np.zeros((*config.bins, N_ACTIONS))
    q[..., prefer] = 1.0
    return Policy(q, config, trained=True)


def make_session(opponent="bot", policy=None, seed=0, clock=None):
    return PlaySession(
        "id",
        opponent,
        "medium",
        policy or Policy.untrained(),
        seed=seed,
        clock=clock or FakeClock(),
    )


# --- PlaySession -------------------------------------------------------------------------


def test_frame_has_what_the_renderer_needs():
    frame = make_session().frame()
    assert {"tick", "ball", "paddles", "score", "rally", "field"} <= set(frame)
    assert frame["field"]["width"] == GameConfig().width
    assert frame["opponent"] == "bot"
    assert frame["difficulty"] == "medium"


@pytest.mark.parametrize(("action", "sign"), [("up", -1), ("down", 1), ("stay", 0)])
def test_held_action_moves_the_left_paddle(action, sign):
    session = make_session()
    start = session.frame()["paddles"]["left"]
    session.set_action(action)
    for _ in range(5):
        session.step()
    moved = session.frame()["paddles"]["left"] - start
    assert np.sign(moved) == sign
    if sign:
        assert abs(moved) == 5 * GameConfig().paddle_speed


def test_action_stays_until_changed():
    session = make_session()
    session.set_action("down")
    session.step()
    after_one = session.frame()["paddles"]["left"]
    session.step()
    assert session.frame()["paddles"]["left"] > after_one
    session.set_action("stay")
    held = session.frame()["paddles"]["left"]
    session.step()
    assert session.frame()["paddles"]["left"] == held


@pytest.mark.parametrize("action", ["UP", "jump", "", None, 1])
def test_set_action_rejects_unknown_actions(action):
    with pytest.raises(ValueError, match="action"):
        make_session().set_action(action)


def test_rejects_unknown_opponent_and_difficulty():
    with pytest.raises(ValueError, match="opponent"):
        make_session(opponent="human")
    with pytest.raises(ValueError, match="difficulty"):
        PlaySession("id", "bot", "impossible", Policy.untrained())


def test_agent_with_untrained_policy_falls_back_to_the_bot():
    session = make_session(opponent="agent")
    assert session.requested == "agent"
    assert session.fallback is True
    assert session.opponent == "bot"
    assert session.frame()["opponent"] == "bot"


def test_trained_agent_plays_the_right_paddle():
    # Index 0 is "up": the agent always moves up, so the right paddle climbs.
    session = make_session(opponent="agent", policy=trained_policy(prefer=0))
    assert session.fallback is False
    start = session.frame()
    for _ in range(5):
        session.step()
    frame = session.frame()
    assert frame["opponent"] == "agent"
    assert frame["difficulty"] is None
    assert frame["paddles"]["right"] < start["paddles"]["right"]


def test_same_seed_gives_the_same_game():
    def run(seed):
        session = make_session(seed=seed)
        for _ in range(300):
            session.step()
        return session.frame()

    assert run(3) == run(3)
    assert run(3) != run(4)


def test_frames_are_copies():
    session = make_session()
    frame = session.frame()
    frame["paddles"]["left"] = -1
    assert session.frame()["paddles"]["left"] != -1


def test_newest_stream_wins():
    session = make_session()
    first = session.attach_stream()
    assert session.is_current_stream(first)
    second = session.attach_stream()
    assert session.is_current_stream(second)
    assert not session.is_current_stream(first)


def test_input_frames_and_streams_count_as_activity():
    clock = FakeClock()
    session = make_session(clock=clock)
    clock.now = 10
    assert session.idle_for(clock.now) == 10
    session.set_action("up")
    assert session.idle_for(clock.now) == 0
    clock.now = 20
    session.frame()
    assert session.idle_for(clock.now) == 0
    clock.now = 30
    session.attach_stream()
    assert session.idle_for(clock.now) == 0


def test_concurrent_input_and_steps_do_not_corrupt_the_game():
    session = make_session()
    errors = []

    def press():
        try:
            for i in range(2000):
                session.set_action(("up", "down", "stay")[i % 3])
        except Exception as error:  # pragma: no cover - only on a failure
            errors.append(error)

    thread = threading.Thread(target=press)
    thread.start()
    for _ in range(2000):
        session.step()
    thread.join()
    assert errors == []
    half = GameConfig().paddle_height / 2
    assert half <= session.frame()["paddles"]["left"] <= GameConfig().height - half


# --- PlayRegistry ------------------------------------------------------------------------


def test_registry_creates_and_finds_sessions():
    registry = PlayRegistry()
    session = registry.create("bot", "easy", Policy.untrained(), seed=1)
    assert registry.get(session.session_id) is session
    assert registry.get("nope") is None
    assert len(registry) == 1


def test_session_ids_are_random_and_unique():
    registry = PlayRegistry()
    ids = {registry.create("bot", "easy", Policy.untrained()).session_id for _ in range(20)}
    assert len(ids) == 20
    assert all(len(session_id) >= 16 for session_id in ids)


def test_registry_retries_a_repeated_id():
    ids = iter(["a", "a", "b"])
    registry = PlayRegistry(new_id=lambda: next(ids))
    first = registry.create("bot", "easy", Policy.untrained())
    second = registry.create("bot", "easy", Policy.untrained())
    assert (first.session_id, second.session_id) == ("a", "b")


def test_idle_sessions_expire():
    clock = FakeClock()
    registry = PlayRegistry(idle_timeout=60, clock=clock)
    idle = registry.create("bot", "easy", Policy.untrained())
    active = registry.create("bot", "easy", Policy.untrained())
    clock.now = 50
    active.set_action("up")
    clock.now = 60
    assert registry.get(idle.session_id) is idle  # exactly at the timeout: still alive
    clock.now = 61
    assert registry.get(idle.session_id) is None
    assert registry.get(active.session_id) is active
    clock.now = 111
    assert registry.purge() == 1
    assert len(registry) == 0


def test_registry_caps_the_number_of_sessions():
    clock = FakeClock()
    registry = PlayRegistry(idle_timeout=10, max_sessions=2, clock=clock)
    assert registry.create("bot", "easy", Policy.untrained()) is not None
    assert registry.create("bot", "easy", Policy.untrained()) is not None
    assert registry.create("bot", "easy", Policy.untrained()) is None
    clock.now = 11  # both expire, which frees room
    assert registry.create("bot", "easy", Policy.untrained()) is not None
    assert len(registry) == 1


@pytest.mark.parametrize(
    ("kwargs", "match"), [({"idle_timeout": 0}, "idle"), ({"max_sessions": 0}, "max")]
)
def test_registry_rejects_bad_limits(kwargs, match):
    with pytest.raises(ValueError, match=match):
        PlayRegistry(**kwargs)
