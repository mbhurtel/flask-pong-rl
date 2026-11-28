import math

import pytest

from pong_rl.agent import DEFAULT_BINS, AgentConfig, discretize


def _state(x=0.5, y=0.5, vx=-0.3, vy=0.2, paddle=0.5):
    return (x, y, vx, vy, paddle)


def test_discretize_lower_edge_is_first_bin():
    assert discretize(_state(x=0.0, y=0.0, paddle=0.0)) == (0, 0, 0, 2, 0)


def test_discretize_upper_edge_is_last_bin():
    assert discretize(_state(x=1.0, y=1.0, paddle=1.0)) == (11, 11, 0, 2, 11)


def test_discretize_interior_boundary():
    assert discretize(_state(x=0.25))[0] == 3
    assert discretize(_state(x=0.2499))[0] == 2


def test_discretize_clips_out_of_range():
    assert discretize(_state(x=-0.02, y=1.03))[:2] == (0, 11)


def test_discretize_velocity_signs():
    assert discretize(_state(vx=-0.1))[2] == 0
    assert discretize(_state(vx=0.1))[2] == 1
    assert [discretize(_state(vy=v))[3] for v in (-0.1, 0.0, 0.1)] == [0, 1, 2]


def test_discretize_uses_custom_bins():
    assert discretize(_state(x=1.0, y=0.5, paddle=0.5), (4, 6, 2, 3, 2)) == (3, 3, 0, 2, 1)


def test_discretize_returns_python_ints():
    assert all(type(i) is int for i in discretize(_state()))


def test_default_config_has_about_10k_states():
    assert AgentConfig().bins == DEFAULT_BINS
    assert math.prod(DEFAULT_BINS) == 10_368


@pytest.mark.parametrize(
    "kwargs",
    [
        {"bins": (12, 12, 2, 3)},
        {"bins": (0, 12, 2, 3, 12)},
        {"bins": (12, 12, 3, 3, 12)},
        {"bins": (12, 12, 2, 2, 12)},
        {"alpha": 0.0},
        {"alpha": 1.5},
        {"gamma": -0.1},
        {"gamma": 1.1},
        {"epsilon_start": 0.1, "epsilon_end": 0.2},
        {"epsilon_start": 1.5},
        {"epsilon_end": -0.1},
        {"epsilon_decay": 0.0},
        {"epsilon_decay": 1.1},
    ],
)
def test_config_rejects_invalid(kwargs):
    with pytest.raises(ValueError):
        AgentConfig(**kwargs)
