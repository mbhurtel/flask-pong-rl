import pong_rl


def test_version_is_semver_string():
    parts = pong_rl.__version__.split(".")
    assert len(parts) == 3
    assert all(part.isdigit() for part in parts)
