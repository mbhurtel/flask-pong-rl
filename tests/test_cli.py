import subprocess
import sys

import pytest
from flask import Flask

from pong_rl import __version__
from pong_rl.cli import main


@pytest.fixture
def run_calls(monkeypatch):
    calls = []
    monkeypatch.setattr(Flask, "run", lambda self, **kwargs: calls.append(kwargs))
    return calls


def test_train_prints_placeholder(capsys):
    assert main(["train"]) == 0
    assert "not implemented yet" in capsys.readouterr().out


def test_serve_defaults(run_calls):
    assert main(["serve"]) == 0
    assert run_calls == [{"host": "127.0.0.1", "port": 5000, "debug": False, "threaded": True}]


def test_serve_custom_host_and_port(run_calls):
    assert main(["serve", "--host", "0.0.0.0", "--port", "8080"]) == 0
    assert run_calls == [{"host": "0.0.0.0", "port": 8080, "debug": False, "threaded": True}]


@pytest.mark.parametrize("port", ["0", "65536", "abc"])
def test_serve_rejects_invalid_port(port, run_calls):
    with pytest.raises(SystemExit) as excinfo:
        main(["serve", "--port", port])
    assert excinfo.value.code == 2
    assert run_calls == []


@pytest.mark.parametrize("host", ["127.0.0.1", "0.0.0.0", "::1", "localhost", "my-box.local"])
def test_serve_accepts_valid_host(host, run_calls):
    assert main(["serve", "--host", host]) == 0
    assert run_calls[0]["host"] == host


@pytest.mark.parametrize("host", ["", "bad host", "-box", "box-", "a..b", "999.1.1.1", "a" * 64])
def test_serve_rejects_invalid_host(host, run_calls):
    with pytest.raises(SystemExit) as excinfo:
        main(["serve", "--host", host])
    assert excinfo.value.code == 2
    assert run_calls == []


def test_no_subcommand_is_usage_error():
    with pytest.raises(SystemExit) as excinfo:
        main([])
    assert excinfo.value.code == 2


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])
    assert excinfo.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_module_entry_point():
    result = subprocess.run(
        [sys.executable, "-m", "pong_rl.cli", "train"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "not implemented yet" in result.stdout
