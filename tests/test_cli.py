import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from flask import Flask

from pong_rl import __version__
from pong_rl.agent import QAgent
from pong_rl.cli import main


@pytest.fixture
def run_calls(monkeypatch):
    calls = []
    monkeypatch.setattr(Flask, "run", lambda self, **kwargs: calls.append(kwargs))
    return calls


@pytest.fixture
def served_apps(monkeypatch):
    apps = []
    monkeypatch.setattr(Flask, "run", lambda self, **kwargs: apps.append(self))
    return apps


def run_train(tmp_path, *extra, name="run"):
    out, log = tmp_path / name / "qtable.npz", tmp_path / name / "train.jsonl"
    argv = ["train", "--episodes", "20", "--out", str(out), "--log", str(log), *extra]
    assert main(argv) == 0
    return out, log


def test_train_writes_loadable_q_table_and_jsonl(tmp_path, capsys):
    out, log = run_train(tmp_path, "--eval-episodes", "5", "--log-every", "10")
    agent = QAgent.load(out)
    assert np.count_nonzero(agent.q) > 0

    lines = log.read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines]
    assert [r["episode"] for r in records] == list(range(1, 21))
    fields = {"episode", "total_reward", "rally", "outcome", "epsilon", "win_rate"}
    assert set(records[0]) == fields
    assert agent.epsilon < records[-1]["epsilon"]  # decayed after the last episode

    printed = capsys.readouterr().out
    assert "episode 10/20" in printed and "episode 20/20" in printed
    assert "saved the Q-table" in printed
    assert "greedy evaluation over 5 episodes" in printed


def test_train_same_seed_gives_identical_files(tmp_path):
    out_a, log_a = run_train(tmp_path, "--seed", "7", "--eval-episodes", "0", name="a")
    out_b, log_b = run_train(tmp_path, "--seed", "7", "--eval-episodes", "0", name="b")
    assert log_a.read_bytes() == log_b.read_bytes()
    assert np.array_equal(QAgent.load(out_a).q, QAgent.load(out_b).q)


def test_train_different_seed_gives_different_log(tmp_path):
    _, log_a = run_train(tmp_path, "--seed", "1", "--eval-episodes", "0", name="a")
    _, log_b = run_train(tmp_path, "--seed", "2", "--eval-episodes", "0", name="b")
    assert log_a.read_bytes() != log_b.read_bytes()


def test_train_without_log_writes_only_the_q_table(tmp_path, capsys):
    out = tmp_path / "qtable.npz"
    argv = ["train", "--episodes", "5", "--out", str(out), "--eval-episodes", "0"]
    assert main(argv) == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["qtable.npz"]
    assert "episode logs" not in capsys.readouterr().out


@pytest.mark.parametrize(
    "extra",
    [
        ["--episodes", "0"],
        ["--episodes", "abc"],
        ["--seed", "-1"],
        ["--difficulty", "impossible"],
        ["--log-every", "-1"],
        ["--eval-episodes", "-1"],
        ["--out", "{tmp}/a_dir"],
        ["--log", "{tmp}/a_dir"],
    ],
)
def test_train_rejects_bad_arguments(extra, tmp_path):
    (tmp_path / "a_dir").mkdir()
    with pytest.raises(SystemExit) as excinfo:
        main(["train", "--out", str(tmp_path / "q.npz"), *(a.format(tmp=tmp_path) for a in extra)])
    assert excinfo.value.code == 2
    assert not (tmp_path / "q.npz").exists()


def test_serve_defaults(run_calls):
    assert main(["serve"]) == 0
    assert run_calls == [{"host": "127.0.0.1", "port": 5000, "debug": False, "threaded": True}]


def test_serve_points_to_the_viewer_and_the_dashboard(run_calls, capsys):
    assert main(["serve"]) == 0
    out = capsys.readouterr().out
    assert "/watch" in out
    assert "/dashboard" in out


def test_serve_custom_host_and_port(run_calls):
    assert main(["serve", "--host", "0.0.0.0", "--port", "8080"]) == 0
    assert run_calls == [{"host": "0.0.0.0", "port": 8080, "debug": False, "threaded": True}]


def test_serve_defaults_to_the_train_output(served_apps, capsys, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["serve"]) == 0
    (app,) = served_apps
    assert app.config["QTABLE_PATH"] == Path("qtable.npz")
    assert "untrained agent" in capsys.readouterr().out


def test_serve_with_a_qtable(served_apps, capsys, tmp_path):
    path = tmp_path / "hard.npz"
    QAgent(seed=0).save(path)
    assert main(["serve", "--qtable", str(path)]) == 0
    (app,) = served_apps
    assert app.config["QTABLE_PATH"] == path
    assert f"plays with the Q-table at {path}" in capsys.readouterr().out
    response = app.test_client().get("/stream")
    assert b'"agent":"trained"' in next(iter(response.response))
    response.close()


def test_serve_rejects_a_directory_as_qtable(tmp_path, run_calls):
    with pytest.raises(SystemExit) as excinfo:
        main(["serve", "--qtable", str(tmp_path)])
    assert excinfo.value.code == 2
    assert run_calls == []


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
        [sys.executable, "-m", "pong_rl.cli", "train", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "--episodes" in result.stdout
