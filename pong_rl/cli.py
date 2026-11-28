"""Command-line entry point: ``pong-rl train`` and ``pong-rl serve``."""

import argparse
import ipaddress
import json
import re
from dataclasses import asdict
from pathlib import Path

from pong_rl import __version__
from pong_rl.agent import QAgent
from pong_rl.bot import DIFFICULTIES
from pong_rl.env import PongEnv
from pong_rl.training import EpisodeLog, derive_seeds, evaluate, train
from pong_rl.web import create_app

_HOSTNAME_LABEL = re.compile(r"^(?!-)[A-Za-z0-9-]{1,63}(?<!-)$")


def _host(value: str) -> str:
    """Argparse type for an IP address or an RFC 1123 hostname (no DNS lookup)."""
    try:
        ipaddress.ip_address(value)
        return value
    except ValueError:
        pass
    labels = value.split(".")
    is_hostname = (
        0 < len(value) <= 253
        and all(_HOSTNAME_LABEL.match(label) for label in labels)
        and not all(label.isdigit() for label in labels)  # e.g. 999.1.1.1
    )
    if not is_hostname:
        raise argparse.ArgumentTypeError(f"invalid host: {value!r}")
    return value


def _port(value: str) -> int:
    """Argparse type for a TCP port in 1..65535."""
    try:
        port = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid port: {value!r}") from None
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError(f"port must be in 1..65535, got {port}")
    return port


def _int_at_least(minimum: int):
    """Argparse type for an int that is at least ``minimum``."""

    def parse(value: str) -> int:
        try:
            number = int(value)
        except ValueError:
            raise argparse.ArgumentTypeError(f"invalid int: {value!r}") from None
        if number < minimum:
            raise argparse.ArgumentTypeError(f"must be at least {minimum}, got {number}")
        return number

    return parse


def _file_path(value: str) -> Path:
    """Argparse type for a file path; an existing directory is rejected up front."""
    path = Path(value)
    if path.is_dir():
        raise argparse.ArgumentTypeError(f"is a directory: {value!r}")
    return path


def cmd_train(args: argparse.Namespace) -> int:
    env_seed, agent_seed = derive_seeds(args.seed)
    env = PongEnv(bot_difficulty=args.difficulty, seed=env_seed)
    agent = QAgent(seed=agent_seed)
    # Create the output folders up front so a long run never fails at the very end.
    args.out.parent.mkdir(parents=True, exist_ok=True)
    print(f"training {args.episodes} episodes against the {args.difficulty} bot (seed {args.seed})")

    if args.log is None:
        logs = train(env, agent, args.episodes, args.log_every)
    else:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        # Stream one JSON object per episode, so a stopped run still leaves its log behind.
        with args.log.open("w", encoding="utf-8", newline="\n") as log_file:

            def write_log(log: EpisodeLog) -> None:
                log_file.write(json.dumps(asdict(log)) + "\n")

            logs = train(env, agent, args.episodes, args.log_every, callback=write_log)

    agent.save(args.out)
    print(f"saved the Q-table to {args.out} (final win rate {logs[-1].win_rate:.1%})")
    if args.log is not None:
        print(f"wrote {len(logs)} episode logs to {args.log}")

    if args.eval_episodes:
        result = evaluate(env, agent, args.eval_episodes)
        print(
            f"greedy evaluation over {result['episodes']} episodes: "
            f"win {result['win_rate']:.1%}  loss {result['loss_rate']:.1%}  "
            f"timeout {result['timeout_rate']:.1%}  avg rally {result['avg_rally']:.2f}"
        )
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    app = create_app({"QTABLE_PATH": args.qtable})
    if args.qtable.is_file():
        print(f"the viewer plays with the Q-table at {args.qtable}")
    else:
        # Each /stream request looks again, so a table trained later is picked up.
        print(
            f"no Q-table at {args.qtable}: the viewer uses an untrained agent until one is saved "
            "there (pong-rl train)"
        )
    print("watch the agent at /watch, train it from the browser at /dashboard")
    # threaded=True gives each stream and request its own thread. This is Flask's development
    # server: fine for a local demo, not for production. debug stays off: the Werkzeug
    # debugger allows remote code execution.
    app.run(host=args.host, port=args.port, debug=False, threaded=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pong-rl", description="Train and watch a Q-learning pong agent."
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="train the agent headless")
    train_parser.add_argument(
        "--episodes",
        type=_int_at_least(1),
        default=3000,
        help="training episodes (default: %(default)s)",
    )
    train_parser.add_argument(
        "--seed",
        type=_int_at_least(0),
        default=0,
        help="seeds the game, the bot and the agent (default: %(default)s)",
    )
    train_parser.add_argument(
        "--difficulty",
        choices=sorted(DIFFICULTIES),
        default="medium",
        help="bot difficulty (default: %(default)s)",
    )
    train_parser.add_argument(
        "--out",
        type=_file_path,
        default=Path("qtable.npz"),
        help="where to save the Q-table (default: %(default)s)",
    )
    train_parser.add_argument(
        "--log", type=_file_path, default=None, help="also write one JSON line per episode here"
    )
    train_parser.add_argument(
        "--log-every",
        type=_int_at_least(0),
        default=100,
        help="print a progress line every N episodes, 0 for none (default: %(default)s)",
    )
    train_parser.add_argument(
        "--eval-episodes",
        type=_int_at_least(0),
        default=100,
        help="greedy evaluation episodes after training, 0 to skip (default: %(default)s)",
    )
    train_parser.set_defaults(func=cmd_train)

    serve = subparsers.add_parser("serve", help="run the Flask viewer")
    serve.add_argument(
        "--host", type=_host, default="127.0.0.1", help="interface to bind (default: %(default)s)"
    )
    serve.add_argument(
        "--port", type=_port, default=5000, help="port to bind (default: %(default)s)"
    )
    serve.add_argument(
        "--qtable",
        type=_file_path,
        default=Path("qtable.npz"),
        help="Q-table the viewer's agent plays with (default: %(default)s, the file train writes)",
    )
    serve.set_defaults(func=cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
