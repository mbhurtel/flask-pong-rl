"""Command-line entry point: ``pong-rl train`` and ``pong-rl serve``."""

import argparse
import ipaddress
import re

from pong_rl import __version__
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


def cmd_train(args: argparse.Namespace) -> int:
    print("pong-rl train: not implemented yet")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    app = create_app()
    # debug stays off: the Werkzeug debugger allows remote code execution.
    app.run(host=args.host, port=args.port, debug=False, threaded=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pong-rl", description="Train and watch a Q-learning pong agent."
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="train the agent (not implemented yet)")
    train.set_defaults(func=cmd_train)

    serve = subparsers.add_parser("serve", help="run the Flask viewer")
    serve.add_argument(
        "--host", type=_host, default="127.0.0.1", help="interface to bind (default: %(default)s)"
    )
    serve.add_argument(
        "--port", type=_port, default=5000, help="port to bind (default: %(default)s)"
    )
    serve.set_defaults(func=cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
