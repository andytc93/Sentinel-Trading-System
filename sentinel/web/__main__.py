"""Run the read-only dashboard: ``python -m sentinel.web``.

Binds ``127.0.0.1:8010`` by default. The host and port are overridable with
``SENTINEL_WEB_HOST`` / ``SENTINEL_WEB_PORT`` (and ``--host``/``--port``), but
there is deliberately **no** switch that turns the dashboard into anything other
than a reader: this process can only issue ``SELECT``s.
"""

from __future__ import annotations

import argparse
import os
import sys

from .app import DEFAULT_HOST, DEFAULT_PORT, create_app


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m sentinel.web",
        description="Sentinel read-only paper-trading dashboard (no trading controls).",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("SENTINEL_WEB_HOST", DEFAULT_HOST),
        help=f"bind address (default: {DEFAULT_HOST}; local-only on purpose)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("SENTINEL_WEB_PORT", DEFAULT_PORT)),
        help=f"port (default: {DEFAULT_PORT}; avoids 8080/8090/3000/5678/5432)",
    )
    parser.add_argument("--log-level", default=os.environ.get("SENTINEL_WEB_LOG_LEVEL", "info"))
    parser.add_argument(
        "--reload",
        action="store_true",
        help="developer convenience only; not used in the Docker image",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    import uvicorn

    app = create_app()
    print(
        f"sentinel dashboard (READ-ONLY, paper trading only) on http://{args.host}:{args.port}",
        file=sys.stderr,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level, reload=False)
    return 0


if __name__ == "__main__":  # pragma: no cover - process entry point
    raise SystemExit(main())
