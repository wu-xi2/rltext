#!/usr/bin/env python3
"""Face recognition HTTP server with MCU serial bridge.

Usage::

    # Mock mode (serial output to stdout, useful for development)
    python server_main.py --db faces.json --mock

    # With real serial hardware
    python server_main.py --db faces.json --port COM3 --baudrate 115200

    # Custom host / port
    python server_main.py --db faces.json --mock --host 0.0.0.0 --port 8080
"""

from __future__ import annotations

import argparse
import logging
import sys

from server.app import create_app

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("server")


def main(argv: list[str] | None = None) -> int:
    # When run from VS Code with no arguments, default to mock mode
    if argv is None and len(sys.argv) == 1:
        argv = ["--db", "faces.json", "--mock"]

    parser = argparse.ArgumentParser(
        description="Face Recognition Server with MCU bridge",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--db", default=None, help="Path to faces.json")
    parser.add_argument("--threshold", type=float, default=0.93,
                        help="Face match threshold (default: 0.93)")
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default=None,
                        help="Compute device (default: auto)")

    # Serial
    parser.add_argument("--port", default=None,
                        help="Serial port for MCU (COM3, /dev/ttyUSB0, …)")
    parser.add_argument("--baudrate", type=int, default=115200,
                        help="Serial baud rate (default: 115200)")
    parser.add_argument("--mock", action="store_true",
                        help="Mock serial — print commands to stdout")

    # HTTP
    parser.add_argument("--host", default="127.0.0.1",
                        help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--http-port", type=int, default=5000,
                        help="HTTP port (default: 5000)")
    parser.add_argument("--debug", action="store_true",
                        help="Enable Flask debug mode")

    args = parser.parse_args(argv)

    # Validate: --mock or --port must be provided
    if not args.mock and not args.port:
        parser.error("Either --mock or --port is required")

    app = create_app(
        db_path=args.db,
        serial_port=args.port,
        serial_baudrate=args.baudrate,
        serial_mock=args.mock,
        threshold=args.threshold,
        device=args.device,
    )

    print(f"\n  Server:   http://{args.host}:{args.http_port}")
    print(f"  Status:   http://{args.host}:{args.http_port}/status")
    print(f"  Stream:   http://{args.host}:{args.http_port}/stream")
    print(f"  Serial:   {'MOCK (stdout)' if args.mock else f'{args.port} @ {args.baudrate} baud'}")
    print()

    app.run(host=args.host, port=args.http_port, debug=args.debug, threaded=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
