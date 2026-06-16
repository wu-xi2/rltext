"""Serial (UART) bridge for communicating with a microcontroller.

Supports real hardware via ``pyserial`` and a *mock* mode that prints to
stdout — useful for development / debugging without a physical MCU.

Usage::

    from server.serial_bridge import SerialBridge

    bridge = SerialBridge(port="COM3", baudrate=115200)
    with bridge:
        bridge.send(b"IDENTIFIED:an\\n")

    # Mock mode (no hardware):
    bridge = SerialBridge.mock()
    with bridge:
        bridge.send(b"NOFACE\\n")   # prints to stdout
"""

from __future__ import annotations

import logging
import sys
import time
from typing import Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Base
# ---------------------------------------------------------------------------

class SerialBridge:
    """Manages a serial connection to a microcontroller."""

    def __init__(
        self,
        port: Optional[str] = None,
        baudrate: int = 115200,
        timeout: float = 0.1,
        mock: bool = False,
    ):
        """Initialise the bridge.

        Args:
            port: Serial device path (e.g. ``COM3`` on Windows,
                  ``/dev/ttyUSB0`` on Linux).  Required unless ``mock=True``.
            baudrate: Baud rate (must match MCU firmware).
            timeout: Read timeout in seconds.
            mock: When True, commands are printed to stdout instead of being
                  sent over serial.
        """
        self._port = port
        self._baudrate = baudrate
        self._timeout = timeout
        self._mock = mock
        self._serial = None

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def mock(cls) -> "SerialBridge":
        """Create a mock bridge that prints to stdout."""
        return cls(mock=True)

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self) -> "SerialBridge":
        self.open()
        return self

    def __exit__(self, *args) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Open / close
    # ------------------------------------------------------------------

    def open(self) -> None:
        """Open the serial connection."""
        if self._mock:
            logger.info("Serial bridge in MOCK mode — output goes to stdout")
            return

        if self._port is None:
            raise ValueError("Serial port not specified (use port=… or mock=True)")

        try:
            import serial
        except ImportError:
            raise ImportError(
                "pyserial is required for hardware serial. "
                "Install with: pip install pyserial"
            )

        self._serial = serial.Serial(
            port=self._port,
            baudrate=self._baudrate,
            timeout=self._timeout,
        )
        # Give the MCU a moment to reset after DTR toggle
        time.sleep(0.1)
        logger.info("Serial connected: %s @ %d baud", self._port, self._baudrate)

    def close(self) -> None:
        """Close the serial connection."""
        if self._serial and self._serial.is_open:
            self._serial.close()
            logger.info("Serial disconnected")

    @property
    def is_open(self) -> bool:
        """Whether the connection is currently open."""
        if self._mock:
            return True
        return self._serial is not None and self._serial.is_open

    # ------------------------------------------------------------------
    # Send
    # ------------------------------------------------------------------

    def send(self, data: bytes) -> None:
        """Send raw bytes to the MCU.

        Args:
            data: Bytes to transmit.
        """
        if self._mock:
            text = data.decode("utf-8", errors="replace").rstrip()
            print(f"[MOCK → MCU] {text}", file=sys.stderr)
            return

        if self._serial is None or not self._serial.is_open:
            logger.warning("Serial not open — dropping command")
            return

        try:
            self._serial.write(data)
        except Exception as exc:
            logger.error("Serial write failed: %s", exc)

    def send_command(self, command: str) -> None:
        """Send a text command (encoded as UTF-8).

        Args:
            command: Text command string.
        """
        self.send(command.encode("utf-8"))

    def send_lines(self, lines: list[str]) -> None:
        """Send multiple command lines, each terminated with ``\\n``."""
        for line in lines:
            self.send((line + "\n").encode("utf-8"))
