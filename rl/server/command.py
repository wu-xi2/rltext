"""Map face recognition results to MCU command strings.

Commands (configurable):

    IDENTIFIED:<name>       known person detected, <name> is the identity
    UNKNOWN                 face detected but not in database
    NOFACE                  no face in frame
    MULTI:<n>               <n> faces detected (when >1)

::

    from server.command import CommandBuilder
    cb = CommandBuilder(prefix="CMD:", suffix="\\n")
    cmd = cb.build(result)   # → "CMD:IDENTIFIED:an\\n"
"""

from __future__ import annotations

from typing import List, Optional

from face_recognition import FaceResult, FrameResult


class CommandBuilder:
    """Convert FrameResult to a list of MCU command strings."""

    def __init__(
        self,
        prefix: str = "",
        suffix: str = "\n",
        encoding: str = "utf-8",
    ):
        """Configure command format.

        Args:
            prefix: Prepended to every command (e.g. a protocol header).
            suffix: Appended to every command (e.g. ``\\n`` or ``\\r\\n``).
            encoding: Text encoding for serial transmission.
        """
        self.prefix = prefix
        self.suffix = suffix
        self.encoding = encoding

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build(self, result: FrameResult) -> List[str]:
        """Generate commands for a single-frame recognition result.

        Args:
            result: Pipeline output for one frame.

        Returns:
            List of command strings (one per face, or ``["NOFACE"]``).
        """
        if not result.faces:
            return [self._wrap("NOFACE")]

        commands: List[str] = []
        for face in result.faces:
            if face.identity:
                commands.append(self._wrap(f"IDENTIFIED:{face.identity}"))
            else:
                commands.append(self._wrap("UNKNOWN"))

        # Summarise when multiple faces
        if len(commands) > 1:
            commands.insert(0, self._wrap(f"MULTI:{len(commands)}"))

        return commands

    def build_bytes(self, result: FrameResult) -> bytes:
        """Same as :meth:`build` but returns encoded bytes for serial write."""
        return self._encode("\n".join(self.build(result)))

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _wrap(self, payload: str) -> str:
        return f"{self.prefix}{payload}{self.suffix}"

    def _encode(self, text: str) -> bytes:
        return text.encode(self.encoding)
