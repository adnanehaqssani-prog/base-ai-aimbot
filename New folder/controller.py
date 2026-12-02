"""RP2350A serial controller module with Bezier curve movement.

Sends relative movement commands to an RP2350A microcontroller (Raspberry Pi Pico)
over a UART serial connection using a 4-byte packet protocol. Implements organic,
human-like Bezier curve interpolation between target coordinates to bypass
software-level input detection.
"""

from __future__ import annotations

import math
import serial

# ---------------------------------------------------------------------------
# Serial configuration
# ---------------------------------------------------------------------------
COM_PORT = "COM14"
BAUD_RATE = 115200

# Packet header
HEADER = 0xAA

# Bezier curve settings
BEZIER_FRAMES = 12  # Number of intermediate frames (10-15)
CURVE_OFFSET_RATIO = 0.30  # Control point offset magnitude relative to distance


def clamp_s8(value: float) -> int:
    """Clamp *value* to the signed 8-bit range [-127, 127]."""
    return max(-127, min(127, int(value)))


def build_mouse_packet(dx: int, dy: int) -> bytes:
    """Build a 4-byte movement packet.

    Byte 0: Header (0xAA)
    Byte 1: X Delta (signed 8-bit, clamped [-127, 127])
    Byte 2: Y Delta (signed 8-bit, clamped [-127, 127])
    Byte 3: Checksum (XOR of Byte 1 and Byte 2)
    """
    byte_dx = clamp_s8(dx) & 0xFF
    byte_dy = clamp_s8(dy) & 0xFF
    checksum = byte_dx ^ byte_dy
    return bytes([HEADER, byte_dx, byte_dy, checksum])


def send_mouse_movement(serial_port: serial.Serial, dx: int, dy: int) -> None:
    """Package X/Y deltas into a 4-byte packet and write to the serial port."""
    packet = build_mouse_packet(dx, dy)
    serial_port.write(packet)


def _quadratic_bezier(t: float, p0: tuple[float, float],
                      p1: tuple[float, float],
                      p2: tuple[float, float]) -> tuple[float, float]:
    """Evaluate a quadratic Bezier curve at parameter *t* in [0, 1].

    B(t) = (1-t)^2 * P0 + 2(1-t)t * P1 + t^2 * P2
    """
    omt = 1.0 - t
    x = omt * omt * p0[0] + 2.0 * omt * t * p1[0] + t * t * p2[0]
    y = omt * omt * p0[1] + 2.0 * omt * t * p1[1] + t * t * p2[1]
    return x, y


def _control_point(start: tuple[float, float],
                   end: tuple[float, float]) -> tuple[float, float]:
    """Compute the Bezier control point.

    The control point sits at the midpoint of start->end, offset perpendicular
    to the line by CURVE_OFFSET_RATIO * distance, creating an organic arc.
    """
    mid_x = (start[0] + end[0]) / 2.0
    mid_y = (start[1] + end[1]) / 2.0

    dx_line = end[0] - start[0]
    dy_line = end[1] - start[1]
    distance = math.hypot(dx_line, dy_line)

    if distance == 0:
        return (mid_x, mid_y)

    # Unit perpendicular vector (-dy, dx)
    perp_x = -dy_line / distance
    perp_y = dx_line / distance

    offset = CURVE_OFFSET_RATIO * distance
    return (mid_x + perp_x * offset, mid_y + perp_y * offset)


class RP2350Controller:
    """Serial interface to an RP2350A microcontroller with Bezier buffering."""

    def __init__(self, port: str = COM_PORT, baudrate: int = BAUD_RATE) -> None:
        self.port = port
        self.baudrate = baudrate
        self.serial: serial.Serial | None = None
        # Conceptual cursor position tracked locally (ROI-relative pixels).
        self._current_pos: tuple[float, float] = (0.0, 0.0)
        # Buffered bezier deltas waiting to be sent.
        self._bezier_deltas: list[tuple[int, int]] = []
        self._bezier_index = 0
        self._connect()

    def _connect(self) -> None:
        """Open the serial port using serial.Serial(COM_PORT, BAUD_RATE)."""
        try:
            self.serial = serial.Serial(self.port, self.baudrate, timeout=0.1)
        except (serial.SerialException, OSError):
            self.serial = None

    # ------------------------------------------------------------------ #
    # Target buffering & Bezier path generation
    # ------------------------------------------------------------------ #
    def set_target(self, target_x: float, target_y: float) -> None:
        """Receive a new target coordinate and generate a Bezier curve path.

        Aborts any in-progress curve and starts a fresh 3-point quadratic
        Bezier from the current conceptual position to the target. The
        intermediate deltas are buffered and dispatched one per ``advance()``
        call over BEZIER_FRAMES frames.
        """
        start = self._current_pos
        end = (float(target_x), float(target_y))

        # If target equals current position, nothing to do.
        if start == end:
            self._bezier_deltas = []
            self._bezier_index = 0
            return

        control = _control_point(start, end)

        # Evaluate the curve at BEZIER_FRAMES + 1 points (including start).
        points: list[tuple[float, float]] = []
        for i in range(BEZIER_FRAMES + 1):
            t = i / BEZIER_FRAMES
            points.append(_quadratic_bezier(t, start, control, end))

        # Convert absolute curve points into per-frame deltas.
        deltas: list[tuple[int, int]] = []
        prev_x, prev_y = start
        for pt in points[1:]:  # skip the start point (no movement yet)
            dx = pt[0] - prev_x
            dy = pt[1] - prev_y
            deltas.append((clamp_s8(dx), clamp_s8(dy)))
            prev_x, prev_y = pt

        self._bezier_deltas = deltas
        self._bezier_index = 0

    def advance(self) -> bool:
        """Send the next buffered bezier delta over UART.

        Returns True if more frames remain in the current curve, False when
        the curve is complete or no curve is active.
        """
        if self._bezier_index >= len(self._bezier_deltas):
            return False

        dx, dy = self._bezier_deltas[self._bezier_index]
        self._bezier_index += 1

        # Update conceptual cursor position.
        self._current_pos = (
            self._current_pos[0] + dx,
            self._current_pos[1] + dy,
        )

        self._send_immediate(dx, dy)
        return True

    def is_moving(self) -> bool:
        """Return True if a bezier curve is still being executed."""
        return self._bezier_index < len(self._bezier_deltas)

    def reset(self) -> None:
        """Clear the bezier buffer and reset the conceptual position."""
        self._bezier_deltas = []
        self._bezier_index = 0
        self._current_pos = (0.0, 0.0)

    # ------------------------------------------------------------------ #
    # Immediate (unbuffered) send
    # ------------------------------------------------------------------ #
    def _send_immediate(self, dx: int, dy: int) -> None:
        """Write a single clamped movement packet to the serial port."""
        if self.serial is None or not self.serial.is_open:
            return
        send_mouse_movement(self.serial, dx, dy)

    def send_move(self, dx: int, dy: int) -> None:
        """Send an immediate relative move command (bypasses bezier buffer)."""
        self._send_immediate(dx, dy)

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    def set_port(self, port: str, baudrate: int | None = None) -> None:
        """Reconnect on a different serial port / baudrate."""
        self.close()
        self.port = port
        if baudrate is not None:
            self.baudrate = baudrate
        self._connect()

    def close(self) -> None:
        """Close the serial connection gracefully."""
        if self.serial is not None and self.serial.is_open:
            self.serial.close()

    @property
    def is_connected(self) -> bool:
        return self.serial is not None and self.serial.is_open


# Graceful shutdown pattern:
# controller = RP2350Controller()
# try:
#     controller.set_target(tx, ty)
#     while controller.is_moving():
#         controller.advance()
# finally:
#     controller.close()
