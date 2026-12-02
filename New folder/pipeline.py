"""Pipeline worker thread: capture -> infer -> select target -> act -> display.

Runs the real-time vision loop on a background QThread and emits Qt signals
for the UI to consume. Implements Silent Aim: a target must remain locked
within the FOV for silent_delay before movement is triggered, with a
silent_cooldown between movement initiations to simulate human reaction time.
Movement output uses the RP2350 Bezier-buffered serial controller.
"""

from __future__ import annotations

import math
import time

import cv2
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal as Signal
from PyQt6.QtGui import QImage
import win32api
import win32con

from capture import ScreenCapture
from controller import RP2350Controller
from inference import YOLOInference


class PipelineConfig:
    """Configuration for the vision pipeline."""

    def __init__(self) -> None:
        self.model_path = "yolov12.pt"
        self.confidence_threshold = 0.45
        self.roi_size = 640
        self.fov_radius = 150.0
        self.smoothness = 0.5
        self.serial_port = "COM3"
        self.serial_baudrate = 115200
        # Silent Aim / human-reaction gating
        self.silent_delay = 0.050      # seconds target must be locked before moving
        self.silent_cooldown = 0.100   # seconds between movement initiations


class PipelineWorker(QThread):
    """Background worker that executes the vision pipeline loop."""

    frame_ready = Signal(QImage)
    status_updated = Signal(str)
    error_occurred = Signal(str)

    def __init__(self, config: PipelineConfig) -> None:
        super().__init__()
        self.config = config
        self._running = False
        self._capture: ScreenCapture | None = None
        self._inference: YOLOInference | None = None
        self._controller: RP2350Controller | None = None
        # Silent Aim state
        self._target_lock_start: float | None = None
        self._last_move_time: float = 0.0

    def start_pipeline(self) -> None:
        """Initialise components and begin the capture loop."""
        self._running = True
        if not self.isRunning():
            self.start()

    def stop(self) -> None:
        """Stop the loop and release resources."""
        self._running = False
        self.wait(2000)
        if self._controller is not None:
            self._controller.close()

    def update_config(self, **kwargs) -> None:
        """Update runtime configuration values."""
        for key, value in kwargs.items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)
        if self._capture is not None and "roi_size" in kwargs:
            self._capture.set_roi_size(self.config.roi_size)
        if self._inference is not None and "confidence_threshold" in kwargs:
            self._inference.set_confidence(self.config.confidence_threshold)
        if self._controller is not None and "serial_port" in kwargs:
            self._controller.set_port(self.config.serial_port,
                                      self.config.serial_baudrate)

    def run(self) -> None:
        try:
            self._capture = ScreenCapture(self.config.roi_size)
            self._inference = YOLOInference(
                self.config.model_path,
                self.config.confidence_threshold,
            )
            self._controller = RP2350Controller(
                self.config.serial_port,
                self.config.serial_baudrate,
            )
        except Exception as exc:  # noqa: BLE001
            self.error_occurred.emit(str(exc))
            return

        cx = cy = self.config.roi_size // 2
        prev_time = time.perf_counter()
        fps = 0.0

        # Silent Aim state (re-initialised per run)
        self._target_lock_start = None
        self._last_move_time = 0.0

        while self._running:
            now = time.perf_counter()

            if self._capture is None or self._inference is None:
                break

            # 1. Capture
            frame = self._capture.grab()

            # 2. Inference (person class only)
            detections = self._inference.infer(frame)

            # 3. Target selection: closest person inside the FOV radius
            best = None
            for det in detections:
                bx, by = det["center"]
                dist = math.hypot(bx - cx, by - cy)
                if dist <= self.config.fov_radius:
                    if best is None or dist < best[0]:
                        best = (dist, bx, by, det)

            # 4. Silent Aim gating + Bezier-buffered movement
            controller = self._controller
            rmb_held = bool(win32api.GetAsyncKeyState(win32con.VK_RBUTTON) & 0x8000)

            if controller is not None and rmb_held and best is not None:
                _, bx, by, _ = best
                if self._target_lock_start is None:
                    self._target_lock_start = now

                lock_duration = now - self._target_lock_start
                cooldown_elapsed = (
                    now - self._last_move_time
                ) >= self.config.silent_cooldown

                if (
                    lock_duration >= self.config.silent_delay
                    and cooldown_elapsed
                    and not controller.is_moving()
                ):
                    # Start a Bezier curve toward the target
                    controller.set_target(bx, by)
                    self._last_move_time = now
                    self._target_lock_start = None
            else:
                # RMB released or no target: reset the lock timer
                self._target_lock_start = None

            # Advance any active Bezier curve one frame
            if controller is not None:
                controller.advance()

            # 5. Visual feedback
            annotated = self._draw(
                frame, detections, best, cx, cy, self.config.fov_radius, fps
            )

            # 6. Emit frame to UI (BGR -> RGB888 QImage)
            rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb.shape
            bytes_per_line = ch * w
            q_image = QImage(
                rgb.copy().data,
                w,
                h,
                bytes_per_line,
                QImage.Format.Format_RGB888,
            )
            self.frame_ready.emit(q_image)

            # 7. FPS bookkeeping
            curr = time.perf_counter()
            dt = curr - prev_time
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt)
            prev_time = curr

            self.status_updated.emit(
                f"FPS: {fps:.1f}  Targets: {len(detections)}  "
                f"RMB: {'ON' if rmb_held else 'off'}"
            )

    @staticmethod
    def _draw(
        frame: np.ndarray,
        detections: list[dict],
        best: tuple | None,
        cx: int,
        cy: int,
        fov_radius: float,
        fps: float,
    ) -> np.ndarray:
        annotated = frame.copy()

        # FOV circle at ROI center (green)
        cv2.circle(
            annotated,
            (cx, cy),
            int(fov_radius),
            (0, 255, 0),
            2,
        )

        # Bounding boxes: closest target red, others yellow
        for det in detections:
            bx, by = det["center"]
            x1, y1, x2, y2 = det["box"]
            is_best = best is not None and det is best[3]
            color = (0, 0, 255) if is_best else (0, 255, 255)
            cv2.rectangle(
                annotated,
                (int(x1), int(y1)),
                (int(x2), int(y2)),
                color,
                2,
            )
            cv2.circle(annotated, (int(bx), int(by)), 4, color, -1)

        # FPS overlay
        cv2.putText(
            annotated,
            f"FPS: {fps:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )
        return annotated
