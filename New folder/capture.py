"""Screen capture module using MSS.

Grabs a square region of interest (ROI) from the center of the primary
monitor and returns it as a BGR NumPy array for OpenCV.
"""

from __future__ import annotations

import cv2
import mss
import numpy as np


class ScreenCapture:
    """Captures a square ROI from the center of the primary monitor."""

    def __init__(self, roi_size: int = 640) -> None:
        self.roi_size = roi_size
        self._sct = mss.mss()
        self._region: dict[str, int] = {}
        self._update_region()

    def _update_region(self) -> None:
        """Compute the centered capture region on the primary monitor."""
        monitors = self._sct.monitors
        monitor = monitors[1] if len(monitors) > 1 else monitors[0]
        sw, sh = monitor["width"], monitor["height"]
        size = self.roi_size
        left = max(0, (sw - size) // 2)
        top = max(0, (sh - size) // 2)
        self._region = {
            "left": left,
            "top": top,
            "width": size,
            "height": size,
        }

    def set_roi_size(self, size: int) -> None:
        """Resize the capture ROI and recompute the capture region."""
        self.roi_size = size
        self._update_region()

    def grab(self) -> np.ndarray:
        """Capture one frame and return it in BGR format."""
        raw = np.array(self._sct.grab(self._region))
        return cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)

    def center(self) -> tuple[int, int]:
        """Return the (x, y) center of the ROI in pixel coordinates."""
        half = self.roi_size // 2
        return half, half

    def region(self) -> dict[str, int]:
        """Return the current mss capture region dict."""
        return dict(self._region)
