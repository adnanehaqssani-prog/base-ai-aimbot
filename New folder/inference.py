"""YOLOv12 inference module with TensorRT engine support.

Runs Ultralytics YOLO on a BGR frame and returns person (class 0)
detections with bounding boxes, centers, and confidences. Automatically
loads a TensorRT .engine file when present, falling back to the .pt model.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from ultralytics import YOLO


class YOLOInference:
    """YOLOv12 wrapper filtered to class 0 (person).

    Automatically prefers a TensorRT .engine file (e.g. model.engine) over the
    PyTorch .pt model when one exists alongside the configured model path.
    """

    def __init__(self, model_path: str = "yolov12.pt", conf: float = 0.45) -> None:
        self.model_path = model_path
        self.conf = conf
        self._using_engine = False
        self.model = self._load_model()

    def _resolve_model_path(self) -> str:
        """Return the .engine path if it exists, otherwise the original .pt path."""
        path = Path(self.model_path)
        engine_path = path.with_suffix(".engine")
        if engine_path.exists():
            return str(engine_path)
        return str(path)

    def _load_model(self) -> YOLO:
        """Load the YOLO model, preferring TensorRT when available."""
        resolved = self._resolve_model_path()
        self._using_engine = resolved.endswith(".engine")
        try:
            model = YOLO(resolved)
        except Exception:
            # If TensorRT loading fails (e.g. missing runtime), fall back to .pt.
            if self._using_engine:
                self._using_engine = False
                model = YOLO(self.model_path)
            else:
                raise
        return model

    def set_confidence(self, conf: float) -> None:
        """Update the detection confidence threshold."""
        self.conf = conf

    @property
    def using_engine(self) -> bool:
        """Return True if a TensorRT engine is currently loaded."""
        return self._using_engine

    def infer(self, frame: np.ndarray) -> list[dict]:
        """Run inference on *frame* and return a list of person detections.

        Each detection dict contains:
            - center: (cx, cy) float tuple
            - box: (x1, y1, x2, y2) float tuple
            - confidence: float

        Handles both PyTorch and TensorRT output formats gracefully.
        """
        try:
            results = self.model(
                frame,
                conf=self.conf,
                classes=[0],
                verbose=False,
            )[0]
        except Exception:
            # On inference failure (e.g. engine runtime issue), return empty.
            return []

        detections: list[dict] = []
        boxes = getattr(results, "boxes", None)
        if boxes is None:
            return detections

        try:
            box_list = boxes
        except TypeError:
            return detections

        if box_list is None:
            return detections

        for box in box_list:
            try:
                xyxy = box.xyxy[0]
                x1, y1, x2, y2 = map(float, xyxy.tolist())
            except (AttributeError, IndexError, TypeError, ValueError):
                continue

            cx = (x1 + x2) * 0.5
            cy = (y1 + y2) * 0.5

            # Confidence may be on box.conf or box.score depending on export type.
            conf_val = 0.0
            try:
                conf_tensor = getattr(box, "conf", None)
                if conf_tensor is not None:
                    conf_val = float(conf_tensor[0])
            except (IndexError, TypeError, ValueError, AttributeError):
                try:
                    conf_val = float(getattr(box, "score", 0.0))
                except (TypeError, ValueError, AttributeError):
                    conf_val = 0.0

            detections.append({
                "center": (cx, cy),
                "box": (x1, y1, x2, y2),
                "confidence": conf_val,
            })

        return detections
