lunar.py
"""Real-time screen-capture YOLO object-detection + telemetry pipeline.

Captures a square ROI from the centre of the screen with mss, runs Ultralytics
YOLO inference for class 0 (person), picks the detection closest to the ROI
centre that lies within fov_radius, and moves the Windows mouse toward it with
win32api while the right mouse button is held.

Run:
    python lunar.py                # run the pipeline
    python lunar.py setup          # print tunable values

Requirements: torch torchvision ultralytics opencv-python mss numpy pywin32 keyboard
"""
from __future__ import annotations

import argparse
import math
import sys
import time

import cv2
import mss
import numpy as np
import win32api
import win32con
from ultralytics import YOLO

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
CONFIG = {
    "model_path": "yolov12.pt",
    "confidence_threshold": 0.45,
    "roi_size": 640,
    "fov_radius": 150,
    "smoothness": 0.5,
    # safety clamps
    "max_step": 40,
    "deadband": 2.0,
    # panic / exit key
    "stop_key": "q",
}


def load_model(model_path: str) -> YOLO:
    """Load the YOLO model once; reloading per frame destroys throughput."""
    model = YOLO(model_path)
    model.fuse()
    # warm-up call so the first real frame is not slow
    _ = model.predict(np.zeros((CONFIG["roi_size"], CONFIG["roi_size"], 3), dtype=np.uint8),
                      imgsz=CONFIG["roi_size"], conf=CONFIG["confidence_threshold"],
                      classes=[0], verbose=False, device="cpu")
    return model


def grab_roi(sct: mss.mss, roi_size: int) -> np.ndarray:
    """Grab a square ROI centred on the primary monitor, returned as BGR."""
    mon = sct.monitors[1]
    left = max(0, mon["left"] + (mon["width"] - roi_size) // 2)
    top = max(0, mon["top"] + (mon["height"] - roi_size) // 2)
    region = {"left": left, "top": top, "width": roi_size, "height": roi_size}
    grab = sct.grab(region)                       # BGRA
    frame = np.asarray(grab)                      # (h, w, 4)
    frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    return frame


def select_target(boxes, cx: float, cy: float, fov_radius: float):
    """Pick the nearest valid detection centre inside the FOV.

    Returns (tx, ty) or None when nothing passes the gate.
    """
    best = None
    for box in boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        tx, ty = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        dist = math.hypot(tx - cx, ty - cy)
        if dist <= fov_radius and (best is None or dist < best[0]):
            best = (dist, tx, ty)
    return None if best is None else (best[1], best[2])


def move_toward(tx: float, ty: float, cx: float, cy: float, smoothness: float,
                max_step: int, deadband: float) -> None:
    """Send a clamped relative mouse move toward the target."""
    error_x = tx - cx
    error_y = ty - cy
    dx = int(error_x * smoothness)
    dy = int(error_y * smoothness)
    dx = max(-max_step, min(max_step, dx))
    dy = max(-max_step, min(max_step, dy))
    if abs(error_x) < deadband:
        dx = 0
    if abs(error_y) < deadband:
        dy = 0
    if dx or dy:
        win32api.mouse_event(win32con.MOUSEEVENTF_MOVE, dx, dy, 0, 0)


def right_button_held() -> bool:
    """True while the right mouse button is down.

    The `keyboard` package is keyboard-oriented and cannot report mouse
    buttons, so use Win32 key state instead.
    """
    return bool(win32api.GetAsyncKeyState(win32con.VK_RBUTTON) & 0x8000)


def draw_overlay(frame: np.ndarray, cx: float, cy: float, fov_radius: float,
                 target, boxes, fps: float) -> None:
    """Draw FOV circle, boxes, selected target, and FPS."""
    cv2.circle(frame, (int(cx), int(cy)), int(fov_radius), (0, 255, 0), 2)
    cv2.circle(frame, (int(cx), int(cy)), 4, (0, 255, 0), -1)

    roi_size = CONFIG["roi_size"]
    for box in boxes:
        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    if target is not None:
        tx, ty = target
        cv2.circle(frame, (int(tx), int(ty)), 8, (0, 0, 255), -1)
        cv2.putText(frame, "TARGET", (int(tx) + 10, int(ty) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)


def run_pipeline(model: YOLO) -> None:
    sct = mss.mss()
    roi_size = CONFIG["roi_size"]
    cx = cy = roi_size / 2.0
    fps = 0.0

    print("[lunar] pipeline running. Press 'q' to stop.")
    print("[lunar] hold RIGHT MOUSE BUTTON to move; release to stop.")
    print("[lunar] config:", CONFIG)

    try:
        while True:
            start = time.perf_counter()

            if cv2.waitKey(1) & 0xFF == ord(CONFIG["stop_key"]):
                break

            frame = grab_roi(sct, roi_size)

            results = model.predict(
                frame,
                imgsz=roi_size,
                conf=CONFIG["confidence_threshold"],
                classes=[0],          # person only, filtered at the model
                verbose=False,
                device="cpu",
            )
            boxes = results[0].boxes if results and results[0].boxes else []

            target = select_target(boxes, cx, cy, CONFIG["fov_radius"])

            if right_button_held() and target is not None:
                move_toward(target[0], target[1], cx, cy,
                            CONFIG["smoothness"], CONFIG["max_step"],
                            CONFIG["deadband"])

            draw_overlay(frame, cx, cy, CONFIG["fov_radius"], target, boxes, fps)
            cv2.imshow("lunar - YOLO telemetry", frame)

            frame_ms = (time.perf_counter() - start) * 1000.0
            fps = 0.9 * fps + 0.1 * (1000.0 / max(frame_ms, 1e-6))

    finally:
        cv2.destroyAllWindows()
        print(f"[lunar] stopped. avg FPS ~{fps:.1f}")


def cmd_setup() -> None:
    """Print tunable values so the user can adjust smoothness/confidence."""
    print("lunar.py setup - tunable values:")
    print(f"  model_path           = {CONFIG['model_path']!r}")
    print(f"  confidence_threshold = {CONFIG['confidence_threshold']}")
    print(f"  roi_size             = {CONFIG['roi_size']}")
    print(f"  fov_radius           = {CONFIG['fov_radius']}")
    print(f"  smoothness           = {CONFIG['smoothness']}")
    print("Edit CONFIG in lunar.py to change these, then re-run.")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="lunar real-time YOLO telemetry")
    parser.add_argument("command", nargs="?", help="run 'setup' to print tunables")
    args = parser.parse_args(argv)

    if args.command == "setup":
        cmd_setup()
        return 0

    try:
        model = load_model(CONFIG["model_path"])
    except Exception as exc:  # noqa: BLE001
        print(f"[lunar] failed to load model {CONFIG['model_path']!r}: {exc}")
        print("[lunar] the bundled weight 'yolov12.pt' may not exist; fall back to a known weight")
        print("[lunar] such as yolo11n.pt or yolov8n.pt and update CONFIG['model_path'].")
        return 1

    run_pipeline(model)
    return 0


if __name__ == "__main__":
    sys.exit(main())
