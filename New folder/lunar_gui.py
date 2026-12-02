"""Lunar Vision - PyQt6 desktop application.

A modern dark-themed UI for the real-time YOLO object detection and
telemetry pipeline. Displays a live video feed of the ROI with bounding
boxes and FOV circle, with sliders for Confidence Threshold, FOV Size,
and Smoothness. Movement is sent to an RP2350 serial controller when the
right mouse button is held. Supports Silent Aim and Game Profiles.
"""

from __future__ import annotations

import json
import os
import sys

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from controller import RP2350Controller
from inference import YOLOInference
from pipeline import PipelineConfig, PipelineWorker


PROFILES_FILE = "game_profiles.json"

DEFAULT_PROFILES = {
    "Fortnite": {
        "model_path": "yolov12n_fortnite.pt",
        "fov_size": 640,
        "confidence_threshold": 0.45,
    },
    "Blood Strike": {
        "model_path": "yolov12n_bloodstrike.pt",
        "fov_size": 640,
        "confidence_threshold": 0.50,
    },
    "Universal": {
        "model_path": "yolov12.pt",
        "fov_size": 640,
        "confidence_threshold": 0.45,
    },
}

DARK_STYLESHEET = """
QMainWindow {
    background-color: #121212;
}
QWidget {
    background-color: #121212;
    color: #e0e0e0;
    font-family: 'Segoe UI', sans-serif;
    font-size: 13px;
}
QLabel {
    background-color: transparent;
    color: #e0e0e0;
}
QPushButton {
    background-color: #2d2d2d;
    border: 1px solid #3f3f3f;
    border-radius: 6px;
    padding: 6px 12px;
    color: #e0e0e0;
}
QPushButton:hover {
    background-color: #3a3a3a;
    border-color: #505050;
}
QPushButton:pressed {
    background-color: #4a4a4a;
}
QPushButton#startBtn {
    background-color: #0e639c;
    border-color: #0e639c;
    font-weight: bold;
}
QPushButton#startBtn:checked {
    background-color: #0a4d7a;
    border-color: #0a4d7a;
}
QPushButton#startBtn:checked:hover {
    background-color: #0f77b7;
}
QSlider::groove:horizontal {
    background: #2d2d2d;
    height: 6px;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #0e639c;
    width: 16px;
    height: 16px;
    margin: -5px 0;
    border-radius: 8px;
}
QSlider::handle:horizontal:hover {
    background: #0f77b7;
}
QCheckBox {
    spacing: 8px;
}
QCheckBox::indicator {
    width: 16px;
    height: 16px;
    background-color: #2d2d2d;
    border: 1px solid #3f3f3f;
    border-radius: 3px;
}
QCheckBox::indicator:checked {
    background-color: #0e639c;
    border-color: #0e639c;
}
QGroupBox {
    border: 1px solid #3f3f3f;
    border-radius: 8px;
    margin-top: 12px;
    padding-top: 8px;
    color: #b0b0b0;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
}
QComboBox {
    background-color: #2d2d2d;
    border: 1px solid #3f3f3f;
    border-radius: 4px;
    padding: 4px 8px;
    color: #e0e0e0;
    min-width: 120px;
}
QComboBox::drop-down {
    border: none;
}
QComboBox::down-arrow {
    image: none;
    border-left: 5px solid transparent;
    border-right: 5px solid transparent;
    border-top: 5px solid #e0e0e0;
    margin-right: 6px;
}
"""


def load_profiles() -> dict:
    """Load game profiles from JSON, falling back to built-in defaults."""
    if os.path.exists(PROFILES_FILE):
        try:
            with open(PROFILES_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            pass
    return dict(DEFAULT_PROFILES)


class LunarVisionGUI(QMainWindow):
    """Main window for the Lunar Vision application."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Lunar Vision - YOLO Telemetry Pipeline")
        self.resize(1100, 700)
        self.setStyleSheet(DARK_STYLESHEET)

        self.config = PipelineConfig()
        self.worker: PipelineWorker | None = None
        self._ui_timer = QTimer(self)

        self._build_ui()
        self._connect_signals()

    # ------------------------------------------------------------------ #
    # UI construction
    # ------------------------------------------------------------------ #
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setSpacing(16)
        root.setContentsMargins(16, 16, 16, 16)

        # Left: video feed
        feed_panel = QWidget()
        feed_layout = QVBoxLayout(feed_panel)
        feed_layout.setContentsMargins(0, 0, 0, 0)

        self.video_label = QLabel("No feed")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setMinimumSize(640, 640)
        self.video_label.setStyleSheet(
            "background-color: #000000; border: 2px solid #3f3f3f; border-radius: 8px;"
        )
        feed_layout.addWidget(self.video_label)

        self.status_label = QLabel("Idle")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        feed_layout.addWidget(self.status_label)

        root.addWidget(feed_panel, stretch=3)

        # Right: controls
        ctrl_panel = QWidget()
        ctrl_layout = QVBoxLayout(ctrl_panel)
        ctrl_layout.setSpacing(12)

        # Run button + Game profile dropdown (side by side)
        run_row = QHBoxLayout()
        self.run_btn = QPushButton("Start Pipeline")
        self.run_btn.setObjectName("startBtn")
        self.run_btn.setCheckable(True)
        self.run_btn.setMinimumHeight(40)
        run_row.addWidget(self.run_btn)

        self.game_combo = QComboBox()
        self.game_combo.addItems(["Fortnite", "Blood Strike", "Universal"])
        run_row.addWidget(self.game_combo)
        ctrl_layout.addLayout(run_row)

        # Sliders group
        sliders = QGroupBox("Tracking Parameters")
        sliders_layout = QVBoxLayout(sliders)

        # Confidence
        conf_row = QHBoxLayout()
        conf_row.addWidget(QLabel("Confidence Threshold:"))
        self.conf_slider = QSlider(Qt.Orientation.Horizontal)
        self.conf_slider.setRange(1, 99)
        self.conf_slider.setValue(int(self.config.confidence_threshold * 100))
        self.conf_value = QLabel(f"{self.config.confidence_threshold:.2f}")
        self.conf_value.setMinimumWidth(45)
        conf_row.addWidget(self.conf_slider)
        conf_row.addWidget(self.conf_value)
        sliders_layout.addLayout(conf_row)

        # FOV Size
        fov_row = QHBoxLayout()
        fov_row.addWidget(QLabel("FOV Size (radius):"))
        self.fov_slider = QSlider(Qt.Orientation.Horizontal)
        self.fov_slider.setRange(20, 400)
        self.fov_slider.setValue(int(self.config.fov_radius))
        self.fov_value = QLabel(f"{int(self.config.fov_radius)} px")
        self.fov_value.setMinimumWidth(55)
        fov_row.addWidget(self.fov_slider)
        fov_row.addWidget(self.fov_value)
        sliders_layout.addLayout(fov_row)

        # Smoothness
        smooth_row = QHBoxLayout()
        smooth_row.addWidget(QLabel("Smoothness:"))
        self.smooth_slider = QSlider(Qt.Orientation.Horizontal)
        self.smooth_slider.setRange(1, 100)
        self.smooth_slider.setValue(int(self.config.smoothness * 100))
        self.smooth_value = QLabel(f"{self.config.smoothness:.2f}")
        self.smooth_value.setMinimumWidth(45)
        smooth_row.addWidget(self.smooth_slider)
        smooth_row.addWidget(self.smooth_value)
        sliders_layout.addLayout(smooth_row)

        ctrl_layout.addWidget(sliders)

        # Serial port
        serial_group = QGroupBox("RP2350 Serial")
        serial_layout = QVBoxLayout(serial_group)
        port_row = QHBoxLayout()
        port_row.addWidget(QLabel("Port:"))
        self.port_label = QLabel(self.config.serial_port)
        self.port_label.setMinimumWidth(70)
        port_row.addWidget(self.port_label)
        port_row.addStretch()
        serial_layout.addLayout(port_row)
        baud_row = QHBoxLayout()
        baud_row.addWidget(QLabel("Baudrate:"))
        self.baud_label = QLabel(str(self.config.serial_baudrate))
        baud_row.addWidget(self.baud_label)
        baud_row.addStretch()
        serial_layout.addLayout(baud_row)
        self.conn_indicator = QLabel("Disconnected")
        self.conn_indicator.setStyleSheet("color: #ff5555;")
        serial_layout.addWidget(self.conn_indicator)
        ctrl_layout.addWidget(serial_group)

        # Dry run checkbox
        self.dry_run_cb = QCheckBox("Dry run (log deltas, no serial movement)")
        ctrl_layout.addWidget(self.dry_run_cb)

        ctrl_layout.addStretch()
        root.addWidget(ctrl_panel, stretch=1)

    def _connect_signals(self) -> None:
        self.run_btn.toggled.connect(self._toggle_pipeline)
        self.conf_slider.valueChanged.connect(self._on_conf_changed)
        self.fov_slider.valueChanged.connect(self._on_fov_changed)
        self.smooth_slider.valueChanged.connect(self._on_smooth_changed)
        self._ui_timer.timeout.connect(self._poll_ui)
        self._ui_timer.start(30)  # ~33 Hz UI refresh

    # ------------------------------------------------------------------ #
    # Slots
    # ------------------------------------------------------------------ #
    def _toggle_pipeline(self, checked: bool) -> None:
        if checked:
            self._start_pipeline()
        else:
            self._stop_pipeline()

    def _start_pipeline(self) -> None:
        # Load the selected game profile and apply it to the config
        game = self.game_combo.currentText()
        profiles = load_profiles()
        profile = profiles.get(game, DEFAULT_PROFILES["Universal"])

        self.config.model_path = profile["model_path"]
        self.config.roi_size = profile["fov_size"]
        self.config.confidence_threshold = profile["confidence_threshold"]

        # Sync slider labels to profile values
        self.conf_slider.setValue(int(self.config.confidence_threshold * 100))
        self.conf_value.setText(f"{self.config.confidence_threshold:.2f}")
        self.fov_slider.setValue(int(self.config.fov_radius))
        self.fov_value.setText(f"{int(self.config.fov_radius)} px")

        # Stop any existing worker before starting a new one
        if self.worker is not None:
            self.worker.stop()
            self.worker = None

        self.worker = PipelineWorker(self.config)
        self.worker.frame_ready.connect(self._on_frame)
        self.worker.status_updated.connect(self.status_label.setText)
        self.worker.error_occurred.connect(self._on_error)
        self.worker.start_pipeline()
        self.run_btn.setText("Stop Pipeline")
        self.run_btn.setChecked(True)
        self._set_controls_enabled(False)

    def _stop_pipeline(self) -> None:
        if self.worker is not None:
            self.worker.stop()
            self.worker = None
        self.run_btn.setText("Start Pipeline")
        self.run_btn.setChecked(False)
        self.video_label.setText("No feed")
        self.status_label.setText("Idle")
        self.conn_indicator.setText("Disconnected")
        self.conn_indicator.setStyleSheet("color: #ff5555;")
        self._set_controls_enabled(True)

    def _on_frame(self, q_image: QImage) -> None:
        pixmap = QPixmap.fromImage(q_image)
        scaled = pixmap.scaled(
            self.video_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.video_label.setPixmap(scaled)

    def _on_error(self, message: str) -> None:
        self.status_label.setText(f"Error: {message}")
        self.conn_indicator.setText("Disconnected")
        self.conn_indicator.setStyleSheet("color: #ff5555;")
        self._stop_pipeline()

    def _on_conf_changed(self, value: int) -> None:
        conf = value / 100.0
        self.conf_value.setText(f"{conf:.2f}")
        if self.worker is not None:
            self.worker.update_config(confidence_threshold=conf)

    def _on_fov_changed(self, value: int) -> None:
        self.fov_value.setText(f"{value} px")
        if self.worker is not None:
            self.worker.update_config(fov_radius=float(value))

    def _on_smooth_changed(self, value: int) -> None:
        smooth = value / 100.0
        self.smooth_value.setText(f"{smooth:.2f}")
        if self.worker is not None:
            self.worker.update_config(smoothness=smooth)

    def _poll_ui(self) -> None:
        """Lightweight UI poll: refresh connection indicator state."""
        if self.worker is not None and self.worker._controller is not None:
            connected = self.worker._controller.is_connected
            self.conn_indicator.setText("Connected" if connected else "Disconnected")
            self.conn_indicator.setStyleSheet(
                f"color: {'#55ff55' if connected else '#ff5555'};"
            )

    def _set_controls_enabled(self, enabled: bool) -> None:
        self.conf_slider.setEnabled(enabled)
        self.fov_slider.setEnabled(enabled)
        self.smooth_slider.setEnabled(enabled)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._stop_pipeline()
        event.accept()


def main() -> None:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = LunarVisionGUI()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
