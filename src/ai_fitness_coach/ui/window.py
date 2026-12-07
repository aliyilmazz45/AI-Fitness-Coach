"""G2 prototype: real pose output, without fabricated exercise predictions."""
import json
import os
from collections import deque
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QFont, QFontDatabase, QImage, QPixmap
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QHBoxLayout, QLabel, QMainWindow,
    QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

from ai_fitness_coach.capture.worker import CaptureWorker
from ai_fitness_coach.ui.skeleton import visible_landmarks, draw_skeleton

# Simple pose-only display; no additional face/hand models or quality controls.


class CoachWindow(QMainWindow):
    def __init__(self, root: Path, model_path: Path):
        super().__init__()
        # Windows offscreen testing does not discover system fonts automatically.
        if not QFontDatabase.families():
            font_path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/segoeui.ttf"
            if font_path.is_file():
                QFontDatabase.addApplicationFont(str(font_path))
        self.setFont(QFont("Segoe UI", 10))
        self.root, self.model_path = root, model_path
        self.worker = None
        self.closing = False
        self.displayed_frames = 0
        self.pose_frames = 0
        self.heartbeat = 0
        self.inference_times = deque(maxlen=300)
        self.errors = []
        self.first_display = None
        self.last_display = None
        self.session_displayed = 0
        self.setWindowTitle("AI Fitness Coach · V3 / İlk Prototip")
        self.resize(1120, 790)
        container = QWidget()
        self.setCentralWidget(container)
        layout = QVBoxLayout(container)
        title = QLabel("AI FITNESS COACH")
        title.setStyleSheet("font-size:26px; font-weight:700; color:#6ee7b7")
        layout.addWidget(title)
        layout.addWidget(QLabel("13 egzersiz + oturma duruşu • Kamera ve gerçek pose modeli prototipi"))
        controls = QHBoxLayout()
        self.mode = QComboBox()
        self.mode.addItems(["Manuel egzersiz", "Otomatik tanıma (model bekleniyor)", "Oturma duruşu (analiz bekleniyor)"])
        self.exercises = QComboBox()
        catalog = json.loads((root / "configs/exercises.json").read_text(encoding="utf-8"))
        for ex in catalog["exercises"]:
            self.exercises.addItem(f'{ex["id"]} · {ex["turkish_name"]}', ex["id"])
        self.mode.currentIndexChanged.connect(lambda index: self.exercises.setEnabled(index == 0))
        self.camera = QSpinBox()
        self.camera.setRange(0, 9)
        self.camera.setPrefix("Kamera ")
        for control in (self.mode, self.exercises, self.camera):
            controls.addWidget(control)
        layout.addLayout(controls)
        actions = QHBoxLayout()
        self.start_button = QPushButton("Kamerayı başlat")
        self.video_button = QPushButton("Hazır video aç")
        self.stop_button = QPushButton("Durdur")
        self.stop_button.setEnabled(False)
        self.start_button.clicked.connect(lambda: self.start(self.camera.value()))
        self.video_button.clicked.connect(self.open_video)
        self.stop_button.clicked.connect(self.stop)
        for button in (self.start_button, self.video_button, self.stop_button):
            actions.addWidget(button)
        layout.addLayout(actions)
        self.preview = QLabel("Kamerayı başlat veya mevcut bir veri seti videosu aç.")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(640, 400)
        self.preview.setStyleSheet("background:#080f1b; border:1px solid #334155; border-radius:12px")
        layout.addWidget(self.preview, 1)
        self.status = QLabel("Hazır • Kamera kaydı yapılmaz.")
        self.metrics = QLabel("Pose: — | Gecikme: — | İşlenen görüntü: —")
        self.pending = QLabel("Egzersiz/form modeli, sayaç ve Ghost henüz bağlı değil; bu ekranda gerçek iskelet çıktısı gösterilir.")
        self.pending.setWordWrap(True)
        for label in (self.status, self.metrics, self.pending):
            layout.addWidget(label)
        self.setStyleSheet("QWidget {background:#101827; color:#e2e8f0; font-size:14px} "
                           "QPushButton,QComboBox,QSpinBox {padding:9px; background:#203047; border-radius:6px} "
                           "QPushButton:disabled {color:#718096}")
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(33)

    def open_video(self):
        path, _ = QFileDialog.getOpenFileName(self, "Mevcut video seç", str(self.root / "data/raw"),
                                            "Video (*.mp4 *.avi *.mov *.mkv)")
        if path:
            self.start(path)

    def start(self, source):
        if self.worker is not None:
            return
        self.status.setText("Başlatılıyor…")
        self.session_displayed = 0
        self.first_display = None
        self.errors.clear()
        self.inference_times.clear()
        self.preview.clear()
        self.worker = CaptureWorker(source, self.model_path, self)
        self.worker.problem.connect(self.on_error)
        self.worker.status.connect(self.status.setText)
        self.worker.finished.connect(self.on_finished)
        self.start_button.setEnabled(False)
        self.video_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.camera.setEnabled(False)
        self.worker.start()

    def on_error(self, message):
        self.errors.append(message)
        self.status.setText(f"Ölçüm durdu: {message}")

    def stop(self):
        if self.worker is not None:
            self.status.setText("Durduruluyor…")
            self.stop_button.setEnabled(False)
            self.worker.requestInterruption()

    def on_finished(self):
        if self.worker is not None:
            self.refresh()  # Consume the last packet before freeing the worker.
            self.worker.deleteLater()
            self.worker = None
        self.start_button.setEnabled(True)
        self.video_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.camera.setEnabled(True)
        if self.closing:
            self.close()
        elif not self.errors:
            self.status.setText("Durduruldu • Yeniden başlatabilirsin.")

    def refresh(self):
        self.heartbeat += 1
        if self.worker is None:
            return
        packet = self.worker.take_latest()
        if packet is None:
            return
        now = perf_counter()
        self.displayed_frames += 1
        self.session_displayed += 1
        self.first_display = self.first_display or now
        self.last_display = now
        self.inference_times.append(packet.inference_ms)
        frame = packet.bgr.copy()
        points = packet.image_landmarks
        valid = visible_landmarks(points)
        if points is not None:
            self.pose_frames += 1
            draw_skeleton(frame,points,valid)
            pose_status = f"33 nokta • {int(valid.sum())} görünür"
        else:
            pose_status = "Kişi algılanmadı / ölçülemiyor"
        # Mirror display only; inference and world coordinates stay unmirrored.
        if isinstance(self.worker.source, int):
            frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        qimage = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format.Format_RGB888).copy()
        self.preview.setPixmap(QPixmap.fromImage(qimage).scaled(
            self.preview.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
        elapsed = now - self.first_display
        fps = (self.session_displayed - 1) / elapsed if elapsed else 0
        age_ms = packet.pipeline_ms + (now - packet.completed_at) * 1000
        self.metrics.setText(f"Pose: {pose_status} | Pose {packet.inference_ms:.0f} ms | "
                             f"İşleme+gösterim {age_ms:.0f} ms | Gösterilen {fps:.1f} FPS")
        h,w = frame.shape[:2]
        self.metrics.setToolTip(f"Gerçek kare boyutu: {w}×{h}. Görünürlük eşiği aday 0,7.")

    def smoke_report(self):
        return {"displayed_frames": self.displayed_frames, "pose_frames": self.pose_frames,
                "gui_timer_ticks": self.heartbeat, "errors": self.errors,
                "pose_p50_ms": float(np.median(self.inference_times)) if self.inference_times else None,
                "pose_p95_ms": float(np.percentile(self.inference_times,95)) if self.inference_times else None,
                "pose_model": self.model_path.name,
                "display_mode": "simple_pose33",
                "exercise_classifier_available": False, "camera_recording": False}

    def closeEvent(self, event):
        if self.worker is not None:
            self.closing = True
            self.stop()
            event.ignore()
        else:
            event.accept()
