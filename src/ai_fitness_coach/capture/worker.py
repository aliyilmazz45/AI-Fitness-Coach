"""Capture and inference outside Qt's GUI thread, with a single latest-frame slot."""
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from time import perf_counter
import logging
import sys

import cv2
from PySide6.QtCore import QThread, Signal

from ai_fitness_coach.pose.landmarker import PoseEstimator


@dataclass(frozen=True)
class FramePacket:
    frame_id: int
    bgr: object
    image_landmarks: object
    world_landmarks: object
    inference_ms: float
    pipeline_ms: float
    completed_at: float


class CaptureWorker(QThread):
    problem = Signal(str)
    status = Signal(str)

    def __init__(self, source, model_path: Path, parent=None):
        super().__init__(parent)
        self.source = source
        self.model_path = model_path
        self.lock = Lock()
        self.latest = None

    def take_latest(self):
        with self.lock:
            packet, self.latest = self.latest, None
        return packet

    def run(self):
        capture = None
        estimator = None
        try:
            self.status.emit("Pose modeli yükleniyor…")
            estimator = PoseEstimator(self.model_path)
            if self.isInterruptionRequested():
                return
            capture = cv2.VideoCapture(self.source)
            if not capture.isOpened() and isinstance(self.source, int) and sys.platform == "win32":
                capture.release()
                capture = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)
            if not capture.isOpened():
                raise RuntimeError("Kamera/video açılamadı. Kamera iznini ve kaynak numarasını kontrol et.")
            if isinstance(self.source, int):
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.status.emit("Kamera aktif" if isinstance(self.source, int) else "Hazır video işleniyor")
            frame_id = 0
            started = perf_counter()
            fps = capture.get(cv2.CAP_PROP_FPS)
            fps = fps if 0 < fps < 1000 else 30.0
            while not self.isInterruptionRequested():
                cycle = perf_counter()
                ok, frame = capture.read()
                if not ok:
                    if isinstance(self.source, int):
                        raise RuntimeError("Kameradan kare alınamadı; bağlantı kesilmiş olabilir.")
                    self.status.emit("Video tamamlandı")
                    break
                inference_start = perf_counter()
                timestamp = ((inference_start - started) * 1000 if isinstance(self.source, int)
                             else frame_id * 1000 / fps)
                image, world = estimator.predict(frame, timestamp)
                completed = perf_counter()
                packet = FramePacket(frame_id, frame, image, world,
                                     (completed - inference_start) * 1000,
                                     (completed - cycle) * 1000, completed)
                with self.lock:
                    self.latest = packet
                frame_id += 1
        except Exception as exc:
            logging.exception("Capture/pose worker failed")
            self.problem.emit(str(exc))
        finally:
            if capture is not None:
                capture.release()
            if estimator is not None:
                estimator.close()
