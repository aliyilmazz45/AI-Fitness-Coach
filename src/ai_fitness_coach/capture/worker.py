"""Capture and inference outside Qt's GUI thread, with a single latest-frame slot."""
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from time import perf_counter
from collections import deque
import logging
import sys
import numpy as np

import cv2
from PySide6.QtCore import QThread, Signal

from ai_fitness_coach.pose.landmarker import PoseEstimator
from ai_fitness_coach.features.world import WorldFeatureEncoder, load_config
from ai_fitness_coach.analysis.session import AnalysisSession


@dataclass(frozen=True)
class FramePacket:
    frame_id: int
    bgr: object
    image_landmarks: object
    world_landmarks: object
    inference_ms: float
    pipeline_ms: float
    completed_at: float
    features: object = None
    source_timestamp_s: float | None = None
    analysis: object = None


class CaptureWorker(QThread):
    problem = Signal(str)
    status = Signal(str)

    def __init__(self, source, model_path: Path, parent=None):
        super().__init__(parent)
        self.source = source
        self.model_path = model_path
        self.lock = Lock()
        self.latest = None
        self.analysis_context = (0, 'E01', 0)
        self.final_analysis = None
        self.processed_frames = 0
        self.source_completed = False
        self.performance = {}

    def set_analysis_context(self, mode, exercise_id):
        with self.lock:
            revision=self.analysis_context[2]+1
            self.analysis_context=(mode,exercise_id,revision)
        return revision

    def take_latest(self):
        with self.lock:
            packet, self.latest = self.latest, None
        return packet

    def run(self):
        capture = None
        estimator = None
        analysis = None
        started = None
        pose_times = deque(maxlen=10000)
        pipeline_times = deque(maxlen=10000)
        try:
            self.status.emit("Pose modeli yükleniyor…")
            estimator = PoseEstimator(self.model_path)
            feature_config = load_config()
            features = WorldFeatureEncoder(visibility=feature_config["visibility"],
                                           max_gap_s=feature_config["max_gap_s"])
            analysis = AnalysisSession(Path(__file__).resolve().parents[3],pose_model_path=self.model_path)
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
            fps_valid = 0 < fps < 1000
            fps = fps if fps_valid else 30.0
            while not self.isInterruptionRequested():
                cycle = perf_counter()
                ok, frame = capture.read()
                if not ok:
                    if isinstance(self.source, int):
                        raise RuntimeError("Kameradan kare alınamadı; bağlantı kesilmiş olabilir.")
                    self.status.emit("Video tamamlandı")
                    self.source_completed = True
                    break
                inference_start = perf_counter()
                timestamp = ((inference_start - started) * 1000 if isinstance(self.source, int)
                             else frame_id * 1000 / fps)
                image, world = estimator.predict(frame, timestamp)
                pose_completed = perf_counter()
                feature_frame = features.encode(world, timestamp / 1000, coordinate_space="world_xyz")
                with self.lock:
                    context = self.analysis_context
                analysis.configure(*context)
                source_time=timestamp / 1000 if isinstance(self.source,int) or fps_valid else None
                snapshot=analysis.update(image,world,source_time,(frame.shape[1],frame.shape[0]),
                                         world_valid=feature_frame.normalization_valid,
                                         measurement_allowed=not self.isInterruptionRequested())
                self.final_analysis=snapshot
                completed = perf_counter()
                pose_times.append((pose_completed-inference_start)*1000)
                pipeline_times.append((completed-cycle)*1000)
                packet = FramePacket(frame_id, frame, image, world,
                                     (pose_completed - inference_start) * 1000,
                                     (completed - cycle) * 1000, completed, feature_frame,
                                     source_time, snapshot)
                with self.lock:
                    self.latest = packet
                frame_id += 1
                self.processed_frames = frame_id
        except Exception as exc:
            logging.exception("Capture/pose worker failed")
            self.problem.emit(str(exc))
        finally:
            elapsed=perf_counter()-started if started is not None else None
            self.performance=dict(processed_frames=self.processed_frames,processing_elapsed_s=elapsed,
                processing_fps=self.processed_frames/elapsed if elapsed and self.processed_frames else None,
                timing_sample_count=len(pose_times),timing_scope='last_up_to_10000_processed_frames',
                pose_p50_ms=float(np.median(pose_times)) if pose_times else None,
                pose_p95_ms=float(np.percentile(pose_times,95)) if pose_times else None,
                pipeline_p95_ms=float(np.percentile(pipeline_times,95)) if pipeline_times else None,
                source_completed=self.source_completed,frames_recorded=0)
            if analysis is not None:
                try:
                    self.final_analysis=analysis.finish()
                except Exception as exc:
                    logging.exception('Final analysis summary failed')
                    self.problem.emit(str(exc))
            if capture is not None:
                capture.release()
            if estimator is not None:
                estimator.close()
