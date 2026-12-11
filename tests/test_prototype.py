"""Real Tasks / Qt lifecycle checks; no camera recordings or exercise scores."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from pathlib import Path
import sys
from time import monotonic, sleep
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import cv2
import numpy as np
from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox
from ai_fitness_coach.pose.landmarker import PoseEstimator
from ai_fitness_coach.ui.window import CoachWindow
from ai_fitness_coach.capture.worker import CaptureWorker
from ai_fitness_coach.features.world import WorldFeatureEncoder, load_config


class PrototypeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = ROOT / "models/pose_landmarker_full.task"
        cls.video = next((ROOT / "data/raw/seven/extracted").rglob("*squat_good*.mp4"),None)
        if not cls.model.is_file() or cls.video is None:
            raise unittest.SkipTest("Local pose bundle and Seven test video are required; not distributed in Git")
        cls.app = QApplication.instance() or QApplication([])

    def pump_until(self, predicate, timeout=20):
        end = monotonic() + timeout
        while not predicate() and monotonic() < end:
            self.app.processEvents()
            sleep(0.01)
        self.assertTrue(predicate(), "Qt worker did not reach expected state before timeout")

    def test_real_pose_and_blank_frame(self):
        estimator = PoseEstimator(self.model)
        capture = cv2.VideoCapture(str(self.video))
        try:
            blank = np.zeros((480,640,3), dtype=np.uint8)
            self.assertEqual(estimator.predict(blank, 0), (None,None))
            image = world = None
            # Opening frames can contain no measurable person; scan a bounded clip.
            for index in range(1,61):
                ok, frame = capture.read()
                if not ok:
                    break
                image, world = estimator.predict(frame, index * 33)
                if image is not None:
                    break
            self.assertIsNotNone(image)
            self.assertEqual(image.shape, (33,4))
            self.assertEqual(world.shape, (33,4))
            self.assertTrue(np.isfinite(image).all() and np.isfinite(world).all())
            # Repeated source timestamps must not break MediaPipe's monotonic contract.
            estimator.predict(frame, 33)
        finally:
            capture.release()
            estimator.close()

    def test_stop_restart_and_close_during_inference(self):
        window = CoachWindow(ROOT, self.model)
        window.show()
        try:
            self.assertEqual(window.exercises.count(),13)
            self.assertEqual(window.findChildren(QCheckBox),[])
            self.assertEqual(len(window.findChildren(QComboBox)),2)
            window.start(str(self.video))
            self.pump_until(lambda: window.pose_frames >= 3)
            window.grab().save(str(ROOT / "results/prototype_preview.png"))
            window.stop()
            self.pump_until(lambda: window.worker is None)
            first_run = window.displayed_frames
            window.start(str(self.video))
            self.pump_until(lambda: window.displayed_frames >= first_run + 3)
            window.close()
            self.pump_until(lambda: window.worker is None and not window.isVisible())
            self.assertFalse(window.errors)
            self.assertGreater(window.heartbeat,3)
        finally:
            window.close()
            self.pump_until(lambda: window.worker is None)

    def test_missing_model_recovers_controls(self):
        window = CoachWindow(ROOT, ROOT / "models/not_present.task")
        try:
            window.start(str(self.video))
            self.pump_until(lambda: window.worker is None)
            self.assertTrue(window.errors)
            self.assertTrue(window.start_button.isEnabled())
            self.assertFalse(window.stop_button.isEnabled())
        finally:
            window.close()

    def test_worker_uses_shared_feature_transform_without_changing_world_pose(self):
        worker = CaptureWorker(str(self.video), self.model)
        packet = None
        worker.start()
        try:
            end = monotonic() + 20
            while monotonic() < end:
                self.app.processEvents()
                packet = worker.take_latest()
                if packet is not None and packet.world_landmarks is not None:
                    break
                sleep(0.01)
            self.assertIsNotNone(packet)
            self.assertIsNotNone(packet.world_landmarks)
            self.assertIsNotNone(packet.source_timestamp_s)
            self.assertTrue(np.isfinite(packet.source_timestamp_s))
            self.assertGreaterEqual(packet.source_timestamp_s,0)
            config = load_config()
            expected = WorldFeatureEncoder(visibility=config['visibility'], max_gap_s=config['max_gap_s']).encode(
                packet.world_landmarks, 0, coordinate_space='world_xyz')
            # Temporal velocities depend on preceding frames; spatial blocks and
            # angles/masks must be identical for the exact same raw world pose.
            np.testing.assert_array_equal(packet.features.vector[:165], expected.vector[:165])
            np.testing.assert_array_equal(packet.features.vector[297:], expected.vector[297:])
            self.assertTrue(np.isfinite(packet.features.vector).all())
        finally:
            worker.requestInterruption()
            self.assertTrue(worker.wait(20000))


if __name__ == "__main__":
    unittest.main(verbosity=2)
