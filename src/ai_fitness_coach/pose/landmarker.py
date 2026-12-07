"""One MediaPipe Tasks model per worker; keep image and world spaces separate."""
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


class PoseEstimator:
    def __init__(self, model_path: Path):
        if not model_path.is_file():
            raise FileNotFoundError(f"Pose modeli bulunamadı: {model_path}")
        self.model = mp.tasks.vision.PoseLandmarker.create_from_options(
            mp.tasks.vision.PoseLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
                running_mode=mp.tasks.vision.RunningMode.VIDEO,
                num_poses=1,
                output_segmentation_masks=False,
            )
        )
        self.last_timestamp = -1
        self.presence = None

    def predict(self, bgr, timestamp_ms):
        timestamp_ms = max(int(timestamp_ms), self.last_timestamp + 1)
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        result = self.model.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms
        )
        self.last_timestamp = timestamp_ms
        if not result.pose_landmarks:
            self.presence = None
            return None, None

        self.presence = np.asarray([p.presence for p in result.pose_landmarks[0]],dtype=np.float32)

        def array(points):
            return np.asarray([[p.x, p.y, p.z, p.visibility] for p in points], dtype=np.float32)

        return array(result.pose_landmarks[0]), array(result.pose_world_landmarks[0])

    def close(self):
        self.model.close()
