"""Causal, stateless-per-frame spatial normalization of estimated world poses.

Image pixels and normalized image coordinates are deliberately not accepted.
Zeros are placeholders with explicit masks, never inferred joint positions.
"""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

SCHEMA = "world_torso_v1"
FEATURE_DIM = 314
ANGLE_TRIPLETS = ((11, 13, 15), (12, 14, 16), (23, 25, 27), (24, 26, 28),
                  (13, 11, 23), (14, 12, 24), (11, 23, 25), (12, 24, 26))


def load_config(path=None):
    path = Path(path) if path else Path(__file__).resolve().parents[3] / "configs/features.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    if (config["schema"] != SCHEMA or config["feature_dim"] != FEATURE_DIM
            or config["coordinate_space"] != "world_xyz"):
        raise ValueError("Unsupported feature schema")
    return config


@dataclass(frozen=True)
class FeatureFrame:
    vector: np.ndarray
    joint_mask: np.ndarray
    velocity_mask: np.ndarray
    angle_mask: np.ndarray
    normalization_valid: bool


class WorldFeatureEncoder:
    """One encoder per uninterrupted person/recording, shared offline and live.

    Both hips and at least one visible shoulder-to-hip segment are required.
    Translation/scale are removed; rotation and anatomical left/right remain.
    Thresholds are pilot candidates, not calibrated form/recognition decisions.
    """

    def __init__(self, visibility=0.7, max_gap_s=0.2):
        if not 0 <= visibility <= 1 or not np.isfinite(max_gap_s) or max_gap_s <= 0:
            raise ValueError("Invalid visibility/gap settings")
        self.visibility = visibility
        self.max_gap_s = max_gap_s
        self.reset()

    def reset(self):
        self.previous = None
        self.previous_mask = None
        self.previous_time = None

    def encode(self, world, timestamp_s, *, coordinate_space):
        if coordinate_space != "world_xyz":
            raise ValueError("Expected estimated world_xyz; image coordinates are separate")
        if not np.isfinite(timestamp_s):
            raise ValueError("Timestamp must be finite")
        if self.previous_time is not None and timestamp_s <= self.previous_time:
            raise ValueError("Timestamps must increase; reset between recordings")
        pose = (np.zeros((33, 4), dtype=np.float32) if world is None
                else np.asarray(world, dtype=np.float32))
        if pose.shape != (33, 4):
            raise ValueError("Expected a (33, 4) world pose")
        finite = np.isfinite(pose).all(axis=1)
        visibility = np.where(finite, np.clip(pose[:, 3], 0, 1), 0)
        mask = finite & (visibility >= self.visibility)
        xyz = np.zeros((33, 3), dtype=np.float32)
        scales = [np.linalg.norm(pose[s, :3] - pose[h, :3])
                  for s, h in ((11, 23), (12, 24)) if mask[s] and mask[h]]
        scale = float(np.mean(scales)) if scales else 0.0
        valid = bool(mask[23] and mask[24] and np.isfinite(scale) and scale > 1e-6)
        if valid:
            root = (pose[23, :3] + pose[24, :3]) / 2
            xyz[mask] = (pose[mask, :3] - root) / scale
        else:
            mask[:] = False
        velocity = np.zeros_like(xyz)
        velocity_mask = np.zeros(33, dtype=bool)
        if self.previous_time is not None:
            dt = timestamp_s - self.previous_time
            if dt <= self.max_gap_s:
                velocity_mask = mask & self.previous_mask
                velocity[velocity_mask] = (xyz[velocity_mask] - self.previous[velocity_mask]) / dt
        angles = np.zeros(8, dtype=np.float32)
        angle_mask = np.zeros(8, dtype=bool)
        for i, (a, b, c) in enumerate(ANGLE_TRIPLETS):
            if not mask[[a, b, c]].all():
                continue
            u, v = xyz[a] - xyz[b], xyz[c] - xyz[b]
            denominator = np.linalg.norm(u) * np.linalg.norm(v)
            if denominator > 1e-8:
                angles[i] = np.arccos(np.clip(np.dot(u, v) / denominator, -1, 1)) / np.pi
                angle_mask[i] = True
        vector = np.concatenate((xyz.ravel(), visibility, mask, velocity.ravel(),
                                 velocity_mask, angles, angle_mask, [valid])).astype(np.float32)
        if not np.isfinite(vector).all():
            raise ValueError("Nonfinite derived features; source pose rejected")
        self.previous, self.previous_mask = xyz.copy(), mask.copy()
        self.previous_time = float(timestamp_s)
        return FeatureFrame(vector, mask, velocity_mask, angle_mask, valid)


def encode_sequence(world, timestamps_s, *, coordinate_space, **settings):
    poses, times = np.asarray(world), np.asarray(timestamps_s, dtype=np.float64)
    if poses.ndim != 3 or poses.shape[1:] != (33, 4) or times.shape != (len(poses),):
        raise ValueError("Expected (T,33,4) poses and (T,) timestamps")
    encoder = WorldFeatureEncoder(**settings)
    frames = [encoder.encode(p, t, coordinate_space=coordinate_space) for p, t in zip(poses, times)]
    return np.stack([f.vector for f in frames]) if frames else np.empty((0, FEATURE_DIM), np.float32)


def causal_resample(features, timestamps_s, target_hz=20.0, max_age_s=0.1):
    """Previous sample only; empty/stale observations stay zero and masked out.

    Resample each recording independently. This does not assign window labels.
    """
    values = np.asarray(features)
    times = np.asarray(timestamps_s, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != FEATURE_DIM or times.shape != (len(values),):
        raise ValueError("Feature/timestamp shape mismatch")
    if (not np.isfinite(target_hz) or target_hz <= 0 or not np.isfinite(max_age_s)
            or max_age_s < 0 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)):
        raise ValueError("Invalid time/resampling settings")
    if not len(times):
        return values.copy(), times, np.empty(0, dtype=bool)
    grid = times[0] + np.arange(int(np.floor((times[-1] - times[0]) * target_hz + 1e-8)) + 1) / target_hz
    # Tiny floating point tolerance at exact grid hits, never a future video frame.
    indices = np.searchsorted(times, grid + 1e-10, side="right") - 1
    ages = grid - times[indices]
    usable = (indices >= 0) & (ages >= -1e-10) & (ages <= max_age_s + 1e-10)
    result = np.zeros((len(grid), FEATURE_DIM), dtype=np.float32)
    result[usable] = values[indices[usable]]
    return result, grid, usable
