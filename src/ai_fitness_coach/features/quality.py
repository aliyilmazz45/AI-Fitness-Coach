"""Visibility diagnostics for design-stage exercise profiles, not form scoring."""
import numpy as np

LANDMARK_NAMES = (
    "nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner", "right_eye",
    "right_eye_outer", "left_ear", "right_ear", "mouth_left", "mouth_right", "left_shoulder",
    "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_pinky",
    "right_pinky", "left_index", "right_index", "left_thumb", "right_thumb", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle", "left_heel", "right_heel",
    "left_foot_index", "right_foot_index",
)
JOINT_INDEX = {name: i for i, name in enumerate(LANDMARK_NAMES)}


def joint_validity(landmarks, *, coordinate_space, visibility=0.7):
    """Pixel bounds require real image dimensions; never guess them from joints."""
    points = np.asarray(landmarks, dtype=np.float32)
    if points.ndim != 3 or points.shape[1:] != (33, 4):
        raise ValueError("Expected (T,33,4) landmarks")
    if coordinate_space not in {"world_xyz", "image_normalized_xy"}:
        raise ValueError("Only world or normalized image landmarks are supported")
    valid = np.isfinite(points).all(axis=2) & (points[:, :, 3] >= visibility)
    if coordinate_space == "image_normalized_xy":
        valid &= (points[:, :, :2] >= 0).all(axis=2) & (points[:, :, :2] <= 1).all(axis=2)
    return valid


def required_joint_quality(valid, profile, *, source_side=None):
    """Any complete allowed chain is observable; never assemble mixed half-chains.

    The full bilateral envelope remains available separately. A source-defined
    unilateral variant requires explicit metadata; no left/right inference here.
    This is a per-frame diagnostic, not stable framing or a counter start signal.
    """
    valid = np.asarray(valid, dtype=bool)
    if valid.ndim != 2 or valid.shape[1] != 33:
        raise ValueError("Expected a (T,33) joint-validity mask")
    policy = profile["visibility_policy"]
    sets = profile["measurement_joint_sets"]
    if policy == "source_side":
        keys = [source_side] if source_side in {"left", "right"} else []
    else:
        keys = list(sets)
    if not keys:
        return np.zeros(len(valid), dtype=bool)
    chains = []
    for key in keys:
        names = sets[key]
        if not names:
            raise ValueError("A measurement chain cannot be empty")
        chains.append(valid[:, [JOINT_INDEX[n] for n in names]].all(axis=1))
    return np.stack(chains, axis=1).any(axis=1)


def normalization_available(world, visibility=0.7):
    """Vectorized equivalent of world_torso_v1's anchor requirement."""
    world = np.asarray(world, dtype=np.float32)
    valid = joint_validity(world, coordinate_space="world_xyz", visibility=visibility)
    scales, usable = [], []
    for shoulder, hip in ((11, 23), (12, 24)):
        use = valid[:, shoulder] & valid[:, hip]
        distance = np.linalg.norm(world[:, shoulder, :3] - world[:, hip, :3], axis=1)
        scales.append(np.where(use, distance, 0))
        usable.append(use)
    count = np.stack(usable).sum(axis=0)
    scale = np.stack(scales).sum(axis=0) / np.maximum(count, 1)
    return valid[:, 23] & valid[:, 24] & (count > 0) & np.isfinite(scale) & (scale > 1e-6)
