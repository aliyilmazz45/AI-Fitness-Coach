"""Body-relative phase signals for the adaptive repetition counter (D79).

One vectorised implementation serves offline evaluation (T frames) and the live
worker (T=1), so training/evaluation and runtime use identical geometry.

Input: MediaPipe Full Pose33 *world* landmarks, shape (T,33,4) = x,y,z,visibility.
Angles are computed in 3D and relative to the body (trunk axis, pelvis axis), so
they do not depend on image position or person size. Only the *shape* of the
signal over time matters for counting; absolute thresholds are not used.
"""
from dataclasses import dataclass
import numpy as np

L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = 11, 12, 13, 14, 15, 16
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE = 23, 24, 25, 26, 27, 28

SIDE_JOINTS = {
    "left": dict(shoulder=L_SHOULDER, elbow=L_ELBOW, wrist=L_WRIST, hip=L_HIP, knee=L_KNEE, ankle=L_ANKLE),
    "right": dict(shoulder=R_SHOULDER, elbow=R_ELBOW, wrist=R_WRIST, hip=R_HIP, knee=R_KNEE, ankle=R_ANKLE),
}


@dataclass(frozen=True)
class SignalSpec:
    """How an exercise is counted.

    kind      : geometric quantity
    layout    : 'combined'  -> one channel, visibility-weighted mean of both sides
                'per_side'  -> left/right channels counted independently (summed)
                'active_side' -> left/right channels; only the clearly moving side counts
    rest      : 'high' or 'low' -- which extreme is the start/end position of a rep
    min_amplitude : minimum observed excursion (deg or torso lengths) before counting
    """
    kind: str
    layout: str
    rest: str
    min_amplitude: float
    unit: str = "degrees"


SPECS = {
    "E01": SignalSpec("knee_angle", "combined", "high", 35.0),
    "E02": SignalSpec("elbow_angle", "combined", "high", 30.0),
    "E03": SignalSpec("elbow_angle", "per_side", "high", 35.0),
    "E04": SignalSpec("wrist_height", "combined", "low", 0.35, "torso_lengths"),
    "E05": SignalSpec("elbow_angle", "combined", "high", 25.0),
    "E06": SignalSpec("elbow_angle", "combined", "high", 30.0),
    "E07": SignalSpec("trunk_lateral", "combined", "low", 8.0),
    "E08": SignalSpec("elbow_angle", "combined", "high", 25.0),
    "E09": SignalSpec("knee_angle", "combined", "high", 25.0),
    "E10": SignalSpec("arm_elevation", "active_side", "low", 35.0),
    "E11": SignalSpec("leg_elevation", "active_side", "low", 12.0),
    "E12": SignalSpec("elbow_angle", "combined", "low", 30.0),
    # D80: sagittal wrist angle (TRAIN nMAE 0.238 -> 0.137); robust when the far arm is self-occluded.
    "E13": SignalSpec("arm_extension", "active_side", "low", 8.0),
}


def _norm(v):
    return np.linalg.norm(v, axis=-1)


def _angle(a, b, c):
    u, v = a - b, c - b
    den = _norm(u) * _norm(v)
    cos = np.sum(u * v, axis=-1) / np.maximum(den, 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))), den > 1e-9


def _vec_angle(u, v):
    den = _norm(u) * _norm(v)
    cos = np.sum(u * v, axis=-1) / np.maximum(den, 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))), den > 1e-9


def side_values(world, kind, side):
    """Return (values[T], visibility_weight[T]) for one body side."""
    w = np.asarray(world, dtype=np.float64)
    xyz, vis = w[..., :3], w[..., 3]
    j = SIDE_JOINTS[side]
    finite = np.isfinite(xyz).all(axis=-1)
    shoulder_mid = (xyz[:, L_SHOULDER] + xyz[:, R_SHOULDER]) / 2
    hip_mid = (xyz[:, L_HIP] + xyz[:, R_HIP]) / 2
    trunk_down = hip_mid - shoulder_mid
    if kind == "knee_angle":
        chain = [j["hip"], j["knee"], j["ankle"]]
        value, ok = _angle(xyz[:, j["hip"]], xyz[:, j["knee"]], xyz[:, j["ankle"]])
    elif kind == "elbow_angle":
        chain = [j["shoulder"], j["elbow"], j["wrist"]]
        value, ok = _angle(xyz[:, j["shoulder"]], xyz[:, j["elbow"]], xyz[:, j["wrist"]])
    elif kind == "arm_elevation":
        chain = [j["shoulder"], j["elbow"], L_HIP, R_HIP]
        value, ok = _vec_angle(xyz[:, j["elbow"]] - xyz[:, j["shoulder"]], trunk_down)
    elif kind == "leg_elevation":
        chain = [j["hip"], j["knee"], L_SHOULDER, R_SHOULDER]
        value, ok = _vec_angle(xyz[:, j["knee"]] - xyz[:, j["hip"]], trunk_down)
    elif kind == "arm_extension":
        # Signed angle of shoulder->wrist from "hanging down" in the body sagittal plane;
        # positive = behind the body (shoulder extension).
        chain = [j["shoulder"], j["wrist"], L_SHOULDER, R_SHOULDER, L_HIP, R_HIP]
        up = -trunk_down / np.maximum(_norm(trunk_down), 1e-9)[:, None]
        lateral = xyz[:, R_SHOULDER] - xyz[:, L_SHOULDER]
        lateral = lateral / np.maximum(_norm(lateral), 1e-9)[:, None]
        forward = np.cross(up, lateral)
        forward = forward / np.maximum(_norm(forward), 1e-9)[:, None]
        arm = xyz[:, j["wrist"]] - xyz[:, j["shoulder"]]
        value = -np.degrees(np.arctan2(np.sum(arm * forward, axis=-1), -np.sum(arm * up, axis=-1)))
        ok = (_norm(arm) > 1e-9) & (_norm(trunk_down) > 1e-9)
    elif kind == "wrist_height":
        chain = [j["shoulder"], j["wrist"], L_HIP, R_HIP]
        length = _norm(trunk_down)
        value = np.sum((xyz[:, j["wrist"]] - xyz[:, j["shoulder"]]) * (-trunk_down), axis=-1) / np.maximum(length, 1e-9) ** 2
        ok = length > 1e-6
    else:
        raise ValueError(f"Unknown per-side signal kind {kind}")
    weight = np.min(vis[:, chain], axis=1)
    ok = ok & finite[:, chain].all(axis=1)
    weight = np.where(ok & np.isfinite(weight), weight, 0.0)
    return np.where(ok, value, np.nan), weight


def trunk_lateral(world):
    w = np.asarray(world, dtype=np.float64)
    xyz, vis = w[..., :3], w[..., 3]
    shoulder_mid = (xyz[:, L_SHOULDER] + xyz[:, R_SHOULDER]) / 2
    hip_mid = (xyz[:, L_HIP] + xyz[:, R_HIP]) / 2
    up = shoulder_mid - hip_mid
    pelvis = xyz[:, R_HIP] - xyz[:, L_HIP]
    den = _norm(up) * _norm(pelvis)
    s = np.sum(up * pelvis, axis=-1) / np.maximum(den, 1e-9)
    value = np.abs(np.degrees(np.arcsin(np.clip(s, -1, 1))))
    weight = np.min(vis[:, [L_SHOULDER, R_SHOULDER, L_HIP, R_HIP]], axis=1)
    ok = (den > 1e-9) & np.isfinite(xyz[:, [L_SHOULDER, R_SHOULDER, L_HIP, R_HIP]]).all(axis=(1, 2))
    return np.where(ok, value, np.nan), np.where(ok, weight, 0.0)


def exercise_channels(exercise_id, world, visibility_threshold=0.5):
    """Return {channel: values[T]} with NaN where the measurement is not usable."""
    spec = SPECS[exercise_id]
    world = np.asarray(world, dtype=np.float64)
    if world.ndim == 2:
        world = world[None]
    if world.shape[1:] != (33, 4):
        raise ValueError("Expected (T,33,4) world landmarks")
    if spec.kind == "trunk_lateral":
        value, weight = trunk_lateral(world)
        return {"motion": np.where(weight >= visibility_threshold, value, np.nan)}
    sides = {s: side_values(world, spec.kind, s) for s in ("left", "right")}
    if spec.layout in {"per_side", "active_side"}:
        return {s: np.where(wt >= visibility_threshold, v, np.nan) for s, (v, wt) in sides.items()}
    (lv, lw), (rv, rw) = sides["left"], sides["right"]
    lw = np.where((lw >= visibility_threshold) & np.isfinite(lv), lw, 0.0)
    rw = np.where((rw >= visibility_threshold) & np.isfinite(rv), rw, 0.0)
    total = lw + rw
    combined = (np.nan_to_num(lv) * lw + np.nan_to_num(rv) * rw) / np.maximum(total, 1e-9)
    return {"motion": np.where(total > 0, combined, np.nan)}
