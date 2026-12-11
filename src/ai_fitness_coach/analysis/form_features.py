"""Interpretable biomechanical features for repetition/set form models (D79).

Same code for offline training and the live worker (no train/serve skew).
Per frame we compute named joint-angle / body-line signals from MediaPipe world
landmarks (T,33,4). A repetition (or a whole Seven video = "set") is summarised
by min/max/mean/range of every signal plus its duration. Left/right signals
are canonicalised to active/passive side (the side moving more), so a model
trained on right-arm reps also applies to left-arm reps without side metadata.
"""
import numpy as np

from ai_fitness_coach.analysis.rep_signals import (L_ANKLE, L_ELBOW, L_HIP, L_KNEE, L_SHOULDER, L_WRIST,
                                                   R_ANKLE, R_ELBOW, R_HIP, R_KNEE, R_SHOULDER, R_WRIST)

SIGNALS = [
    "knee_angle_A", "knee_angle_P", "hip_angle_A", "hip_angle_P", "elbow_angle_A", "elbow_angle_P",
    "arm_elevation_A", "arm_elevation_P", "leg_elevation_A", "leg_elevation_P", "wrist_height_A", "wrist_height_P",
    "trunk_lateral", "trunk_vertical_angle", "body_line_angle", "knee_ankle_width_ratio",
    "wrist_shoulder_width_ratio", "elbow_shoulder_width_ratio",
]
PAIRS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11)]
# D80 error-specific signals (REHAB26 error types: elevated shoulder, head to side,
# arm forward / to side, lifted heels, torso rotation / forward) and camera view.
# Kept separate from SIGNALS because the D79 live recogniser uses only SIGNALS.
EXTRA_SIGNALS = [
    "shoulder_elevation_A", "shoulder_elevation_P", "arm_forward_A", "arm_forward_P",
    "arm_outward_A", "arm_outward_P", "heel_lift_A", "heel_lift_P",
    "head_lateral", "torso_rotation", "trunk_forward", "view_yaw",
]
FORM_SIGNALS = SIGNALS + EXTRA_SIGNALS
_E = len(SIGNALS)
FORM_PAIRS = PAIRS + [(_E + 0, _E + 1), (_E + 2, _E + 3), (_E + 4, _E + 5), (_E + 6, _E + 7)]
SIGNED_LATERAL = (12, _E + 8)  # change sign when the active side is swapped
PRIMARY = {"E01": 0, "E02": 4, "E03": 4, "E04": 10, "E05": 4, "E06": 4, "E07": 12, "E08": 4, "E09": 0,
           "E10": 6, "E11": 8, "E12": 4, "E13": 6}
STATS = ["min", "max", "mean", "range"]
REP_FEATURES = [f"{s}:{k}" for s in FORM_SIGNALS for k in STATS] + ["duration_s"]

TURKISH = {
    "knee_angle": "diz açısı", "hip_angle": "kalça açısı", "elbow_angle": "dirsek açısı",
    "arm_elevation": "kol kalkış açısı", "leg_elevation": "bacak açılma açısı", "wrist_height": "bilek yüksekliği",
    "trunk_lateral": "gövde yana eğimi", "trunk_vertical_angle": "gövdenin dikeyden sapması",
    "body_line_angle": "omuz-kalça-ayak bileği çizgisi", "knee_ankle_width_ratio": "diz/ayak bileği genişlik oranı",
    "wrist_shoulder_width_ratio": "bilek/omuz genişlik oranı", "elbow_shoulder_width_ratio": "dirsek/omuz genişlik oranı",
    "duration_s": "tekrar süresi",
    "shoulder_elevation": "omuz yüksekliği (omuz-kulak mesafesi)", "arm_forward": "kolun öne/arkaya açısı",
    "arm_outward": "kolun yana açılması", "heel_lift": "topuk kalkması", "head_lateral": "başın yana eğilmesi",
    "torso_rotation": "gövde dönmesi", "trunk_forward": "gövdenin öne eğilmesi", "view_yaw": "kameraya göre duruş açısı",
}
STAT_TR = {"min": "en düşük", "max": "en yüksek", "mean": "ortalama", "range": "hareket aralığı"}


def feature_label(name):
    if name == "duration_s":
        return TURKISH[name]
    signal, stat = name.split(":")
    base, side = (signal[:-2], signal[-1]) if signal[-2:] in {"_A", "_P"} else (signal, None)
    text = f"{TURKISH.get(base, base)} {STAT_TR.get(stat, stat)}"
    return text + (" (hareketli taraf)" if side == "A" else " (diğer taraf)" if side == "P" else "")


def _n(v):
    return np.linalg.norm(v, axis=-1)


def _ang(u, v):
    den = _n(u) * _n(v)
    return np.degrees(np.arccos(np.clip(np.sum(u * v, axis=-1) / np.maximum(den, 1e-9), -1, 1)))


def frame_signals(world, visibility_threshold=0.3):
    """(T,33,4) -> (T,18) raw left/right ordered signals (NaN when not visible)."""
    w = np.asarray(world, dtype=np.float64)
    if w.ndim == 2:
        w = w[None]
    xyz, vis = w[..., :3].copy(), w[..., 3]
    xyz[~(vis >= visibility_threshold)] = np.nan
    p = lambda j: xyz[:, j]  # noqa: E731
    sh_mid, hip_mid = (p(L_SHOULDER) + p(R_SHOULDER)) / 2, (p(L_HIP) + p(R_HIP)) / 2
    trunk_down = hip_mid - sh_mid
    tl = _n(trunk_down)
    out = np.full((len(w), len(SIGNALS)), np.nan)
    for k, (s, e, wr, h, kn, an) in enumerate([(L_SHOULDER, L_ELBOW, L_WRIST, L_HIP, L_KNEE, L_ANKLE),
                                                (R_SHOULDER, R_ELBOW, R_WRIST, R_HIP, R_KNEE, R_ANKLE)]):
        out[:, 0 + k] = _ang(p(h) - p(kn), p(an) - p(kn))
        out[:, 2 + k] = _ang(p(s) - p(h), p(kn) - p(h))
        out[:, 4 + k] = _ang(p(s) - p(e), p(wr) - p(e))
        out[:, 6 + k] = _ang(p(e) - p(s), trunk_down)
        out[:, 8 + k] = _ang(p(kn) - p(h), trunk_down)
        out[:, 10 + k] = np.sum((p(wr) - p(s)) * (-trunk_down), axis=-1) / np.maximum(tl, 1e-9) ** 2
    pelvis = p(R_HIP) - p(L_HIP)
    up = -trunk_down
    out[:, 12] = np.degrees(np.arcsin(np.clip(np.sum(up * pelvis, -1) / np.maximum(_n(up) * _n(pelvis), 1e-9), -1, 1)))
    out[:, 13] = _ang(up, np.array([0.0, -1.0, 0.0]))
    ankle_mid = (p(L_ANKLE) + p(R_ANKLE)) / 2
    out[:, 14] = _ang(sh_mid - hip_mid, ankle_mid - hip_mid)
    shoulder_w = _n(p(L_SHOULDER) - p(R_SHOULDER))
    out[:, 15] = _n(p(L_KNEE) - p(R_KNEE)) / np.maximum(_n(p(L_ANKLE) - p(R_ANKLE)), 1e-3)
    out[:, 16] = _n(p(L_WRIST) - p(R_WRIST)) / np.maximum(shoulder_w, 1e-3)
    out[:, 17] = _n(p(L_ELBOW) - p(R_ELBOW)) / np.maximum(shoulder_w, 1e-3)
    out[~np.isfinite(out)] = np.nan
    return out


NOSE, L_EAR, R_EAR, L_HEEL, R_HEEL, L_FOOT, R_FOOT = 0, 7, 8, 29, 30, 31, 32


def _unit(v):
    return v / np.maximum(_n(v), 1e-9)[..., None]


def extra_signals(world, visibility_threshold=0.3):
    """(T,33,4) -> (T,len(EXTRA_SIGNALS)) left/right ordered error signals (NaN when not visible).

    Body frame from world landmarks: up = hip_mid->shoulder_mid, lateral = left->right
    shoulder, forward = up x lateral (towards where the chest faces). MediaPipe world
    axes follow the camera, so the horizontal angle of `forward` to -z is the view yaw.
    """
    w = np.asarray(world, dtype=np.float64)
    if w.ndim == 2:
        w = w[None]
    xyz, vis = w[..., :3].copy(), w[..., 3]
    xyz[~(vis >= visibility_threshold)] = np.nan
    p = lambda j: xyz[:, j]  # noqa: E731
    sh_l, sh_r = p(L_SHOULDER), p(R_SHOULDER)
    sh_mid, hip_mid = (sh_l + sh_r) / 2, (p(L_HIP) + p(R_HIP)) / 2
    up_raw = sh_mid - hip_mid
    tl = np.maximum(_n(up_raw), 1e-9)
    up, lateral = _unit(up_raw), _unit(sh_r - sh_l)
    forward = _unit(np.cross(up, lateral))
    shoulder_w = np.maximum(_n(sh_r - sh_l), 1e-3)
    out = np.full((len(w), len(EXTRA_SIGNALS)), np.nan)
    for k, (s, e, ear, heel, foot, outward) in enumerate([(L_SHOULDER, L_ELBOW, L_EAR, L_HEEL, L_FOOT, -lateral),
                                                           (R_SHOULDER, R_ELBOW, R_EAR, R_HEEL, R_FOOT, lateral)]):
        out[:, 0 + k] = np.sum((p(ear) - p(s)) * up, -1) / shoulder_w
        arm = _unit(p(e) - p(s))
        out[:, 2 + k] = np.degrees(np.arcsin(np.clip(np.sum(arm * forward, -1), -1, 1)))
        out[:, 4 + k] = np.degrees(np.arcsin(np.clip(np.sum(arm * outward, -1), -1, 1)))
        out[:, 6 + k] = np.sum((p(heel) - p(foot)) * up, -1) / tl
    ear_mid = (p(L_EAR) + p(R_EAR)) / 2
    out[:, 8] = np.sum((ear_mid - sh_mid) * lateral, -1) / shoulder_w
    hip_line = p(R_HIP) - p(L_HIP)
    proj = lambda v: v - np.sum(v * up, -1)[..., None] * up  # noqa: E731
    out[:, 9] = _ang(proj(sh_r - sh_l), proj(hip_line))
    horizontal_forward = forward * np.array([1.0, 0.0, 1.0])
    out[:, 10] = np.degrees(np.arcsin(np.clip(np.sum(up * _unit(horizontal_forward), -1), -1, 1)))
    out[:, 11] = np.degrees(np.arccos(np.clip(np.abs(-horizontal_forward[:, 2]) / np.maximum(_n(horizontal_forward), 1e-9), 0, 1)))
    out[~np.isfinite(out)] = np.nan
    return out


def form_signals(world, visibility_threshold=0.3):
    """(T,33,4) -> (T,len(FORM_SIGNALS)): D79 signals followed by the D80 error signals."""
    return np.hstack([frame_signals(world, visibility_threshold), extra_signals(world, visibility_threshold)])


def _canonical(segment, exercise_id):
    """Order pairs as active/passive using the primary signal's range."""
    primary = PRIMARY[exercise_id]
    pair = next((pr for pr in PAIRS if primary in pr), None)
    seg = segment.copy()
    if pair is None:
        return seg
    a, b = pair

    def rng(col):
        x = seg[:, col][np.isfinite(seg[:, col])]
        return float(x.max() - x.min()) if len(x) >= 2 else -1.0
    if rng(b) > rng(a):
        pairs = FORM_PAIRS if seg.shape[1] == len(FORM_SIGNALS) else PAIRS
        for i, j in pairs:
            seg[:, [i, j]] = seg[:, [j, i]]
        for col in SIGNED_LATERAL:
            if col < seg.shape[1]:
                seg[:, col] = -seg[:, col]
    return seg


def summarize(segment, exercise_id, duration_s):
    """(n,len(FORM_SIGNALS)) signals of one rep/set -> feature vector (len(REP_FEATURES),)."""
    seg = _canonical(np.asarray(segment, dtype=float), exercise_id)
    feats = []
    for c in range(seg.shape[1]):
        x = seg[:, c][np.isfinite(seg[:, c])]
        if len(x) < 3:
            feats += [np.nan] * 4
            continue
        lo, hi = np.percentile(x, [5, 95])
        feats += [lo, hi, float(np.mean(x)), hi - lo]
    feats.append(float(duration_s))
    return np.asarray(feats, dtype=float)
