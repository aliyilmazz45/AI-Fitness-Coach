"""Live exercise recognition on sliding windows (D79), numpy-only runtime.

The D74 CNN needs PyTorch and whole source units, so it cannot run in the live
worker. This window model uses the same biomechanical frame signals as the
form models: a 3 s window -> side-agnostic statistics -> 13-class model trained
offline (scripts/train_live_recognition.py). Rest / unknown handling:
* 'rest'    : no body signal moves more than REST_RANGE (no exercise motion),
* 'unknown' : smoothed top probability below the acceptance threshold.
"""
from collections import deque
import json
import math
from pathlib import Path

import numpy as np

from ai_fitness_coach.analysis.form_features import PAIRS, SIGNALS, frame_signals

WINDOW_S = 3.0
STEP_S = 0.5
MOTION_COLUMNS = [0, 1, 4, 5, 6, 7, 8, 9, 12]       # knee, elbow, arm/leg elevation, trunk lateral (degrees)
REST_RANGE_DEG = 12.0
DEFAULT_PATH = Path(__file__).resolve().parents[3] / "models/live_recognition_d79/model.json"


def window_features(segment):
    """(n,18) frame signals -> side-agnostic feature vector."""
    seg = np.asarray(segment, float).copy()
    stats = np.full((seg.shape[1], 5), np.nan)
    for c in range(seg.shape[1]):
        x = seg[:, c][np.isfinite(seg[:, c])]
        if len(x) >= 3:
            lo, hi = np.percentile(x, [5, 95])
            stats[c] = [lo, hi, x.mean(), hi - lo, np.mean(np.abs(np.diff(x)))]
    for a, b in PAIRS:  # order each L/R pair by range: active side first
        if np.nan_to_num(stats[b, 3], nan=-1) > np.nan_to_num(stats[a, 3], nan=-1):
            stats[[a, b]] = stats[[b, a]]
    stats[12, [0, 1, 2]] = np.abs(stats[12, [0, 1, 2]])
    return stats.ravel()


FEATURE_NAMES = [f"{s}:{k}" for s in SIGNALS for k in ("p5", "p95", "mean", "range", "mean_abs_step")]


def motion_range(segment):
    seg = np.asarray(segment, float)[:, MOTION_COLUMNS]
    ranges = [np.nanpercentile(c[np.isfinite(c)], 95) - np.nanpercentile(c[np.isfinite(c)], 5)
              for c in seg.T if np.isfinite(c).sum() >= 3]
    return max(ranges) if ranges else 0.0


class WindowRecognizer:
    def __init__(self, path=None):
        data = json.loads(Path(path or DEFAULT_PATH).read_text(encoding="utf-8"))
        if data.get("schema") != "live_recognition_d79_v1":
            raise ValueError("Unsupported recognition model")
        self.classes = data["classes"]
        m = data["model"]
        self.median, self.mean, self.std = (np.asarray(m[k], float) for k in ("median", "mean", "std"))
        self.coef, self.intercept = np.asarray(m["coef"], float), np.asarray(m["intercept"], float)
        self.accept = float(data["accept_probability"])

    def probabilities(self, features):
        x = np.asarray(features, float)
        z = np.clip((np.where(np.isnan(x), self.median, x) - self.mean) / self.std, -6, 6)
        logits = self.coef @ z + self.intercept
        logits -= logits.max()
        p = np.exp(logits)
        return p / p.sum()


class LiveRecognizer:
    """Causal state: buffer -> every STEP_S classify last WINDOW_S -> EMA."""

    def __init__(self, model=None, ema_tau_s=1.5, stable_s=2.0):
        self.model = model or WindowRecognizer()
        self.ema_tau_s, self.stable_s = ema_tau_s, stable_s
        self.buffer = deque()
        self.smoothed = None
        self.last_step = None
        self.candidate, self.candidate_since = None, None
        self.state = dict(label="unknown", exercise_id=None, probability=None, reason="warming_up")

    def update(self, world, t):
        if world is not None:
            self.buffer.append((t, frame_signals(np.asarray(world, float)[None])[0]))
        while self.buffer and t - self.buffer[0][0] > WINDOW_S:
            self.buffer.popleft()
        if self.last_step is not None and t - self.last_step < STEP_S:
            return self.state
        self.last_step = t
        if len(self.buffer) < 10 or self.buffer[-1][0] - self.buffer[0][0] < WINDOW_S * 0.8:
            self.state = dict(label="unknown", exercise_id=None, probability=None, reason="not_enough_pose")
            self.smoothed, self.candidate = None, None
            return self.state
        seg = np.vstack([s for _, s in self.buffer])
        if motion_range(seg) < REST_RANGE_DEG:
            self.state = dict(label="rest", exercise_id=None, probability=None, reason="no_exercise_motion")
            self.candidate = None
            return self.state
        p = self.model.probabilities(window_features(seg))
        alpha = 1 - math.exp(-STEP_S / self.ema_tau_s)
        self.smoothed = p if self.smoothed is None else self.smoothed + alpha * (p - self.smoothed)
        k = int(np.argmax(self.smoothed)); prob = float(self.smoothed[k])
        if prob < self.model.accept:
            self.candidate = None
            self.state = dict(label="unknown", exercise_id=None, probability=prob, reason="low_confidence")
            return self.state
        eid = self.model.classes[k]
        if eid != self.candidate:
            self.candidate, self.candidate_since = eid, t
        stable = t - self.candidate_since >= self.stable_s
        self.state = dict(label="recognized" if stable else "stabilizing", exercise_id=eid if stable else None,
                          candidate=eid, probability=prob, reason="model")
        return self.state
