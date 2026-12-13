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
from ai_fitness_coach.analysis.rep_signals import exercise_channels, SPECS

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
        if data.get("schema") not in {"live_recognition_d79_v1", "recognition_counting_d82_v1"}:
            raise ValueError("Unsupported recognition model")
        self.classes = data["classes"]
        self.window_s = float(data.get('window_s', WINDOW_S))
        self.stable_s = float(data.get('stable_s', 2.0))
        if not 1 <= self.window_s <= 20:
            raise ValueError('Invalid recognition window')
        m = data["model"]
        self.median, self.mean, self.std = (np.asarray(m[k], float) for k in ("median", "mean", "std"))
        self.kind = m.get('kind', 'multinomial_logistic_regression')
        if self.kind == 'feature_mlp':
            self.layers = [(np.asarray(x['weight'], float), np.asarray(x['bias'], float)) for x in m['layers']]
        elif self.kind == 'multinomial_logistic_regression':
            self.coef, self.intercept = np.asarray(m["coef"], float), np.asarray(m["intercept"], float)
        else:
            raise ValueError('Unsupported recognition model kind')
        self.accept = float(data["accept_probability"])

    def probabilities(self, features):
        x = np.asarray(features, float)
        z = np.clip((np.where(np.isnan(x), self.median, x) - self.mean) / self.std, -6, 6)
        if self.kind == 'feature_mlp':
            for i, (weight, bias) in enumerate(self.layers):
                z = weight @ z + bias
                if i < len(self.layers) - 1:
                    z = z / (1 + np.exp(-np.clip(z, -60, 60)))  # SiLU
            logits = z
        else:
            logits = self.coef @ z + self.intercept
        logits -= logits.max()
        p = np.exp(logits)
        return p / p.sum()


class LiveRecognizer:
    """Causal state: buffer -> every STEP_S classify last WINDOW_S -> EMA."""

    def __init__(self, model=None, ema_tau_s=1.5, stable_s=None):
        self.model = model or WindowRecognizer()
        self.window_s = getattr(self.model, 'window_s', WINDOW_S)
        counter_config=json.loads((Path(__file__).resolve().parents[3]/'configs/adaptive_counter.json').read_text(encoding='utf-8'))['settings']
        self.extension_min_deg=SPECS['E13'].min_amplitude*float(counter_config['amplitude_scale'])
        self.extension_visibility=float(counter_config['visibility_threshold'])
        self.ema_tau_s = ema_tau_s
        self.stable_s = getattr(self.model, 'stable_s', 2.0) if stable_s is None else stable_s
        self.buffer = deque()
        self.extension_buffer = deque()
        self.smoothed = None
        self.last_step = None
        self.candidate, self.candidate_since = None, None
        self.state = dict(label="unknown", exercise_id=None, probability=None, reason="warming_up")
        self.last_t = None

    def update(self, world, t):
        signal = extension = None
        if world is not None:
            w=np.asarray(world,float)[None]
            signal=frame_signals(w)[0]
            channels=exercise_channels('E13',w,visibility_threshold=self.extension_visibility)
            extension=[float(v[0]) for v in channels.values()]
        return self.update_sample(signal,extension,t)

    def update_sample(self, signal, extension, t):
        """Same causal path with precomputed geometry for offline replay."""
        if self.last_t is not None and t <= self.last_t:
            return self.state
        gap = self.last_t is not None and t - self.last_t > 0.5
        self.last_t = t
        if signal is None or gap:
            self.buffer.clear()
            self.extension_buffer.clear()
            self.smoothed = self.candidate = self.last_step = None
            self.state = dict(label='unknown', exercise_id=None, probability=None, reason='pose_gap')
            if signal is None:
                return self.state
        if signal is not None:
            self.buffer.append((t,np.asarray(signal,float)))
            self.extension_buffer.append((t,extension))
        while self.buffer and t - self.buffer[0][0] > self.window_s:
            self.buffer.popleft()
        while self.extension_buffer and t-self.extension_buffer[0][0]>self.window_s:
            self.extension_buffer.popleft()
        if self.last_step is not None and t - self.last_step < STEP_S:
            return self.state
        self.last_step = t
        if len(self.buffer) < 10 or self.buffer[-1][0] - self.buffer[0][0] < self.window_s * 0.8:
            self.state = dict(label="unknown", exercise_id=None, probability=None, reason="not_enough_pose")
            self.smoothed, self.candidate = None, None
            return self.state
        seg = np.vstack([s for _, s in self.buffer])
        p = None
        if motion_range(seg) < REST_RANGE_DEG:
            # E13 uses sagittal wrist motion, not the large knee/elbow/upper-arm
            # excursions in the generic rest gate. Require both a confident E13
            # classification and the counter's actual minimum excursion (4deg).
            p = self.model.probabilities(window_features(seg))
            ext=np.asarray([x for _,x in self.extension_buffer],float)
            ranges=[float(np.percentile(c[np.isfinite(c)],95)-np.percentile(c[np.isfinite(c)],5))
                    for c in ext.T if np.isfinite(c).sum()>=3]
            active_extension=(self.model.classes[int(np.argmax(p))]=='E13' and float(p.max())>=self.model.accept
                              and max(ranges,default=0.)>=self.extension_min_deg)
            if not active_extension:
                self.state = dict(label="rest", exercise_id=None, probability=None, reason="no_exercise_motion")
                self.candidate = None
                self.smoothed = None
                return self.state
        if p is None:p = self.model.probabilities(window_features(seg))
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
