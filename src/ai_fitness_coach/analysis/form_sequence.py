"""D80 temporal form network runtime (numpy only, no torch at runtime).

A small 1D-CNN reads one repetition as a fixed-length sequence of the
interpretable FORM_SIGNALS (active/passive canonicalised) plus a one-hot
exercise code and outputs P(incorrect). Weights are trained offline with
scripts/train_form_sequence.py and exported to JSON; this module only runs
the forward pass, so the live app keeps its torch-free environment.
"""
import json
from pathlib import Path

import numpy as np

SEQ_LEN = 32


def resample_segment(segment, length=SEQ_LEN):
    """(n,C) with NaNs -> (length,C) by linear interpolation per channel (NaN if <2 finite)."""
    seg = np.asarray(segment, dtype=float)
    out = np.full((length, seg.shape[1]), np.nan)
    if len(seg) == 0:
        return out
    src = np.linspace(0.0, 1.0, len(seg))
    dst = np.linspace(0.0, 1.0, length)
    for c in range(seg.shape[1]):
        ok = np.isfinite(seg[:, c])
        if ok.sum() >= 2:
            out[:, c] = np.interp(dst, src[ok], seg[ok, c])
    return out


def _conv1d(x, w, b, dilation=1):
    """x (C_in,T), w (C_out,C_in,K) 'same' padding -> (C_out,T)."""
    c_out, c_in, k = w.shape
    pad = dilation * (k - 1) // 2
    xp = np.pad(x, ((0, 0), (pad, pad)))
    t = x.shape[1]
    cols = np.stack([xp[:, i * dilation:i * dilation + t] for i in range(k)], axis=-1)  # (C_in,T,K)
    return np.einsum("oik,itk->ot", w, cols) + b[:, None]


class SequenceFormModel:
    def __init__(self, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("schema") != "form_sequence_d80_v1":
            raise ValueError("Unsupported sequence form model")
        self.exercises = data["exercises"]
        self.mean = np.asarray(data["mean"], float)
        self.std = np.asarray(data["std"], float)
        self.members = []
        for member in data["members"]:
            layers = [(np.asarray(layer["w"], float), np.asarray(layer["b"], float), int(layer["dilation"]))
                      for layer in member["conv"]]
            self.members.append((layers, np.asarray(member["head_w"], float), float(member["head_b"])))
        self.use_for = data.get("use_for", {})
        self.uncertain_band = tuple(data.get("uncertain_band", (0.4, 0.6)))

    def mode_for(self, exercise_id):
        """'features' (sequence net unused), 'cnn' or 'mean', decided on TRAIN-only CV."""
        return self.use_for.get(exercise_id, "features") if exercise_id in self.exercises else "features"

    def supports(self, exercise_id):
        return exercise_id in self.exercises

    def probability(self, sequence, exercise_id):
        x = (np.asarray(sequence, float) - self.mean) / self.std
        missing = ~np.isfinite(x)
        x = np.where(missing, 0.0, np.clip(x, -6, 6))
        onehot = np.zeros((len(x), len(self.exercises)))
        onehot[:, self.exercises.index(exercise_id)] = 1.0
        h = np.concatenate([x, missing.astype(float), onehot], axis=1).T  # (C,T)
        probs = []
        for layers, head_w, head_b in self.members:
            z = h
            for w, b, d in layers:
                z = np.maximum(_conv1d(z, w, b, d), 0.0)
            pooled = np.concatenate([z.mean(axis=1), z.max(axis=1)])
            probs.append(1.0 / (1.0 + np.exp(-float(pooled @ head_w + head_b))))
        return float(np.mean(probs))
