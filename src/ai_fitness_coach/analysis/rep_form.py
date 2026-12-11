"""Numpy-only runtime for the D79 interpretable form models.

Models are trained offline (scripts/train_rep_form.py, sklearn) and exported to
models/rep_form_d79/form_models.json. Two units are kept apart:
* 'repetition' models (E01, E08-E13; REHAB24/26 repetition labels) judge one
  counted repetition.
* 'set' models (E02-E07; Seven video labels) judge the set performed so far;
  every repetition then carries that set-level decision (unit='set').
Decision: p(incorrect) >= upper -> incorrect, <= lower -> correct, otherwise
uncertain. Explanations: logistic regression -> largest positive contribution;
gradient boosting -> largest deviation from correct TRAIN repetitions.
"""
import json
import math
from pathlib import Path

import numpy as np

from ai_fitness_coach.analysis.form_features import feature_label

DEFAULT_PATH = Path(__file__).resolve().parents[3] / "models/rep_form_d79/form_models.json"
REP_UNIT_EXERCISES = {"E01", "E08", "E09", "E10", "E11", "E12", "E13"}


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, x))))


class FormModel:
    def __init__(self, spec):
        self.spec = spec
        self.exercise_id, self.unit = spec["exercise_id"], spec["unit"]
        self.features = spec["features"]
        self.kind = spec["model"]["kind"]
        self.lower, self.upper = spec["uncertain_band"]
        self.ref_mean = np.asarray(spec["correct_reference_mean"], float)
        self.ref_std = np.asarray(spec["correct_reference_std"], float)
        m = spec["model"]
        if self.kind == "logistic_regression":
            self.median, self.mean, self.std = (np.asarray(m[k], float) for k in ("median", "mean", "std"))
            self.coef, self.intercept = np.asarray(m["coef"], float), float(m["intercept"])
        elif self.kind == "gradient_boosting":
            self.baseline, self.trees = float(m["baseline"]), m["trees"]
        else:
            raise ValueError("Unsupported form model kind")

    def _gb_raw(self, x):
        raw = self.baseline
        for t in self.trees:
            node = 0
            while not t["leaf"][node]:
                v = x[t["feature"][node]]
                if math.isnan(v):
                    node = t["left"][node] if t["missing_left"][node] else t["right"][node]
                else:
                    node = t["left"][node] if v <= t["threshold"][node] else t["right"][node]
            raw += t["value"][node]
        return raw

    def predict(self, features, sequence_probability=None, sequence_mode=None):
        """sequence_mode: None (feature model), 'cnn' (D80 temporal net decides) or 'mean' (average)."""
        x = np.asarray(features, float)
        if x.shape != (len(self.features),):
            raise ValueError("Feature vector does not match the model schema")
        finite_fraction = float(np.isfinite(x).mean())
        if finite_fraction < 0.6:
            return dict(label="unknown", probability_incorrect=None, reason="missing_joints",
                        explanation="Gerekli eklemler yeterince görünmüyor.", unit=self.unit)
        if self.kind == "logistic_regression":
            z = np.clip((np.where(np.isnan(x), self.median, x) - self.mean) / self.std, -6, 6)
            contrib = self.coef * z
            p = _sigmoid(float(contrib.sum() + self.intercept))
            order = np.argsort(-contrib)
        else:
            p = _sigmoid(self._gb_raw(x))
            dev = np.abs(np.nan_to_num((x - self.ref_mean) / self.ref_std))
            order = np.argsort(-dev)
        if sequence_probability is not None and sequence_mode in {"cnn", "mean"}:
            p = float(sequence_probability) if sequence_mode == "cnn" else 0.5 * (p + float(sequence_probability))
            dev = np.abs(np.nan_to_num((x - self.ref_mean) / self.ref_std))
            order = np.argsort(-dev)
        label = "incorrect" if p >= self.upper else "correct" if p <= self.lower else "unknown"
        # camera view (view_yaw) is context, never presented as the user's form error
        explainable = [int(i) for i in order if not self.features[int(i)].startswith("view_yaw")]
        top_i = explainable[0] if explainable else int(order[0])
        top = self.features[top_i]
        z_top = (x[top_i] - self.ref_mean[top_i]) / self.ref_std[top_i]
        direction = "yüksek" if z_top > 0 else "düşük"
        if label == "incorrect":
            explanation = f"En belirgin sapma: {feature_label(top)} doğru tekrarlara göre {direction}."
        elif label == "correct":
            explanation = "Ölçülen açılar doğru tekrar örüntüsüne yakın."
        else:
            explanation = "Model kararsız; tekrar belirsiz sayıldı."
        return dict(label=label, probability_incorrect=p, reason="model", explanation=explanation,
                    top_feature=top if label == "incorrect" else None, unit=self.unit)


class FormModelBank:
    def __init__(self, path=None):
        path = Path(path) if path else DEFAULT_PATH
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("schema") != "rep_form_models_d79_v1":
            raise ValueError("Unsupported form model file")
        self.models = {key: FormModel(spec) for key, spec in data["models"].items()}

    def for_exercise(self, exercise_id):
        unit = "repetition" if exercise_id in REP_UNIT_EXERCISES else "set"
        return self.models.get(f"{exercise_id}:{unit}")
