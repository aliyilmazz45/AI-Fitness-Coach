"""Live repetition coach: adaptive counter + per-repetition/set form (D79).

The worker calls update(world, t) once per processed frame. Counting uses the
adaptive counter (rep_signals + adaptive_counter); each completed repetition is
assessed by the D79 form model on the frames between its start and completion
(repetition unit) or on the set so far (set unit, E02-E07). Unmeasurable form
stays 'unknown', so total = correct + incorrect + unknown always holds.
"""
from collections import deque
import json
import logging
from pathlib import Path

import numpy as np

from ai_fitness_coach.analysis.adaptive_counter import AdaptiveCounterSettings, AdaptiveRepCounter
from ai_fitness_coach.analysis.form_features import FORM_SIGNALS, REP_FEATURES, _canonical, form_signals, summarize
from ai_fitness_coach.analysis.form_sequence import SequenceFormModel, resample_segment
from ai_fitness_coach.analysis.rep_form import FormModelBank
from ai_fitness_coach.analysis.rep_signals import exercise_channels

ROOT = Path(__file__).resolve().parents[3]
BUFFER_S = 180.0
JOINTS_BY_SIGNAL = {
    "knee_angle": ("hip", "knee", "ankle"), "hip_angle": ("shoulder", "hip", "knee"),
    "elbow_angle": ("shoulder", "elbow", "wrist"), "arm_elevation": ("shoulder", "elbow", "hip"),
    "leg_elevation": ("hip", "knee"), "wrist_height": ("shoulder", "wrist"),
    "trunk_lateral": ("shoulder", "hip"), "trunk_vertical_angle": ("shoulder", "hip"),
    "body_line_angle": ("shoulder", "hip", "ankle"), "knee_ankle_width_ratio": ("knee", "ankle"),
    "wrist_shoulder_width_ratio": ("wrist", "shoulder"), "elbow_shoulder_width_ratio": ("elbow", "shoulder"),
    "shoulder_elevation": ("ear", "shoulder"), "arm_forward": ("shoulder", "elbow"), "arm_outward": ("shoulder", "elbow"),
    "heel_lift": ("heel", "foot_index"), "head_lateral": ("ear", "shoulder"), "torso_rotation": ("shoulder", "hip"),
    "trunk_forward": ("shoulder", "hip"),
}


def load_counter_settings(root=None):
    path = Path(root or ROOT) / "configs/adaptive_counter.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != "adaptive_counter_config_v1":
        raise ValueError("Unsupported adaptive counter config")
    return AdaptiveCounterSettings(**data["settings"]), data


def highlight_for(feature_name):
    if not feature_name or feature_name == "duration_s":
        return ()
    signal = feature_name.split(":")[0]
    base = signal[:-2] if signal[-2:] in {"_A", "_P"} else signal
    parts = JOINTS_BY_SIGNAL.get(base, ())
    return tuple(f"{side}_{p}" for side in ("left", "right") for p in parts)


class LiveRepCoach:
    def __init__(self, exercise_id, *, settings=None, form_bank=None, root=None, sequence_model=None,
                 view_requirements=None):
        self.exercise_id = exercise_id
        if settings is None:
            settings, _ = load_counter_settings(root)
        self.settings = settings
        self.counter = AdaptiveRepCounter(exercise_id, settings)
        self.form_model = form_bank.for_exercise(exercise_id) if form_bank is not None else None
        self.sequence_model = sequence_model if (sequence_model is not None and self.form_model is not None
                                                 and self.form_model.unit == "repetition"
                                                 and sequence_model.mode_for(exercise_id) != "features") else None
        self.buffer = deque()
        req = (view_requirements if view_requirements is not None else load_view_requirements(root)).get(exercise_id, {})
        self.allowed_yaw = tuple(req["allowed_yaw_deg"]) if req.get("restricted") else None
        self.view_guidance = req.get("guidance") if req.get("restricted") else None
        self.set_start_s = None
        self.feedback = None
        self.last_t = None

    def interrupt(self):
        self.counter.interrupt()

    def update(self, world, t):
        if self.last_t is not None and t <= self.last_t:
            return []
        self.last_t = t
        values = {}
        if world is not None:
            w = np.asarray(world, dtype=np.float64)[None]
            channels = exercise_channels(self.exercise_id, w, visibility_threshold=self.settings.visibility_threshold)
            values = {k: (None if not np.isfinite(v[0]) else float(v[0])) for k, v in channels.items()}
            self.buffer.append((t, form_signals(w)[0]))
            while self.buffer and t - self.buffer[0][0] > BUFFER_S:
                self.buffer.popleft()
        events = self.counter.update(values, t)
        for event in events:
            self._assess(event)
        return events

    def _segment(self, start, stop):
        rows = [s for (ts, s) in self.buffer if start <= ts <= stop]
        return np.vstack(rows) if rows else np.empty((0, len(FORM_SIGNALS)))

    def _assess(self, event):
        if self.set_start_s is None:
            self.set_start_s = event.started_s
        if self.form_model is None:
            event.form, event.form_reason = "unknown", "Bu hareket için form modeli yok."
            self.feedback = self._message(event, None)
            return
        if self.form_model.unit == "repetition":
            seg = self._segment(event.started_s - 0.3, event.completed_s + 0.05)
        else:
            seg = self._segment(self.set_start_s - 0.3, event.completed_s + 0.05)
        if len(seg) < 5:
            event.form, event.form_reason = "unknown", "Tekrar boyunca yeterli ölçüm yok."
            self.feedback = self._message(event, None)
            return
        if self.allowed_yaw is not None:
            yaw = seg[:, VIEW_YAW_COLUMN]
            yaw = yaw[np.isfinite(yaw)]
            lo, hi = self.allowed_yaw
            if len(yaw) == 0 or not lo <= float(np.mean(yaw)) <= hi:
                event.form = "unknown"
                event.form_reason = f"Kamera açısı bu hareketin formu için uygun değil; {self.view_guidance}."
                self.feedback = self._message(event, None)
                self.feedback["reason"] = "view_unmeasurable"
                return
        full = dict(zip(REP_FEATURES, summarize(seg, self.exercise_id, event.completed_s - event.started_s)))
        try:
            override = None
            if self.sequence_model is not None:
                p_seq = self.sequence_model.probability(resample_segment(_canonical(seg, self.exercise_id)), self.exercise_id)
                override = ("sequence", p_seq)
            result = self.form_model.predict([full[name] for name in self.form_model.features],
                                             sequence_probability=override[1] if override else None,
                                             sequence_mode=self.sequence_model.mode_for(self.exercise_id) if override else None)
        except Exception:  # never let a form failure stop counting
            logging.exception("Form model failed")
            result = dict(label="unknown", explanation="Form modeli çalıştırılamadı.", top_feature=None, unit="repetition")
        event.form, event.form_reason = result["label"], result["explanation"]
        self.feedback = self._message(event, result)

    def _message(self, event, result):
        names = {"correct": "Doğru form", "incorrect": "Hatalı form", "unknown": "Form belirsiz"}
        unit_note = " (set düzeyi değerlendirme)" if result and result.get("unit") == "set" else ""
        text = f"Tekrar {event.index}: {names[event.form]}{unit_note}"
        issues = ()
        if event.form_reason:
            issues = (dict(message=event.form_reason, joints=highlight_for(result.get("top_feature") if result else None)),)
        return dict(label=event.form, reason="repetition_model" if result else "unavailable", message=text,
                    issues=issues, highlight_joints=issues[0]["joints"] if issues else (), missing_joints=(),
                    by_channel={}, probability_incorrect=result.get("probability_incorrect") if result else None)

    def summary(self):
        s = self.counter.summary()
        return dict(available=True, total=s["total"], correct=s["correct"], incorrect=s["incorrect"],
                    unknown=s["unknown"], partial=0, by_side=s["by_side"], phase=self.counter.phase_progress())


VIEW_YAW_COLUMN = FORM_SIGNALS.index("view_yaw")


def load_view_requirements(root=None):
    """D81 per-exercise camera-angle requirement for form (configs/form_view_requirements.json)."""
    try:
        path = Path(root or ROOT) / "configs/form_view_requirements.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("schema") != "form_view_requirements_v1":
            raise ValueError("Unsupported view requirement config")
        return data["exercises"]
    except Exception:
        logging.exception("View requirements could not be loaded; form is assessed from every view")
        return {}


def load_sequence_model(root=None):
    try:
        path = Path(root or ROOT) / "models/rep_form_d79/form_sequence.json"
        return SequenceFormModel(path) if path.exists() else None
    except Exception:
        logging.exception("Sequence form model could not be loaded; feature model is used alone")
        return None


def load_form_bank(root=None):
    try:
        path = Path(root or ROOT) / "models/rep_form_d79/form_models.json"
        return FormModelBank(path) if path.exists() else None
    except Exception:
        logging.exception("Form model bank could not be loaded; form stays unknown")
        return None
