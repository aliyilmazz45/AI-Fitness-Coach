"""Live frame evidence boundary; source-video/rep research models stay separate.

Providers must declare live acceptance, frame units and per-channel joint needs.
This module does not turn visibility into correct form or invent error rules.
"""
from dataclasses import dataclass
import math
import numpy as np

from ai_fitness_coach.features.quality import JOINT_INDEX
from ai_fitness_coach.analysis.repetitions import FormEvidence


@dataclass(frozen=True)
class FormIssue:
    code: str
    message: str
    joints: tuple

    def __post_init__(self):
        if not self.code or not self.message or not self.joints or any(j not in JOINT_INDEX for j in self.joints):
            raise ValueError('A localized issue requires a code, explanation and known joints')


@dataclass(frozen=True)
class FrameFormPrediction:
    exercise_id: str
    timestamp_s: float
    channel: str
    evidence: FormEvidence
    issues: tuple = ()

    def __post_init__(self):
        if not math.isfinite(self.timestamp_s) or self.evidence.unit != 'frame':
            raise ValueError('Live feedback accepts finite current-frame evidence only')
        if self.issues and self.evidence.label != 'incorrect':
            raise ValueError('Only supported incorrect evidence can explain a localized error')
        if any(not isinstance(i, FormIssue) for i in self.issues):
            raise ValueError('Invalid localized issue')


def observed_joints(image, world, threshold):
    """Joint evidence needs both actual world geometry and visible image points."""
    if not math.isfinite(threshold) or not 0 < threshold <= 1:
        raise ValueError('Invalid joint visibility threshold')
    if image is None or world is None:
        return np.zeros(33, dtype=bool)
    p, w = np.asarray(image), np.asarray(world)
    if p.shape != (33, 4) or w.shape != (33, 4):
        raise ValueError('Expected separate image and world Pose33 arrays')
    return (np.isfinite(p).all(axis=1) & np.isfinite(w).all(axis=1)
            & (p[:, 3] >= threshold) & (p[:, 3] <= 1)
            & (w[:, 3] >= threshold) & (w[:, 3] <= 1)
            & (p[:, :2] >= 0).all(axis=1) & (p[:, :2] <= 1).all(axis=1))


def unknown_feedback(reason, *, missing=()):
    messages = {
        'provider_unavailable': 'Form belirsiz • Doğru/hatalı değerlendirme henüz doğrulanmadı.',
        'unsupported_exercise': 'Form belirsiz • Bu hareket için doğrulanmış form değerlendirmesi yok.',
        'preparation': 'Form belirsiz • Kadraj ve hazırlık tamamlanmalı.',
        'missing_joints': 'Form ölçülemiyor • Gerekli eklemleri kameraya göster.',
        'low_confidence': 'Form belirsiz • Karar için yeterli güven yok.',
        'stabilizing': 'Form belirsiz • Ölçümün kararlı olması bekleniyor.',
        'source_clock': 'Form ölçülemiyor • Kaynak zamanı güvenilir değil.',
        'source_ended': 'Form değerlendirmesi durduruldu.',
        'stale_display': 'Form ölçülemiyor • Güncel görüntü bekleniyor.',
    }
    return dict(label='unknown', reason=reason, message=messages[reason],
                issues=(), highlight_joints=(), missing_joints=tuple(missing), by_channel={})


class FormFeedbackMonitor:
    """Conservative adapter for an explicitly accepted future frame provider.

    All current research checkpoints have no live acceptance. Passing one here
    fails at construction instead of misrepresenting its annotation unit.
    A provider has runtime_activation_allowed=True, output_unit='frame',
    coordinate_space='world_xyz', and profiles[exercise][channel]=joint names.
    predict_frame returns fresh FrameFormPrediction objects for those channels.
    """
    def __init__(self, provider=None, *, stability_s=.15, max_gap_s=.35, minimum_confidence=.7):
        if not all(math.isfinite(v) for v in (stability_s, max_gap_s, minimum_confidence)):
            raise ValueError('Nonfinite form feedback settings')
        if stability_s < 0 or max_gap_s <= 0 or not 0 < minimum_confidence <= 1:
            raise ValueError('Invalid form feedback settings')
        if provider is not None:
            if (getattr(provider, 'runtime_activation_allowed', False) is not True
                    or getattr(provider, 'output_unit', None) != 'frame'
                    or getattr(provider, 'coordinate_space', None) != 'world_xyz'
                    or not callable(getattr(provider, 'predict_frame', None))):
                raise ValueError('Provider requires explicit live frame/domain acceptance')
            for exercise, channels in provider.profiles.items():
                if exercise not in {f'E{i:02d}' for i in range(1,14)} or not channels:
                    raise ValueError('Provider profile outside the 13-exercise catalog')
                for names in channels.values():
                    if not names or any(n not in JOINT_INDEX for n in names):
                        raise ValueError('Each form channel needs explicit known joints')
        self.provider = provider
        self.stability_s, self.max_gap_s = stability_s, max_gap_s
        self.minimum_confidence = minimum_confidence
        self.reset()

    def reset(self):
        self.last_time = None
        self.context = None
        self.candidates = {}

    def update(self, exercise_id, image, world, now_s, *, channels, measurement_allowed, reset_measurements=False, visibility=.7):
        if now_s is None:
            self.reset()
            return unknown_feedback('source_clock'), {}
        if not math.isfinite(now_s) or (self.last_time is not None and now_s <= self.last_time):
            raise ValueError('Form timestamps must strictly increase')
        gap = self.last_time is not None and now_s-self.last_time > self.max_gap_s
        self.last_time = now_s
        if self.context != exercise_id or gap or reset_measurements or not measurement_allowed:
            self.candidates.clear()
        self.context = exercise_id
        if not measurement_allowed or gap or reset_measurements:
            return unknown_feedback('preparation'), {}
        if self.provider is None:
            return unknown_feedback('provider_unavailable'), {}
        profile = self.provider.profiles.get(exercise_id)
        if profile is None:
            return unknown_feedback('unsupported_exercise'), {}
        if set(profile) != set(channels):
            raise ValueError('Form channels must match counter routing without broadcasting')
        valid = observed_joints(image, world, visibility)
        eligible = [c for c, names in profile.items() if all(valid[JOINT_INDEX[n]] for n in names)]
        predictions = self.provider.predict_frame(exercise_id, image, world, now_s, channels=tuple(eligible)) if eligible else ()
        predictions = tuple(predictions)
        if any(not isinstance(p, FrameFormPrediction) for p in predictions):
            raise ValueError('Provider must return typed current-frame predictions')
        if len({p.channel for p in predictions}) != len(predictions):
            raise ValueError('Duplicate form channel')
        results = {}
        for p in predictions:
            if p.exercise_id != exercise_id or p.channel not in eligible or abs(p.timestamp_s-now_s) > 1e-8:
                raise ValueError('Stale, cross-exercise or unobservable form evidence')
            if any(set(i.joints)-set(profile[p.channel]) for i in p.issues):
                raise ValueError('Issue joints must belong to the observed evidence chain')
            results[p.channel] = p
        evidence, issues, reasons, missing = {}, [], [], set()
        for channel, names in profile.items():
            p = results.get(channel)
            absent = [n for n in names if not valid[JOINT_INDEX[n]]]
            if absent or p is None or p.evidence.label == 'unknown' or p.evidence.confidence < self.minimum_confidence:
                self.candidates.pop(channel, None)
                reasons.append('missing_joints' if absent else 'low_confidence')
                missing.update(absent)
                continue
            # Error identity changes must dwell again; no stale localized warning.
            key = (p.evidence.label, p.evidence.method, tuple((i.code, i.message, i.joints) for i in p.issues))
            previous = self.candidates.get(channel)
            since = previous[1] if previous is not None and previous[0] == key else now_s
            self.candidates[channel] = (key, since)
            if now_s-since < self.stability_s:
                reasons.append('stabilizing')
                continue
            evidence[channel] = p.evidence
            issues.extend(p.issues)
        label = ('incorrect' if any(e.label == 'incorrect' for e in evidence.values()) else
                 'correct' if len(evidence) == len(profile) else 'unknown')
        if label == 'unknown':
            reason = 'missing_joints' if missing else 'low_confidence' if 'low_confidence' in reasons else 'stabilizing'
            feedback = unknown_feedback(reason, missing=sorted(missing))
        else:
            feedback = dict(label=label, reason='accepted_frame_evidence',
                            message='Form uygun.' if label == 'correct' else 'Formunu kontrol et.',
                            issues=tuple(dict(code=i.code, message=i.message, joints=i.joints) for i in issues),
                            highlight_joints=tuple(sorted({n for i in issues for n in i.joints})),
                            missing_joints=tuple(sorted(missing)), by_channel={})
        feedback['by_channel'] = {c: e.label for c,e in evidence.items()}
        return feedback, evidence
