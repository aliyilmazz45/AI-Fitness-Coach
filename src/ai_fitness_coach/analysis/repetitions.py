"""Causal complete-cycle counting, independent of exercise/form classifiers.

Requires externally calibrated phase thresholds. Unknown form still counts;
video-level form labels are explicitly not repetition ground truth.
"""
from dataclasses import dataclass, replace
import math
from uuid import uuid4


@dataclass(frozen=True)
class CycleSettings:
    baseline_threshold: float
    target_threshold: float
    direction: int
    phase_hold_s: float = 0.12
    min_cycle_s: float = 0.6
    max_cycle_s: float = 12.0
    max_gap_s: float = 0.35
    min_partial_s: float = 0.2
    min_partial_excursion: float = 0.15
    min_signal_confidence: float = 0.7
    min_form_confidence: float = 0.7
    correct_form_coverage: float = 0.9
    incorrect_hold_s: float = 0.15

    def __post_init__(self):
        if not all(math.isfinite(v) for v in self.__dict__.values()):
            raise ValueError("Counter settings must be finite")
        if self.direction not in (-1, 1) or self.direction*self.baseline_threshold >= self.direction*self.target_threshold:
            raise ValueError("Threshold order must match direction and leave a hysteresis band")
        if (min(self.phase_hold_s,self.min_cycle_s,self.max_gap_s,self.min_partial_s,self.incorrect_hold_s) <= 0
                or self.max_cycle_s <= self.min_cycle_s):
            raise ValueError("Invalid cycle timing")
        for value in (self.min_partial_excursion,self.min_signal_confidence,self.min_form_confidence,self.correct_form_coverage):
            if not 0 < value <= 1: raise ValueError("Counter confidence/coverage must be in (0,1]")


@dataclass(frozen=True)
class FormEvidence:
    label: str
    confidence: float
    method: str
    unit: str = "frame"

    def __post_init__(self):
        if self.label not in {"correct","incorrect","unknown"}:
            raise ValueError("Unknown form label")
        if not math.isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError("Invalid form confidence")
        if self.unit not in {"frame","repetition"}:
            raise ValueError("Video-level labels cannot directly classify a repetition")
        if self.method not in {"model","geometric_rule","hybrid","unavailable"}:
            raise ValueError("Form method must identify supported model/rule evidence")
        if self.method == "unavailable" and self.label != "unknown":
            raise ValueError("Unavailable form must stay unknown")


@dataclass(frozen=True)
class Repetition:
    id: str
    side: str
    started_s: float
    completed_s: float
    form: str
    form_method: str


@dataclass(frozen=True)
class PartialCycle:
    side: str
    started_s: float
    stopped_s: float
    reason: str


class CycleCounter:
    """Baseline dwell -> excursion -> target dwell -> baseline dwell = one rep."""

    def __init__(self, settings, *, side="motion", event_prefix=None):
        self.settings = settings
        self.side = side
        self.event_prefix = event_prefix or uuid4().hex
        self.repetitions = []
        self.partials = []
        self.last_time = None
        self.clear_phase()

    def clear_phase(self):
        self.phase = "await_baseline"
        self.baseline_since = None
        self.target_since = None
        self.started = None
        self.peak = 0.0
        self.previous_form = "unknown"
        self.good_time = 0.0
        self.bad_streak = 0.0
        self.bad_confirmed = False
        self.form_methods = set()

    def _abort(self, now_s, reason):
        if (self.started is not None and now_s-self.started >= self.settings.min_partial_s
                and self.peak >= self.settings.min_partial_excursion):
            self.partials.append(PartialCycle(self.side,self.started,now_s,reason))
        self.clear_phase()

    def interrupt(self, now_s, reason="measurement_reset"):
        if not math.isfinite(now_s) or (self.last_time is not None and now_s < self.last_time):
            raise ValueError("Counter time must be monotonic and finite")
        self._abort(self.last_time if self.last_time is not None else now_s,reason)
        self.last_time = now_s

    def _form_label(self, evidence):
        if evidence is None: return "unknown"
        if evidence.unit != "frame":
            raise ValueError("Completed-repetition evidence must use resolve_form(rep_id, evidence)")
        if evidence.confidence < self.settings.min_form_confidence: return "unknown"
        if evidence.label != "unknown": self.form_methods.add(evidence.method)
        return evidence.label

    def update(self, value, now_s, *, confidence=1.0, measurement_allowed=True,
               reset_measurements=False, form=None):
        if not math.isfinite(now_s) or (self.last_time is not None and now_s <= self.last_time):
            raise ValueError("Signal timestamps must strictly increase")
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("Signal confidence must be in [0,1]")
        if form is not None and form.unit != "frame":
            raise ValueError("Frame updates cannot consume repetition/video form labels")
        previous_time = self.last_time
        self.last_time = now_s
        valid = value is not None and math.isfinite(value) and confidence >= self.settings.min_signal_confidence
        if reset_measurements or not measurement_allowed or not valid:
            self._abort(previous_time if previous_time is not None else now_s,
                        "measurement_reset" if reset_measurements else "unmeasurable")
            return None
        if previous_time is not None and now_s-previous_time > self.settings.max_gap_s:
            self._abort(previous_time,"frame_gap")
        directed = self.settings.direction*value
        low = self.settings.direction*self.settings.baseline_threshold
        high = self.settings.direction*self.settings.target_threshold
        baseline, target = directed <= low, directed >= high
        if baseline:
            if self.baseline_since is None: self.baseline_since = now_s
        else:
            self.baseline_since = None
        if self.phase == "await_baseline":
            if baseline and now_s-self.baseline_since >= self.settings.phase_hold_s:
                self.phase = "armed"
            return None
        if self.phase == "armed":
            if baseline: return None
            self.started = now_s
            self.phase = "outbound"
        elapsed = now_s-self.started
        self.peak = max(self.peak,(directed-low)/(high-low))
        if elapsed > self.settings.max_cycle_s:
            self._abort(now_s,"timeout")
            return None
        label = self._form_label(form)
        dt = min(now_s-previous_time,self.settings.max_gap_s) if previous_time is not None else 0
        # The departure sample does not borrow time from the preceding baseline.
        if elapsed > 0:
            if label == self.previous_form == "correct": self.good_time += dt
            if label == self.previous_form == "incorrect": self.bad_streak += dt
            else: self.bad_streak = 0
            self.bad_confirmed |= self.bad_streak >= self.settings.incorrect_hold_s
        self.previous_form = label
        if self.phase == "outbound":
            if target:
                if self.target_since is None: self.target_since = now_s
                if now_s-self.target_since >= self.settings.phase_hold_s: self.phase = "returning"
            else:
                self.target_since = None
        if baseline and now_s-self.baseline_since >= self.settings.phase_hold_s:
            if self.phase != "returning" or elapsed < self.settings.min_cycle_s:
                self._abort(now_s,"incomplete_range" if self.phase != "returning" else "too_fast")
                return None
            result = ("incorrect" if self.bad_confirmed else "correct"
                      if self.good_time/elapsed >= self.settings.correct_form_coverage else "unknown")
            method = ("hybrid" if len(self.form_methods)>1 else next(iter(self.form_methods))) if result!="unknown" else "unavailable"
            event = Repetition(f"{self.event_prefix}/{len(self.repetitions)+1}",self.side,self.started,now_s,result,method)
            self.repetitions.append(event)
            self.clear_phase()
            # Current baseline has already dwelled; holding it must not count again.
            self.phase = "armed"
            self.baseline_since = now_s
            return event
        return None

    def resolve_form(self, rep_id, evidence):
        if evidence.unit != "repetition": raise ValueError("Expected repetition-scoped form evidence")
        index = next((i for i,r in enumerate(self.repetitions) if r.id==rep_id),None)
        if index is None: raise KeyError("Unknown completed repetition")
        current = self.repetitions[index]
        if evidence.confidence < self.settings.min_form_confidence or evidence.label == "unknown": return current
        if current.form != "unknown" and current.form != evidence.label:
            raise ValueError("Conflicting final form result requires explicit review")
        if current.form == evidence.label: return current
        updated = replace(current,form=evidence.label,form_method=evidence.method)
        self.repetitions[index] = updated
        return updated

    def summary(self):
        counts = {label:sum(r.form==label for r in self.repetitions) for label in ("correct","incorrect","unknown")}
        return dict(total=len(self.repetitions),**counts,partial=len(self.partials))


class CounterSession:
    """Route observations without double-counting bilateral or lunge signals.

    Geometry/side inference belongs to the calibrated adapter, not this router.
    """
    def __init__(self, settings, routing, channels, *, session_id=None):
        if routing not in {"single_cycle","independent_sides","single_active_side"}:
            raise ValueError("Unknown counting route")
        if not channels or len(set(channels)) != len(channels): raise ValueError("Unique channels required")
        if routing == "single_cycle" and len(channels)!=1:
            raise ValueError("A bilateral composite signal must produce only one cycle")
        self.routing, self.channels = routing, tuple(channels)
        self.session_id = session_id or uuid4().hex
        self.engines = {side:CycleCounter(settings,side=side,event_prefix=f"{self.session_id}/{side}") for side in channels}
        self.active_side = None
        self.last_time = None

    def update(self, signals, now_s, *, measurement_allowed=True, reset_measurements=False, form_by_channel=None):
        if not math.isfinite(now_s) or (self.last_time is not None and now_s <= self.last_time):
            raise ValueError("Session timestamps must strictly increase")
        if set(signals)-set(self.channels): raise ValueError("Unsupported counting side/channel")
        if self.routing == "single_active_side" and len(signals)>1:
            raise ValueError("One active leg/arm only; feeding both can double-count a lunge")
        if form_by_channel and set(form_by_channel)-set(self.channels):raise ValueError("Unsupported form channel")
        if form_by_channel and any(e.unit!='frame' for e in form_by_channel.values() if e is not None):
            raise ValueError("Frame routing requires frame-scoped form evidence")
        self.last_time = now_s
        if self.routing == "independent_sides" and (set(signals)!=set(self.channels)
                or any(v is None or not math.isfinite(v) for v in signals.values())):
            measurement_allowed=False
        new_active = next(iter(signals)) if signals else None
        switched = self.routing == "single_active_side" and self.active_side is not None and new_active!=self.active_side
        if switched:
            for engine in self.engines.values(): engine.interrupt(now_s,"active_side_changed")
            self.active_side = new_active
            return []
        self.active_side = new_active
        completed = []
        for side,engine in self.engines.items():
            value = signals.get(side)
            evidence = (form_by_channel or {}).get(side)
            event = engine.update(value,now_s,measurement_allowed=measurement_allowed,
                                  reset_measurements=reset_measurements,form=evidence)
            if event is not None:completed.append(event)
        return completed

    def resolve_form(self, rep_id, evidence):
        for engine in self.engines.values():
            if any(r.id==rep_id for r in engine.repetitions):return engine.resolve_form(rep_id,evidence)
        raise KeyError("Unknown completed repetition")

    def summary(self):
        summaries = {side:engine.summary() for side,engine in self.engines.items()}
        return dict(**{key:sum(s[key] for s in summaries.values()) for key in ("total","correct","incorrect","unknown","partial")},
                    by_side=summaries)
