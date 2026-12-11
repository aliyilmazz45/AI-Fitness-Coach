"""Causal side stabilization; landmark visibility is not active-leg certainty."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class SideDecision:
    side: str | None
    reset_measurements: bool
    reason: str


class StableSideSelector:
    """Require stable evidence and reset on loss/conflict before switching.

    Tracking mode accepts observed chain quality. Active mode additionally
    requires a validated decision calibration; raw foot depth alone is not one.
    """
    def __init__(self, *, mode='tracking', hold_s=0.2, max_gap_s=0.35, min_confidence=0.7):
        if mode not in {'tracking','active'}:raise ValueError('Unsupported side selection mode')
        if (not all(math.isfinite(v) for v in (hold_s,max_gap_s,min_confidence))
                or hold_s<=0 or max_gap_s<=0 or not 0<min_confidence<=1):
            raise ValueError('Invalid side stability parameters')
        self.mode,self.hold_s,self.max_gap_s,self.min_confidence=mode,hold_s,max_gap_s,min_confidence
        self.reset()

    def reset(self):
        self.side=None;self.candidate=None;self.since=None;self.last_time=None

    def update(self, candidate, now_s, *, confidence, calibration_id=None, cycle_active=False, allowed=True):
        if candidate not in {None,'left','right'}:raise ValueError('Invalid side')
        if not math.isfinite(now_s) or (self.last_time is not None and now_s<=self.last_time):raise ValueError('Side clock must strictly increase')
        if not math.isfinite(confidence) or not 0<=confidence<=1:raise ValueError('Invalid decision confidence')
        gap=self.last_time is not None and now_s-self.last_time>self.max_gap_s
        self.last_time=now_s
        trusted=(allowed and candidate is not None and confidence>=self.min_confidence
                 and (self.mode!='active' or bool(calibration_id)))
        if gap or not trusted:
            self.side=None;self.candidate=None;self.since=None
            return SideDecision(None,True,'frame_gap' if gap else 'unvalidated_active_evidence' if self.mode=='active' and not calibration_id else 'unknown_or_unreliable')
        if self.side==candidate:return SideDecision(self.side,False,'stable')
        if self.side is not None:
            self.side=None;self.candidate=candidate;self.since=now_s
            return SideDecision(None,True,'side_conflict')
        if cycle_active:
            self.candidate=None;self.since=None
            return SideDecision(None,True,'new_side_during_cycle')
        if self.candidate!=candidate:
            self.candidate=candidate;self.since=now_s
        if now_s-self.since<self.hold_s:return SideDecision(None,True,'stabilizing')
        self.side=candidate
        return SideDecision(self.side,True,'acquired_rearm_required')

    def update_tracking(self, qualities, now_s, **kwargs):
        if self.mode!='tracking':raise ValueError('Tracking quality is not validated active-side evidence')
        if set(qualities)-{'left','right'}:raise ValueError('Invalid tracking channel')
        if any(not math.isfinite(v) or not 0<=v<=1 for v in qualities.values()):raise ValueError('Invalid tracking quality')
        eligible={s:q for s,q in qualities.items() if q>=self.min_confidence}
        chosen=self.side if self.side in eligible else max(eligible,key=eligible.get) if eligible else None
        return self.update(chosen,now_s,confidence=eligible.get(chosen,0),**kwargs)
