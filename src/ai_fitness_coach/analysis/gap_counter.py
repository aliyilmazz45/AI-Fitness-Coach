"""Short observation gaps pause dwell evidence; explicit framing loss aborts.

No interpolated coordinates, no synthetic target crossings, no events while
unobservable. This wrapper is opt-in; CycleCounter's strict default is intact.
"""
import math
from ai_fitness_coach.analysis.repetitions import CycleCounter


class GapAwareCycleCounter:
    def __init__(self, settings, *, missing_grace_s=.1, **kwargs):
        if not math.isfinite(missing_grace_s) or not 0<=missing_grace_s<=.15:
            raise ValueError('Missing grace must be bounded to 0..0.15 seconds')
        self.engine=CycleCounter(settings,**kwargs)
        self.missing_grace_s=missing_grace_s
        self.last_observation=None
        self.last_valid=None
        self.missing=False
        self.held_frames=0

    @property
    def repetitions(self):return self.engine.repetitions

    @property
    def partials(self):return self.engine.partials

    @property
    def phase(self):return self.engine.phase

    def summary(self):return self.engine.summary()

    def update(self,value,now_s,*,confidence=1.,measurement_allowed=True,reset_measurements=False,form=None):
        if not math.isfinite(now_s) or (self.last_observation is not None and now_s<=self.last_observation):
            raise ValueError('Observation clock must strictly increase')
        if not math.isfinite(confidence) or not 0<=confidence<=1:raise ValueError('Invalid confidence')
        if form is not None and form.unit!='frame':raise ValueError('Expected frame form evidence')
        self.last_observation=now_s
        invalid=value is None or not math.isfinite(value) or confidence<self.engine.settings.min_signal_confidence
        hard_reset=reset_measurements or not measurement_allowed
        expired=self.last_valid is None or now_s-self.last_valid>self.missing_grace_s+1e-9
        if hard_reset or (invalid and (expired or self.missing_grace_s==0)):
            self.last_valid=None;self.missing=False
            return self.engine.update(None,now_s,confidence=confidence,measurement_allowed=measurement_allowed,
                                      reset_measurements=reset_measurements,form=form)
        if invalid:
            self.missing=True;self.held_frames+=1
            # Preserve only the already observed phase, never its dwell/form
            # streak. A new continuous dwell must be observed after reacquisition.
            self.engine.baseline_since=None;self.engine.target_since=None
            self.engine.previous_form='unknown';self.engine.bad_streak=0.
            return None
        if self.missing and expired:
            self.engine.interrupt(now_s,'missing_grace_expired')
        self.missing=False;self.last_valid=now_s
        # interrupt at the current observation may set last_time == now_s; avoid
        # replaying this sample or granting it a phase crossing.
        if self.engine.last_time==now_s:return None
        return self.engine.update(value,now_s,confidence=confidence,measurement_allowed=measurement_allowed,
                                  reset_measurements=reset_measurements,form=form)
