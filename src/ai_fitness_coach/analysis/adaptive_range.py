"""Causal research counter: past-window range, frozen throughout each cycle.

This learns observed excursion, never ideal form or exercise identity. Missing
measurements clear calibration; no GT, camera label or future sample is an input.
"""
from collections import deque
from dataclasses import dataclass
import math
import numpy as np
from ai_fitness_coach.analysis.repetitions import CycleCounter,CycleSettings


def recommend_review_method(baseline_metrics,adaptive_metrics):
    """Retain the frozen research baseline unless adaptation improves selection.

    This is not a runtime activation decision, even if the adaptive method wins.
    """
    def rank(metrics):
        f1,mae=metrics['event_f1'],metrics['count_mae']
        if not math.isfinite(f1) or not 0<=f1<=1 or not math.isfinite(mae) or mae<0:raise ValueError('Invalid validation metrics')
        return f1,-mae
    return 'adaptive_research_candidate' if rank(adaptive_metrics)>rank(baseline_metrics) else 'retain_static_research_baseline'


@dataclass(frozen=True)
class AdaptiveRangeSettings:
    window_s: float = 8.0
    warmup_s: float = 3.0
    minimum_span_deg: float = 5.0
    minimum_samples: int = 30
    low_quantile: float = .1
    high_quantile: float = .9
    baseline_fraction: float = .12
    target_fraction: float = .88
    phase_hold_s: float = .08
    min_cycle_s: float = .6
    max_cycle_s: float = 12.0
    max_gap_s: float = .35

    def __post_init__(self):
        if not all(math.isfinite(v) for v in self.__dict__.values()):raise ValueError('Nonfinite adaptive settings')
        if not 0<self.warmup_s<=self.window_s or self.minimum_span_deg<=0:raise ValueError('Invalid calibration window/span')
        if not isinstance(self.minimum_samples,int) or self.minimum_samples<2:raise ValueError('Invalid sample count')
        if not 0<=self.low_quantile<self.high_quantile<=1:raise ValueError('Invalid quantiles')
        if not 0<self.baseline_fraction<self.target_fraction<1:raise ValueError('Invalid phase fractions')
        self.cycle_settings()

    def cycle_settings(self):
        return CycleSettings(baseline_threshold=self.baseline_fraction,target_threshold=self.target_fraction,
                             direction=1,phase_hold_s=self.phase_hold_s,min_cycle_s=self.min_cycle_s,
                             max_cycle_s=self.max_cycle_s,max_gap_s=self.max_gap_s)


class CausalRangeCounter:
    def __init__(self,settings,*,event_prefix='adaptive'):
        self.settings=settings
        self.engine=CycleCounter(settings.cycle_settings(),side='right',event_prefix=event_prefix)
        self.history=deque();self.bounds=None;self.bound_at=None;self.last_time=None
        self.calibrations=[];self.reason='warming_up'

    def update(self,value,now_s,*,measurement_allowed=True,reset_measurements=False):
        if not math.isfinite(now_s) or (self.last_time is not None and now_s<=self.last_time):raise ValueError('Clock must strictly increase')
        gap=self.last_time is not None and now_s-self.last_time>self.settings.max_gap_s
        self.last_time=now_s
        valid=value is not None and math.isfinite(value) and measurement_allowed and not reset_measurements
        if gap or not valid:
            self.engine.update(None,now_s,reset_measurements=reset_measurements)
            self.history.clear();self.bounds=None;self.reason='frame_gap' if gap else 'unmeasurable'
            return None
        # Trim before fitting; fit contains strictly earlier observations only.
        while self.history and now_s-self.history[0][0]>self.settings.window_s:self.history.popleft()
        # If no baseline was ever acquired, an old range must not block the
        # entire session after a position/view change. Never refit mid-cycle.
        if (self.bounds is not None and self.engine.phase=='await_baseline'
                and now_s-self.bound_at>=self.settings.window_s):
            self.bounds=None;self.engine.clear_phase();self.reason='stale_unarmed_range'
        if self.bounds is None:
            if len(self.history)>=self.settings.minimum_samples and self.history[-1][0]-self.history[0][0]>=self.settings.warmup_s:
                low,high=np.quantile([v for _,v in self.history],[self.settings.low_quantile,self.settings.high_quantile])
                if high-low>=self.settings.minimum_span_deg:
                    self.bounds=(float(low),float(high));self.bound_at=now_s;self.reason='calibrated'
                    self.calibrations.append(dict(at_s=now_s,history_last_s=self.history[-1][0],low=float(low),high=float(high)))
                else:self.reason='insufficient_excursion'
            else:self.reason='warming_up'
        self.history.append((now_s,float(value)))
        if self.bounds is None:
            self.engine.update(None,now_s)
            return None
        low,high=self.bounds
        before=self.engine.phase
        event=self.engine.update((value-low)/(high-low),now_s)
        # Keep one range for the whole attempt; re-fit only after completion or
        # an engine abort, never in response to a peak inside the same attempt.
        if event is not None or (self.engine.phase=='await_baseline' and before!='await_baseline'):
            self.bounds=None;self.engine.clear_phase();self.reason='recalibrating'
        return event
