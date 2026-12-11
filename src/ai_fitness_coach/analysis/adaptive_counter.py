"""Self-calibrating causal repetition counter (D79).

Why: the frozen D78 counter mapped every user onto population p10/p90 angle
thresholds learned from TRAIN people. A person/camera whose range of motion did
not reach the population target was never counted (E13 validation: 111 reps,
0/20/74 counted). This counter instead learns the *current user's own* range
online from the signal envelope, so a rep is a relative excursion
rest -> target -> rest, independent of body size, camera angle and ROM offset.

Per channel, per frame (O(1), causal, usable live):
1. Missing/low-visibility samples are skipped; gaps longer than max_gap_s
   reset only the phase (never fabricate a cycle across a gap).
2. Exponential smoothing with time constant smoothing_tau_s.
3. Envelope follower: hi/lo track the latest extremes and relax toward each
   other at envelope_decay_per_s, so after a long rest the range collapses and
   noise cannot be counted (amplitude < min_amplitude).
4. Normalised phase p=(x-lo)/(hi-lo) with hysteresis low/high fractions:
   rest(p<=low) -> target(p>=high) -> rest(p<=low) completes one repetition.

Counting is independent of form: total = correct + incorrect + unknown.
"""
from dataclasses import dataclass, field
import math

from ai_fitness_coach.analysis.rep_signals import SPECS


@dataclass(frozen=True)
class AdaptiveCounterSettings:
    smoothing_tau_s: float = 0.12
    envelope_decay_per_s: float = 0.08
    low_fraction: float = 0.3
    high_fraction: float = 0.7
    min_rep_s: float = 0.5
    max_rep_s: float = 20.0
    max_gap_s: float = 0.5
    amplitude_scale: float = 1.0
    active_side_ratio: float = 0.6
    merge_window_s: float = 0.6
    visibility_threshold: float = 0.5

    def __post_init__(self):
        values = self.__dict__.values()
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
            raise ValueError("Counter settings must be finite numbers")
        if not 0 < self.low_fraction < self.high_fraction < 1:
            raise ValueError("Hysteresis requires 0 < low < high < 1")
        if min(self.smoothing_tau_s, self.min_rep_s, self.max_gap_s, self.amplitude_scale, self.merge_window_s) <= 0:
            raise ValueError("Timing/amplitude settings must be positive")
        if self.max_rep_s <= self.min_rep_s or not 0 <= self.envelope_decay_per_s < 5:
            raise ValueError("Invalid cycle duration or envelope decay")
        if not 0 < self.active_side_ratio <= 1 or not 0 <= self.visibility_threshold <= 1:
            raise ValueError("Ratios must be in (0,1]")


@dataclass
class RepEvent:
    channel: str
    started_s: float
    completed_s: float
    amplitude: float
    peak_s: float
    form: str = "unknown"
    form_reason: str = ""
    index: int = 0


class ChannelCounter:
    def __init__(self, name, rest, min_amplitude, settings):
        if rest not in {"high", "low"}:
            raise ValueError("rest must be 'high' or 'low'")
        self.name, self.settings = name, settings
        self.sign = 1.0 if rest == "low" else -1.0
        self.min_amplitude = min_amplitude * settings.amplitude_scale
        self.reset()

    def reset(self):
        self.filtered = None
        self.hi = self.lo = None
        self.last_valid_t = None
        self.phase = "unknown"
        self.left_rest_t = None
        self.peak_t = None
        self.peak_value = None
        self.last_rep_t = -math.inf
        self.p = None
        # True only before the first measurement of a session: the first outbound
        # movement may be entered directly. After any gap/interrupt the rest
        # position must be observed again, so two half cycles are never joined.
        self.fresh = True

    @property
    def amplitude(self):
        return 0.0 if self.hi is None else self.hi - self.lo

    def update(self, value, t):
        s = self.settings
        if value is None or not math.isfinite(value):
            if self.last_valid_t is not None and t - self.last_valid_t > s.max_gap_s:
                self.phase, self.left_rest_t, self.p = "unknown", None, None
            return None
        x = self.sign * float(value)
        if self.last_valid_t is None or t - self.last_valid_t > s.max_gap_s:
            if self.last_valid_t is not None:
                self.fresh = False
            self.filtered = x
            self.phase, self.left_rest_t = "unknown", None
            if self.hi is None:
                self.hi = self.lo = x
        else:
            dt = t - self.last_valid_t
            self.filtered += (1.0 - math.exp(-dt / s.smoothing_tau_s)) * (x - self.filtered)
            relax = s.envelope_decay_per_s * dt * (self.hi - self.lo)
            self.hi = max(self.filtered, self.hi - relax)
            self.lo = min(self.filtered, self.lo + relax)
        self.last_valid_t = t
        amplitude = self.hi - self.lo
        if amplitude < self.min_amplitude:
            self.p = None
            return None
        p = (self.filtered - self.lo) / amplitude
        self.p = p
        if self.phase == "unknown":
            if p <= s.low_fraction:
                self.phase, self.fresh = "rest", False
            elif p >= s.high_fraction and self.fresh:
                self.phase, self.left_rest_t, self.fresh = "target", t, False
                self.peak_t, self.peak_value = t, self.filtered
            return None
        if self.phase == "rest":
            if p >= s.high_fraction:
                self.phase = "target"
                self.left_rest_t = self.left_rest_t if self.left_rest_t is not None else t
                self.peak_t, self.peak_value = t, self.filtered
            elif p > s.low_fraction:
                if self.left_rest_t is None:
                    self.left_rest_t = t
            else:
                self.left_rest_t = None
            return None
        # phase == target
        if self.peak_value is None or self.filtered > self.peak_value:
            self.peak_t, self.peak_value = t, self.filtered
        if p <= s.low_fraction:
            started = self.left_rest_t if self.left_rest_t is not None else t
            self.phase, self.left_rest_t = "rest", None
            duration = t - started
            if t - self.last_rep_t >= s.min_rep_s and duration <= s.max_rep_s:
                self.last_rep_t = t
                return RepEvent(self.name, started, t, amplitude, self.peak_t or t)
        return None


class AdaptiveRepCounter:
    """Multi-channel router: combined / per-side / auto active side."""

    def __init__(self, exercise_id, settings=None):
        if exercise_id not in SPECS:
            raise ValueError("Unknown exercise")
        self.exercise_id = exercise_id
        self.spec = SPECS[exercise_id]
        self.settings = settings or AdaptiveCounterSettings()
        names = ["motion"] if self.spec.layout == "combined" else ["left", "right"]
        self.channels = {n: ChannelCounter(n, self.spec.rest, self.spec.min_amplitude, self.settings) for n in names}
        self.events = []
        self.last_time = None

    def reset(self):
        for c in self.channels.values():
            c.reset()
        self.events = []
        self.last_time = None

    def interrupt(self):
        """Measurement reset (out of frame, mode change): drop phase, keep counts."""
        for c in self.channels.values():
            # Only a measurement that was actually running can leave a half cycle behind.
            # Interrupts before any data (Ghost/framing preparation) keep the fresh start,
            # otherwise the first repetition after "ready" would be lost (D80 fix).
            if c.last_valid_t is not None or c.phase != "unknown":
                c.fresh = False
            c.phase, c.left_rest_t, c.p = "unknown", None, None
            c.last_valid_t = None

    def update(self, values, t):
        """values: {channel: float|None}. Returns list of newly completed RepEvents."""
        if self.last_time is not None and t <= self.last_time:
            raise ValueError("Counter timestamps must strictly increase")
        self.last_time = t
        completed = []
        for name, counter in self.channels.items():
            event = counter.update(values.get(name), t)
            if event is not None:
                completed.append(event)
        accepted = []
        if self.spec.layout == "active_side" and completed:
            amps = {n: c.amplitude for n, c in self.channels.items() if c.amplitude >= c.min_amplitude}
            top = max(amps.values()) if amps else 0.0
            for event in completed:
                if amps.get(event.channel, 0.0) < self.settings.active_side_ratio * top:
                    continue
                recent = [e for e in self.events[-2:] + accepted if e.channel != event.channel
                          and event.completed_s - e.completed_s <= self.settings.merge_window_s]
                if recent:
                    continue  # simultaneous bilateral movement = one repetition
                accepted.append(event)
        else:
            accepted = completed
        for event in accepted:
            event.index = len(self.events) + 1
            self.events.append(event)
        return accepted

    @property
    def total(self):
        return len(self.events)

    def phase_progress(self):
        """Most informative channel's normalised phase in [0,1] for the UI bar."""
        best = None
        for c in self.channels.values():
            if c.p is not None and (best is None or c.amplitude > best.amplitude):
                best = c
        return None if best is None else max(0.0, min(1.0, best.p))

    def summary(self):
        counts = {k: sum(e.form == k for e in self.events) for k in ("correct", "incorrect", "unknown")}
        return dict(total=len(self.events), **counts,
                    by_side={n: sum(e.channel == n for e in self.events) for n in self.channels})
