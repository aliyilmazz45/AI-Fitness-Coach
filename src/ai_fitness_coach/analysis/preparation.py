"""Manual exercise preparation; readiness is observability, never form accuracy."""
from dataclasses import dataclass
import math
import numpy as np

from ai_fitness_coach.features.quality import JOINT_INDEX


@dataclass(frozen=True)
class PreparationState:
    phase: str
    show_ghost: bool
    measurement_allowed: bool
    countdown: int | None
    missing_joints: tuple
    selected_chain: str | None
    reset_measurements: bool
    reason: str


class PreparationFlow:
    def __init__(self, profile, stability_s=1.5, countdown_s=3, max_gap_s=0.5, margin=0.015):
        self.profile = profile
        if (not all(math.isfinite(v) for v in (stability_s,countdown_s,max_gap_s,margin))
                or min(stability_s, countdown_s, margin) < 0 or max_gap_s <= 0 or margin >= 0.5):
            raise ValueError("Invalid preparation timing/margin")
        self.stability_s, self.countdown_s = stability_s, countdown_s
        self.max_gap_s, self.margin = max_gap_s, margin
        self.reset()

    def reset(self):
        self.entered_ready = False
        self.stable_since = None
        self.last_time = None
        self.chain = None
        self.last_center = None
        self.state = PreparationState("setup", True, False, None, (), None, True, "waiting")

    def update(self, points, now_s, *, world_valid=False):
        if not math.isfinite(now_s) or (self.last_time is not None and now_s < self.last_time):
            raise ValueError("Preparation time must be monotonic and finite")
        gap = self.last_time is not None and now_s - self.last_time > self.max_gap_s
        self.last_time = now_s
        valid = np.zeros(33, dtype=bool)
        if points is not None:
            p = np.asarray(points)
            if p.shape != (33, 4): raise ValueError("Expected a (33,4) image pose")
            valid = (np.isfinite(p).all(axis=1) & (p[:, 3] >= self.profile["visibility_threshold_candidate"])
                     & (p[:, :2] >= self.margin).all(axis=1) & (p[:, :2] <= 1-self.margin).all(axis=1))
        sets = self.profile["framing_joint_sets"]
        complete = [key for key,names in sets.items() if valid[[JOINT_INDEX[n] for n in names]].all()]
        selected = self.chain if self.chain in complete else (complete[0] if complete else None)
        changed = self.chain is not None and selected is not None and self.chain != selected
        center = None
        if points is not None and valid[[23,24]].all(): center = np.asarray(points)[[23,24],:2].mean(axis=0)
        jump = (center is not None and self.last_center is not None
                and np.linalg.norm(center-self.last_center) > 0.3)
        self.last_center = center
        good = selected is not None and world_valid
        interrupted = gap or changed or jump
        reset = interrupted or not good
        if reset:
            self.stable_since = None
        missing = ()
        if selected is None:
            # Report the closest complete alternative; never mix opposite limbs.
            closest = min(sets, key=lambda key: sum(not valid[JOINT_INDEX[n]] for n in sets[key]))
            missing = tuple(n for n in sets[closest] if not valid[JOINT_INDEX[n]])
        reason = ("no_person" if points is None else "missing_joints" if selected is None
                  else "world_unmeasurable" if not world_valid else "frame_gap" if gap
                  else "chain_changed" if changed else "position_jump" if jump else "visible")
        self.chain = selected
        if not good or interrupted:
            phase = "paused" if self.entered_ready else "setup"
            self.state = PreparationState(phase, not self.entered_ready, False, None, missing, selected, True, reason)
            return self.state
        if self.stable_since is None: self.stable_since = now_s
        elapsed = now_s-self.stable_since
        if elapsed < self.stability_s:
            phase, countdown = "stabilizing", None
        elif elapsed < self.stability_s+self.countdown_s:
            phase, countdown = "countdown", max(1, math.ceil(self.stability_s+self.countdown_s-elapsed))
        else:
            phase, countdown = "ready", None
            self.entered_ready = True
        self.state = PreparationState(phase, not self.entered_ready, phase == "ready", countdown,
                                      missing, selected, reset, reason)
        return self.state
