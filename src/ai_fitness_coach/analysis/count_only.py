"""Recognition and counting only. No form model imports or assessments."""
from collections import deque
import json
from dataclasses import replace
from pathlib import Path
import numpy as np
from ai_fitness_coach.analysis.adaptive_counter import AdaptiveCounterSettings, AdaptiveRepCounter
from ai_fitness_coach.analysis.rep_signals import exercise_channels
from ai_fitness_coach.analysis.live_recognition import LiveRecognizer

ROOT = Path(__file__).resolve().parents[3]


def reliable_pose(world):
    if world is None:
        return False
    w = np.asarray(world, float)
    # Reject total tracking failure without reintroducing the old strict
    # per-joint framing gate that discarded partially occluded repetitions.
    return w.shape == (33,4) and np.isfinite(w[:,3]).any() and float(np.nanmax(w[:,3])) >= 0.1


def load_settings(root=None):
    data = json.loads((Path(root or ROOT) / 'configs/adaptive_counter.json').read_text(encoding='utf-8'))
    return AdaptiveCounterSettings(**data['settings'])


class RepCoach:
    def __init__(self, exercise_id, settings=None, *, use_tuned=True, scope='manual'):
        self.exercise_id = exercise_id
        self.settings = settings or load_settings()
        tuning=ROOT/'configs/counter_tuning.json'
        if use_tuned and tuning.is_file():
            data=json.loads(tuning.read_text(encoding='utf-8'))
            if data.get('enabled'):
                key='manual_overrides' if scope=='manual' else 'exercise_overrides'
                self.settings=replace(self.settings,**data.get(key,{}).get(exercise_id,{}))
        self.counter = AdaptiveRepCounter(exercise_id, self.settings)
        self.last_t = None

    def update(self, world, t, channel_values=None):
        if self.last_t is not None and t <= self.last_t:
            return []
        self.last_t = t
        values = {}
        if channel_values is not None and reliable_pose(world):
            values=channel_values
        elif reliable_pose(world):
            channels = exercise_channels(self.exercise_id, np.asarray(world, float)[None],
                                         visibility_threshold=self.settings.visibility_threshold)
            values = {k: float(v[0]) if np.isfinite(v[0]) else None for k, v in channels.items()}
        return self.counter.update(values, t)

    def interrupt(self):
        self.counter.interrupt()

    def summary(self):
        c = self.counter
        return dict(available=True, total=c.total, exercise_id=self.exercise_id,
                    by_side={n: sum(e.channel == n for e in c.events) for n in c.channels},
                    partial=0, phase=c.phase_progress())


class AutomaticCounter:
    """Buffer warmup poses, replay once on confirmed recognition, never double count.

    One global watermark prevents old frames being credited to a second exercise.
    Rest/unknown stops counting; loss/gaps clear the warmup buffer. Model confidence
    is not exercise accuracy. No form model is involved.
    """
    def __init__(self, model, settings=None, recognizer=None, coach_factory=None, recognition_hold_s=None,
                 recognition_hold_by_exercise=None):
        self.recognizer = recognizer or LiveRecognizer(model)
        self.settings = settings or load_settings()
        self.coach_factory = coach_factory or (lambda eid: RepCoach(eid, self.settings,scope='automatic'))
        self.buffer = deque()
        self.buffer_s = float(getattr(model, 'window_s', 3.0)) + self.recognizer.stable_s + 1.0
        self.coaches = {}
        self.exercise_id = None
        self.watermark = -float('inf')
        self.last_t = None
        self.state = dict(label='unknown', exercise_id=None, probability=None, reason='warming_up')
        explicit_hold=recognition_hold_s is not None
        product=json.loads((ROOT/'configs/product.json').read_text(encoding='utf-8'))
        if recognition_hold_s is None:
            recognition_hold_s=product.get('recognition_hold_s',0.0)
        self.recognition_hold_s=float(recognition_hold_s)
        if not 0<=self.recognition_hold_s<=3:raise ValueError('Recognition hold must be between0 and3 seconds')
        self.recognition_hold_by_exercise=(recognition_hold_by_exercise if recognition_hold_by_exercise is not None
            else {} if explicit_hold else product.get('recognition_hold_by_exercise',{}))
        if any(not 0<=float(v)<=3 for v in self.recognition_hold_by_exercise.values()):
            raise ValueError('Invalid exercise recognition hold')
        self.uncertain_since=None

    def interrupt(self, t=None):
        if self.exercise_id in self.coaches:
            self.coaches[self.exercise_id].interrupt()
        self.buffer.clear()
        self.exercise_id = None
        self.uncertain_since=None
        if t is not None:
            self.watermark = max(self.watermark, t)

    def update(self, world, t, allowed=True, *, recognition_state=None, channel_values=None):
        if self.last_t is not None and t <= self.last_t:
            return self.summary()
        gap = self.last_t is not None and t - self.last_t > self.settings.max_gap_s
        self.last_t = t
        if not allowed or world is None or gap:
            self.interrupt(t)
        usable = allowed and reliable_pose(world)
        if usable:
            self.buffer.append((t, np.asarray(world, float).copy(),channel_values))
        while self.buffer and t - self.buffer[0][0] > self.buffer_s:
            self.buffer.popleft()
        self.state = self.recognizer.update(world if usable else None,t) if recognition_state is None else recognition_state
        if self.state['label'] == 'recognized' and usable:
            self.uncertain_since=None
            eid = self.state['exercise_id']
            if eid != self.exercise_id:
                if self.exercise_id in self.coaches:
                    self.coaches[self.exercise_id].interrupt()
                self.exercise_id = eid
                if eid not in self.coaches:
                    self.coaches[eid] = self.coach_factory(eid)
            coach = self.coaches[eid]
            for ts, pose, channels in self.buffer:
                if ts > self.watermark:
                    if channels is None:coach.update(pose,ts)
                    else:coach.update(pose,ts,channel_values=channels[eid])
                    self.watermark = ts
        elif self.state['label'] in {'rest', 'unknown'}:
            # Discard measured rest/uncertain frames after activation. Initial
            # warmup remains buffered so first cycles can be recovered once.
            if self.exercise_id is not None:
                if self.uncertain_since is None:self.uncertain_since=t
                hold=float(self.recognition_hold_by_exercise.get(self.exercise_id,self.recognition_hold_s))
                if usable and t-self.uncertain_since<hold:
                    coach=self.coaches[self.exercise_id]
                    for ts,pose,channels in self.buffer:
                        if ts>self.watermark:
                            if channels is None:coach.update(pose,ts)
                            else:coach.update(pose,ts,channel_values=channels[self.exercise_id])
                            self.watermark=ts
                else:self.interrupt(t)
        return self.summary()

    def summary(self):
        totals = {e: c.summary()['total'] for e, c in self.coaches.items()}
        active = self.coaches.get(self.exercise_id)
        return dict(available=True, total=sum(totals.values()), exercise_id=self.exercise_id,
                    active_total=active.summary()['total'] if active else 0,
                    per_exercise=totals, recognition=dict(self.state), partial=0)
