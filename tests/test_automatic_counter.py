"""Replay routing, gap handling and NumPy recognition export contracts."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from ai_fitness_coach.analysis.count_only import AutomaticCounter,RepCoach
from ai_fitness_coach.analysis.live_recognition import WindowRecognizer,LiveRecognizer


class Recognizer:
    stable_s=0
    def __init__(self):self.label='unknown';self.eid=None
    def update(self,world,t):
        return dict(label=self.label,exercise_id=self.eid,probability=.99)


class Coach:
    def __init__(self,eid):self.times=[];self.interrupts=0
    def update(self,world,t):self.times.append(t)
    def interrupt(self):self.interrupts+=1
    def summary(self):return dict(total=len(self.times))


class AutomaticCounterTests(unittest.TestCase):
    def pose(self):
        p=np.zeros((33,4));p[:,3]=1
        return p
    def setup_counter(self):
        r=Recognizer();c=AutomaticCounter(SimpleNamespace(window_s=3),recognizer=r,coach_factory=Coach,recognition_hold_s=0)
        return c,r

    def test_warmup_is_replayed_once_and_frames_are_not_duplicated(self):
        c,r=self.setup_counter();pose=self.pose()
        for j in range(10):c.update(pose,j/30)
        r.label='recognized';r.eid='E01'
        for j in range(10,20):c.update(pose,j/30)
        self.assertEqual(c.summary()['total'],20)
        self.assertEqual(c.coaches['E01'].times,sorted(set(c.coaches['E01'].times)))

    def test_switch_does_not_reassign_already_counted_frames(self):
        c,r=self.setup_counter();r.label='recognized';r.eid='E01'
        pose=self.pose()
        for j in range(10):c.update(pose,j/30)
        r.eid='E02'
        for j in range(10,20):c.update(pose,j/30)
        self.assertEqual(c.summary()['per_exercise'],{'E01':10,'E02':10})

    def test_loss_discards_buffer_and_does_not_count_while_missing(self):
        c,r=self.setup_counter();pose=self.pose()
        for j in range(10):c.update(pose,j/30)
        c.update(None,.4)
        r.label='recognized';r.eid='E01';c.update(pose,.5)
        self.assertEqual(c.summary()['total'],1)
        c.update(None,.6)
        self.assertEqual(c.summary()['total'],1)

    def test_rest_keeps_session_totals_but_clears_active_exercise(self):
        c,r=self.setup_counter();r.label='recognized';r.eid='E01'
        c.update(self.pose(),0)
        r.label='rest';r.eid=None;c.update(self.pose(),.1)
        self.assertEqual(c.summary()['total'],1)
        self.assertIsNone(c.summary()['exercise_id'])

    def test_new_model_window_and_numpy_mlp_export(self):
        spec=dict(schema='recognition_counting_d82_v1',classes=['E01','E02'],window_s=8,accept_probability=.5,
            model=dict(kind='feature_mlp',median=[0.,0.],mean=[0.,0.],std=[1.,1.],
                layers=[dict(weight=[[1.,0.],[0.,1.]],bias=[0.,0.])]))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'model.json';p.write_text(json.dumps(spec))
            m=WindowRecognizer(p)
            np.testing.assert_allclose(m.probabilities([0.,0.]),[.5,.5])
            self.assertEqual(LiveRecognizer(m).window_s,8)

    def test_pose_loss_cannot_leave_stale_recognized_state(self):
        r=LiveRecognizer();r.state=dict(label='recognized',exercise_id='E01',probability=.99)
        self.assertEqual(r.update(None,1)['label'],'unknown')

    def test_total_low_confidence_tracking_never_enters_the_counter(self):
        c,r=self.setup_counter();r.label='recognized';r.eid='E07'
        pose=self.pose();pose[:,3]=.01
        for j in range(100):c.update(pose,j/30)
        self.assertEqual(c.summary()['total'],0)

    def test_small_extension_is_not_rest_but_static_extension_is_rest(self):
        class Model:
            classes=['E13'];accept=.5;window_s=3.;stable_s=0
            def probabilities(self,x):return np.array([1.])
        for moving in (False,True):
            r=LiveRecognizer(Model());pose=self.pose()
            def extension(eid,w,**kwargs):return {'left':np.array([w[0,15,2]])}
            with patch('ai_fitness_coach.analysis.live_recognition.frame_signals',return_value=np.zeros((1,18))),patch('ai_fitness_coach.analysis.live_recognition.exercise_channels',side_effect=extension):
                for j in range(120):
                    pose[15,2]=4+4*np.sin(j/10) if moving else 4
                    state=r.update(pose,j/30)
            self.assertEqual(state['label'],'recognized' if moving else 'rest')

    def test_bounded_recognition_hold_does_not_bridge_pose_loss(self):
        c,r=self.setup_counter();c.recognition_hold_s=.5
        r.label='recognized';r.eid='E01';c.update(self.pose(),0)
        r.label='unknown';r.eid=None;c.update(self.pose(),.1)
        self.assertEqual(c.summary()['total'],2)
        c.update(None,.2)
        self.assertIsNone(c.summary()['exercise_id'])
        self.assertEqual(c.summary()['total'],2)

    def test_recognition_hold_expires_without_new_confirmation(self):
        c,r=self.setup_counter();c.recognition_hold_s=.5
        r.label='recognized';r.eid='E01';c.update(self.pose(),0)
        r.label='rest';r.eid=None;c.update(self.pose(),.1)
        c.update(self.pose(),.7)
        self.assertIsNone(c.summary()['exercise_id'])
        self.assertEqual(c.summary()['total'],2)

    def test_precomputed_replay_matches_live_geometry_path(self):
        from test_analysis_session import world_pose
        from ai_fitness_coach.analysis.form_features import frame_signals
        from ai_fitness_coach.analysis.rep_signals import exercise_channels
        world=np.array([world_pose(45+45*np.sin(j/12)) for j in range(230)])
        sig=frame_signals(world);ext=exercise_channels('E13',world,visibility_threshold=0.)
        live=LiveRecognizer();fast=LiveRecognizer()
        a=RepCoach('E10',use_tuned=False);b=RepCoach('E10',use_tuned=False)
        channels=exercise_channels('E10',world,visibility_threshold=a.settings.visibility_threshold)
        for j,w in enumerate(world):
            first=live.update(w,j/30)
            second=fast.update_sample(sig[j],[float(v[j]) for v in ext.values()],j/30)
            self.assertEqual(first['label'],second['label'])
            self.assertEqual(first.get('exercise_id'),second.get('exercise_id'))
            a.update(w,j/30)
            b.update(w,j/30,channel_values={k:float(v[j]) if np.isfinite(v[j]) else None for k,v in channels.items()})
        self.assertEqual(a.summary(),b.summary())
        self.assertEqual([e.completed_s for e in a.counter.events],[e.completed_s for e in b.counter.events])

    def test_manual_calibration_cannot_change_automatic_counter_settings(self):
        from ai_fitness_coach.analysis.count_only import load_settings
        base=load_settings()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'configs').mkdir()
            (root/'configs/counter_tuning.json').write_text(json.dumps(dict(enabled=True,manual_overrides={'E08':dict(smoothing_tau_s=.4)},exercise_overrides={})))
            with patch('ai_fitness_coach.analysis.count_only.ROOT',root):
                manual=RepCoach('E08',base,scope='manual')
                automatic=RepCoach('E08',base,scope='automatic')
            self.assertEqual(manual.settings.smoothing_tau_s,.4)
            self.assertEqual(automatic.settings,base)
