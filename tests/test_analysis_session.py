import copy,json
from pathlib import Path
import sys,unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from ai_fitness_coach.analysis.session import AnalysisSession


def world_pose(angle):
    p=np.zeros((33,4),np.float32);p[:,3]=1
    p[23,:3]=[-.2,0,0];p[24,:3]=[.2,0,0]
    p[12,:3]=[.2,1,0];p[11,:3]=[-.2,1,0]
    a=np.radians(angle);arm=np.array([np.sin(a),-np.cos(a),0])*.4
    p[14,:3]=p[12,:3]+arm;p[16,:3]=p[14,:3]+arm
    return p


class AnalysisSessionTests(unittest.TestCase):
    def session(self,enabled=False):
        registry=json.loads((ROOT/'configs/counters.json').read_text())
        if enabled:
            p=registry['profiles']['E10']
            p.update(enabled=True,signal_adapter_validated=True,calibration_status='validated',signal_unit='degrees',
                     thresholds=dict(baseline_threshold=10,target_threshold=45,direction=1),
                     engine_overrides=dict(phase_hold_s=.06))
        s=AnalysisSession(ROOT,registry=registry);s.runtime.update(ready_stability_s=0,countdown_s=0)
        s.configure(0,'E10',1);return s

    def image(self):
        p=np.full((33,4),.5,np.float32);p[:,3]=1
        return p

    def feed(self,s,angles,start=0,allowed=True):
        for i,angle in enumerate(angles):
            r=s.update(self.image(),world_pose(angle),start+i/30,(640,480),world_valid=True,measurement_allowed=allowed)
        return r,start+len(angles)/30

    def test_validated_fixture_counts_in_worker_even_when_ui_sees_only_last_frame(self):
        s=self.session(enabled=True)
        angles=list(np.r_[np.zeros(10),np.linspace(0,90,20),np.full(10,90),np.linspace(90,0,20),np.zeros(10)])
        last,_=self.feed(s,angles)
        self.assertTrue(last.preparation.measurement_allowed)
        self.assertEqual(last.counter['total'],1);self.assertEqual(last.counter['unknown'],1)
        self.assertEqual(last.counter['correct'],0)
        final=s.finish();self.assertFalse(final.preparation.measurement_allowed)
        self.assertEqual(final.counter['total'],1)

    def test_real_registry_stays_closed_and_d79_counter_starts_at_zero(self):
        # D79: the frozen D78 threshold registry stays closed; the self-calibrating
        # counter is available for all 13 exercises and never counts without motion.
        s=self.session()
        for i in range(1,14):
            s.configure(0,f'E{i:02d}',i)
            r=s.update(self.image(),world_pose(0),0,(640,480),world_valid=True)
            self.assertIsNone(s.counter);self.assertIsNotNone(s.coach)
            self.assertTrue(r.counter['available']);self.assertEqual(r.counter['total'],0)

    def test_context_change_clock_loss_and_framing_interrupt_do_not_join_cycles(self):
        for cause in ['context','clock','framing']:
            s=self.session(enabled=True);_,t=self.feed(s,[0]*10+[60]*15)
            if cause=='context':s.configure(0,'E10',2)
            elif cause=='clock':s.update(None,None,None,(640,480))
            else:
                s.update(None,None,t,(640,480),world_valid=False);t+=1/30
            r,_=self.feed(s,[0]*10,t)
            self.assertEqual(r.counter['total'],0)

    def test_posture_time_is_separate_from_exercise_counter_and_mode_resets(self):
        s=self.session();s.configure(2,'E10',2)
        s.update(None,None,0,(640,480));r=s.update(None,None,.25,(640,480))
        self.assertIsNone(r.counter);self.assertEqual(r.posture['durations']['unmeasurable'],.25)
        self.assertEqual(s.finish().posture['durations']['unmeasurable'],.25)
        s.configure(1,'E10',3);r=s.update(None,None,.3,(640,480))
        self.assertIsNone(r.posture)
        self.assertTrue(r.counter is None or r.counter['total']==0)  # D79 auto mode: nothing recognised yet
        s.configure(2,'E10',4);r=s.update(None,None,.4,(640,480))
        self.assertEqual(sum(r.posture['durations'].values()),0)

    def test_end_of_stream_records_unfinished_cycle_as_partial(self):
        s=self.session(enabled=True);self.feed(s,[0]*10+[60]*15)
        r=s.finish()
        self.assertEqual(r.counter['total'],0);self.assertEqual(r.counter['partial'],1)
