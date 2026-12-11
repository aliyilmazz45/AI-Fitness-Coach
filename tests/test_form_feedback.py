"""Contract tests use explicit accepted fixtures, never real-model acceptance."""
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from ai_fitness_coach.analysis.form_feedback import (FormFeedbackMonitor, FormIssue,
    FrameFormPrediction, observed_joints)
from ai_fitness_coach.analysis.repetitions import FormEvidence


class FixtureProvider:
    runtime_activation_allowed=True
    output_unit='frame'
    coordinate_space='world_xyz'
    def __init__(self, channels=('right',)):
        self.profiles={'E10':{c:(c+'_shoulder',c+'_elbow',c+'_wrist') for c in channels}}
        self.labels={c:'incorrect' for c in channels}
        self.confidence=.9;self.calls=[];self.time_delta=0
    def predict_frame(self, exercise_id, image, world, now_s, *, channels):
        self.calls.append(channels)
        return [FrameFormPrediction(exercise_id,now_s+self.time_delta,c,
            FormEvidence(self.labels[c],self.confidence,'geometric_rule'),
            (FormIssue('fixture_error','Dirsek konumunu kontrol et.',self.profiles[exercise_id][c]),)
            if self.labels[c]=='incorrect' else ()) for c in channels]


def pose():
    p=np.full((33,4),.5,np.float32);p[:,3]=1
    return p


class FeedbackTests(unittest.TestCase):
    def feed(self,m,t,p=None,**kw):
        p=pose() if p is None else p
        return m.update('E10',p,p,t,channels=('right',),measurement_allowed=True,**kw)

    def test_no_provider_all_13_never_implies_good_from_visibility(self):
        m=FormFeedbackMonitor()
        for i in range(1,14):
            f,e=m.update(f'E{i:02d}',pose(),pose(),i/30,channels=('motion',),measurement_allowed=True)
            self.assertEqual((f['label'],f['reason'],e),('unknown','provider_unavailable',{}))

    def test_source_unit_research_and_wrong_domain_providers_rejected(self):
        for changes in [dict(runtime_activation_allowed=False),dict(output_unit='repetition'),
                        dict(output_unit='video'),dict(coordinate_space='image_normalized_xy')]:
            p=FixtureProvider()
            for k,v in changes.items():setattr(p,k,v)
            with self.assertRaises(ValueError):FormFeedbackMonitor(p)
        with self.assertRaises(ValueError):FormFeedbackMonitor(SimpleNamespace())
        with self.assertRaises(ValueError):FrameFormPrediction('E10',0,'right',FormEvidence('correct',.9,'model','repetition'))

    def test_dwell_visibility_loss_and_reappearance_remove_old_error(self):
        p=FixtureProvider();m=FormFeedbackMonitor(p,stability_s=.1)
        self.assertEqual(self.feed(m,0)[0]['label'],'unknown')
        f,e=self.feed(m,.11);self.assertEqual(f['label'],'incorrect');self.assertEqual(e['right'].unit,'frame')
        hidden=pose();hidden[16,3]=0
        f,e=self.feed(m,.12,hidden)
        self.assertEqual(f['reason'],'missing_joints');self.assertFalse(f['highlight_joints'] or e)
        self.assertEqual(len(p.calls),2) # No provider call on an invisible chain.
        self.assertEqual(self.feed(m,.13)[0]['label'],'unknown')
        self.assertEqual(self.feed(m,.24)[0]['label'],'incorrect')

    def test_world_and_image_visibility_bounds_and_finite_values_both_required(self):
        for column,value in [(3,0),(3,1.1),(0,float('nan'))]:
            p=pose();p[16,column]=value
            self.assertFalse(observed_joints(p,pose(),.7)[16])
            self.assertFalse(observed_joints(pose(),p,.7)[16])
        p=pose();p[16,0]=1.1
        self.assertFalse(observed_joints(p,pose(),.7)[16])
        self.assertTrue(observed_joints(pose(),p,.7)[16]) # World x is not bounded by image pixels.

    def test_gap_reset_pause_low_confidence_and_wrong_clock_clear_stability(self):
        p=FixtureProvider();m=FormFeedbackMonitor(p,stability_s=.05)
        self.feed(m,0);self.assertEqual(self.feed(m,.1)[0]['label'],'incorrect')
        self.assertEqual(self.feed(m,1)[0]['label'],'unknown')
        self.assertEqual(self.feed(m,1.01)[0]['label'],'unknown')
        self.assertEqual(self.feed(m,1.07)[0]['label'],'incorrect')
        p.confidence=.5;self.assertEqual(self.feed(m,1.08)[0]['reason'],'low_confidence')
        self.assertFalse(m.update('E10',pose(),pose(),1.09,channels=('right',),measurement_allowed=False)[1])
        self.assertEqual(m.update('E10',None,None,None,channels=('right',),measurement_allowed=False)[0]['reason'],'source_clock')
        self.assertEqual(self.feed(m,0)[0]['label'],'unknown')
        with self.assertRaises(ValueError):self.feed(m,0)

    def test_current_context_and_unique_channel_contracts(self):
        p=FixtureProvider();m=FormFeedbackMonitor(p,stability_s=0)
        p.time_delta=-.01
        with self.assertRaises(ValueError):self.feed(m,0)
        p.time_delta=0
        with self.assertRaises(ValueError):m.update('E10',pose(),pose(),.1,channels=('motion',),measurement_allowed=True)
        f,_=m.update('E11',pose(),pose(),.2,channels=('motion',),measurement_allowed=True)
        self.assertEqual(f['reason'],'unsupported_exercise')

    def test_independent_sides_are_not_broadcast_and_unknown_is_not_good(self):
        p=FixtureProvider(('left','right'));p.labels['left']='correct'
        m=FormFeedbackMonitor(p,stability_s=0)
        f,e=m.update('E10',pose(),pose(),0,channels=('left','right'),measurement_allowed=True)
        self.assertEqual(e['left'].label,'correct');self.assertEqual(e['right'].label,'incorrect')
        self.assertNotIn('left_wrist',f['highlight_joints'])
        q=pose();q[16,3]=0
        f,e=m.update('E10',q,q,.1,channels=('left','right'),measurement_allowed=True)
        self.assertEqual(f['label'],'unknown');self.assertEqual(set(e),{'left'})

    def test_issue_localization_cannot_name_unmeasured_joints(self):
        p=FixtureProvider()
        p.predict_frame=lambda exercise,image,world,t,channels: [FrameFormPrediction('E10',t,'right',
            FormEvidence('incorrect',.9,'model'),(FormIssue('bad','Kontrol et.',('left_knee',)),))]
        with self.assertRaises(ValueError):self.feed(FormFeedbackMonitor(p,stability_s=0),0)
        with self.assertRaises(ValueError):FormIssue('bad','',('right_elbow',))
