from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from ai_fitness_coach.analysis.side_selection import StableSideSelector
from ai_fitness_coach.analysis.calibration import knee_angle_sequence,fit_squat_candidates,match_events_to_repetitions
from ai_fitness_coach.analysis.repetitions import Repetition
from ai_fitness_coach.analysis.motion_signals import MotionSignalExtractor
import json


class SideSelectionTests(unittest.TestCase):
    def test_stable_tracking_prefers_existing_side_and_rearms_on_conflict(self):
        s=StableSideSelector()
        self.assertIsNone(s.update_tracking(dict(left=.9,right=.8),0).side)
        self.assertEqual(s.update_tracking(dict(left=.9,right=.8),.21).side,'left')
        self.assertEqual(s.update_tracking(dict(left=.71,right=.99),.25).side,'left')
        changed=s.update_tracking(dict(left=.2,right=.99),.3,cycle_active=True)
        self.assertIsNone(changed.side);self.assertTrue(changed.reset_measurements)
        self.assertIsNone(s.update_tracking(dict(right=.99),.4,cycle_active=True).side)
        self.assertIsNone(s.update_tracking(dict(right=.99),.5,cycle_active=False).side)
        acquired=s.update_tracking(dict(right=.99),.71)
        self.assertEqual(acquired.side,'right');self.assertTrue(acquired.reset_measurements)

    def test_visibility_is_not_active_side_decision_confidence(self):
        s=StableSideSelector(mode='active')
        for i in range(5):
            self.assertIsNone(s.update('right',i/10,confidence=.99).side)
        with self.assertRaises(ValueError):s.update_tracking(dict(right=.99),.5)
        self.assertIsNone(s.update('right',.5,confidence=.99,calibration_id='synthetic_fixture').side)
        self.assertEqual(s.update('right',.71,confidence=.99,calibration_id='synthetic_fixture').side,'right')
        self.assertIsNone(s.update(None,.8,confidence=0,calibration_id='synthetic_fixture').side)

    def test_gap_unknown_and_invalid_clock_do_not_preserve_side(self):
        s=StableSideSelector();s.update_tracking(dict(left=1),0);s.update_tracking(dict(left=1),.21)
        self.assertIsNone(s.update_tracking(dict(left=1),1).side)
        with self.assertRaises(ValueError):s.update_tracking(dict(left=1),1)
        with self.assertRaises(ValueError):StableSideSelector(hold_s=float('nan'))
        with self.assertRaises(ValueError):s.update_tracking(dict(left=2),1.1)


class CalibrationTests(unittest.TestCase):
    def poses(self):
        p=np.zeros((8,33,4),np.float32);p[:,:,3]=1
        for s,hip,knee,ankle,shoulder in [('left',23,25,27,11),('right',24,26,28,12)]:
            x=-.2 if s=='left' else .2
            p[:,hip,:3]=[x,0,0];p[:,knee,:3]=[x,-.5,0];p[:,ankle,:3]=[x,-1,0];p[:,shoulder,:3]=[x,1,0]
        p[2,27,:3]=[-.7,-.5,0]
        p[3,25,3]=.1;p[4,27,0]=np.nan;p[5,27,:3]=p[5,25,:3]
        return p

    def test_vectorized_knee_matches_frame_extractor_and_masks(self):
        p=self.poses();values,mask=knee_angle_sequence(p,'left')
        ex=MotionSignalExtractor(json.loads((ROOT/'configs/exercises.json').read_text(encoding='utf-8'))['exercises'])
        for i,frame in enumerate(p):
            actual=ex.extract('E01',frame,coordinate_space='world_xyz',tracking_side='left')
            self.assertEqual(bool(mask[i]),actual.valid)
            if actual.valid:self.assertAlmostEqual(values[i],actual.channels['motion'].values['knee_angle_deg'],places=6)
        self.assertAlmostEqual(values[2],90)
        self.assertFalse(mask[3:6].any())

    def test_anchor_gate_shape_and_side_rejection(self):
        p=self.poses();p[0,24,3]=0
        self.assertFalse(knee_angle_sequence(p,'left')[1][0])
        self.assertTrue(knee_angle_sequence(p,'left',require_world_anchors=False)[1][0])
        with self.assertRaises(ValueError):knee_angle_sequence(p,'ambiguous')
        with self.assertRaises(ValueError):knee_angle_sequence(np.zeros((5,26,4)),'left')

    def test_train_range_candidates_are_ordered_and_flat_ranges_rejected(self):
        ranges=[dict(p90=170+i%3,p10=90+i*2) for i in range(20)]
        candidates=fit_squat_candidates(ranges)
        self.assertLessEqual(len(candidates),8)
        self.assertTrue(all(c['baseline_threshold']>c['target_threshold'] and c['direction']==-1 for c in candidates))
        self.assertEqual(candidates,fit_squat_candidates(list(reversed(ranges))))
        with self.assertRaises(ValueError):fit_squat_candidates(ranges[:3])
        with self.assertRaises(ValueError):fit_squat_candidates([dict(p90=170,p10=169)]*20)

    def test_one_to_one_event_matching_keeps_duplicates_false_positive(self):
        references=[dict(first_frame='0',last_frame='60'),dict(first_frame='90',last_frame='150')]
        events=[Repetition('a','motion',.3,1.9,'unknown','unavailable'),
                Repetition('duplicate','motion',.4,2,'unknown','unavailable'),
                Repetition('b','motion',3.2,4.9,'unknown','unavailable')]
        result=match_events_to_repetitions(events,references)
        self.assertEqual((result['tp'],result['fp'],result['fn']),(2,1,0))


if __name__=='__main__':unittest.main()
