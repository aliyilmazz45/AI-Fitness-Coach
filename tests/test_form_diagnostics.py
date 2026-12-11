from pathlib import Path
import sys
import unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from ai_fitness_coach.data.form_diagnostics import longest_run,visibility_diagnosis,match_source_pairs,paired_feature_effect


class FormDiagnosticsTests(unittest.TestCase):
    def test_chain_diagnosis_distinguishes_any_complete_side_and_overlapping_joint_loss(self):
        x=np.zeros((6,314));x[:,313]=1;x[:,132:165]=1;x[:,99:132]=1
        x[:3,132+11]=0;x[:3,99+11]=0
        x[2:5,132+12]=0;x[2:5,99+12]=0
        profile=dict(measurement_joint_sets=dict(left=['left_shoulder'],right=['right_shoulder']))
        d=visibility_diagnosis(x,profile,partition='train')
        self.assertAlmostEqual(d['core_fraction'],5/6)
        self.assertEqual(d['blocked_frame_missing_by_joint']['left_shoulder'],1)
        self.assertEqual(d['blocked_frame_missing_by_joint']['right_shoulder'],1)
        self.assertEqual(d['longest_missing_run_frames'],1)
        self.assertEqual(longest_run([True,True,False,True]),2)
        with self.assertRaises(ValueError):visibility_diagnosis(x,profile,partition='validation')

    def row(self,label,view='front',group='g',vector=None):
        return dict(partition='train',source_subject_id='source_001',exercise_id='E01',camera_view=view,
                    subject_group=group,form_target=label,vector=vector or [1.])

    def test_pairing_never_matches_different_views_or_silently_picks_ambiguous_labels(self):
        rows=[self.row(0),self.row(1),self.row(0,'side')]
        pairs,qa=match_source_pairs(rows)
        self.assertEqual(len(pairs),1);self.assertEqual(qa['unmatched_source_cells'],1)
        pairs,qa=match_source_pairs(rows+[self.row(1)])
        self.assertFalse(pairs);self.assertEqual(qa['ambiguous_source_cells'],1)
        with self.assertRaises(ValueError):match_source_pairs([self.row(0),self.row(1,group='other')])
        with self.assertRaises(ValueError):match_source_pairs([{**self.row(0),'partition':'test'}])

    def test_effect_uses_paired_finite_values_and_never_invents_constant_scale_effect(self):
        pairs=[(self.row(0,vector=[1]),self.row(1,vector=[3])),
               (self.row(0,vector=[2]),self.row(1,vector=[4]))]
        d=paired_feature_effect(pairs,0)
        self.assertEqual(d['median_bad_minus_good'],2);self.assertEqual(d['direction_consistency'],1)
        self.assertEqual(d['robust_effect'],4)
        d=paired_feature_effect([pairs[0],(self.row(0,vector=[None]),self.row(1))],0)
        self.assertEqual(d['pairs'],1);self.assertIsNone(d['robust_effect'])
