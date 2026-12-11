import json
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
from ai_fitness_coach.analysis.arm_calibration import arm_angle_sequence
from ai_fitness_coach.analysis.observability import joint_loss_summary,phase_variants,improves_count_baseline
from calibrate_arm_counters import replay


class ArmObservabilityTests(unittest.TestCase):
    def poses(self):
        p=np.zeros((6,33,4),np.float32);p[:,:,3]=1
        p[:,23,:3]=[-.2,0,0];p[:,24,:3]=[.2,0,0]
        p[:,12,:3]=[.2,1,0];p[:,14,:3]=[.4,.7,.1]
        return p

    def test_wrist_only_mask_changes_no_valid_angles_or_other_joint_guards(self):
        p=self.poses();p[0,16,:]=np.nan;p[1,16,3]=.2
        p[2,14,3]=.1;p[3,12,0]=np.nan;p[4,24,3]=.1
        for exercise in ['E10','E13']:
            for kind in ['signed_plane','elevation']:
                args=dict(coordinate_space='world_xyz',signal_kind=kind)
                old=arm_angle_sequence(p,exercise,**args)
                new=arm_angle_sequence(p,exercise,joint_policy='count_without_wrist',**args)
                np.testing.assert_array_equal(old[1],[False,False,False,False,False,True])
                np.testing.assert_array_equal(new[1],[True,True,False,False,False,True])
                np.testing.assert_array_equal(old[0][old[1]],new[0][old[1]])
                np.testing.assert_array_equal(old[2][old[1]],new[2][old[1]])
        with self.assertRaises(ValueError):arm_angle_sequence(p,'E10',coordinate_space='world_xyz',joint_policy='drop_all')

    def test_diagnosis_distinguishes_wrist_only_from_overlapping_loss(self):
        p=self.poses();p[0,16,3]=.2;p[1,16,3]=.2;p[1,14,3]=.2
        p[2,12,0]=np.nan
        r=joint_loss_summary(p,.7)
        self.assertEqual(r['wrist_only_missing_frames'],1)
        self.assertEqual(r['missing_by_joint']['right_wrist'],2)
        self.assertEqual(r['all_chain_visible_frames'],3)
        for bands in r['visibility_bands_by_joint'].values():self.assertEqual(sum(bands.values()),6)
        with self.assertRaises(ValueError):joint_loss_summary(p,float('nan'))

    def candidate(self):
        return dict(baseline_threshold=24.25,target_threshold=32.03,direction=1,
                    phase_hold_s=.08,min_cycle_s=.6,max_cycle_s=12,signal_kind='elevation')

    def test_margin_is_bounded_by_phase_band_not_blanket_degrees(self):
        review=json.loads((ROOT/'configs/arm_observability_review.json').read_text())
        baseline=self.candidate();variants=phase_variants(baseline,review)
        margin=variants[1]
        self.assertAlmostEqual(margin['baseline_threshold']-baseline['baseline_threshold'],.389)
        self.assertAlmostEqual(margin['target_threshold']-margin['baseline_threshold'],7.002)
        self.assertEqual(baseline,self.candidate())
        review['phase_margin_fraction_per_end']=.5
        with self.assertRaises(ValueError):phase_variants(baseline,review)

    def test_selection_rejects_more_false_positives_even_with_higher_f1(self):
        baseline=dict(event_f1=.45,fp=1,count_mae=78)
        self.assertTrue(improves_count_baseline(baseline,dict(event_f1=.6,fp=1,count_mae=60)))
        self.assertFalse(improves_count_baseline(baseline,dict(event_f1=.6,fp=2,count_mae=60)))
        self.assertFalse(improves_count_baseline(baseline,baseline))
        self.assertFalse(improves_count_baseline(baseline,dict(event_f1=.6,fp=1,count_mae=79)))

    def test_tolerances_do_not_make_stationary_or_partial_motion_full_repetitions(self):
        review=json.loads((ROOT/'configs/arm_observability_review.json').read_text())
        settings=json.loads((ROOT/'configs/arm_calibration.json').read_text())
        values=np.tile(np.r_[np.full(15,20.),np.linspace(20,28,20),np.linspace(28,20,20),np.full(15,20.)],2)
        seq=dict(values=values,mask=np.ones(len(values),bool),references=[],sha256='fixture',
                 row=dict(local_path='fixture',subject_id='fixture',capture_group_id='fixture'))
        for candidate in phase_variants(self.candidate(),review):
            r=replay(seq,candidate,settings)
            self.assertEqual(r['predicted'],0)
            seq['values']=np.full(len(values),20.)
            self.assertEqual(replay(seq,candidate,settings)['predicted'],0)
            seq['values']=values


if __name__=='__main__':unittest.main()
