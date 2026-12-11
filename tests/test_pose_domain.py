from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from ai_fitness_coach.analysis.pose_domain import compare_world_poses,require_training_source


class PoseDomainTests(unittest.TestCase):
    def poses(self):
        rng=np.random.default_rng(42);x=rng.normal(size=(6,33,4)).astype(np.float32);x[:,:,3]=.9;return x

    def compare(self,a,b,ids=None):
        ids=np.arange(len(a)) if ids is None else ids
        return compare_world_poses(a,b,ids,ids,reference_space='world_xyz',current_space='world_xyz',profile={'measurement_joint_sets':{'right':['right_shoulder','right_elbow','right_wrist','right_hip']}})

    def test_identical_pose_zero_error_without_domain_approval(self):
        x=self.poses();r=self.compare(x,x)
        self.assertEqual(r['normalized_joint_error_torso_units']['maximum'],0)
        self.assertEqual(r['visibility_mask_agreement'],1);self.assertFalse(r['domain_equivalence_verified'])

    def test_no_common_observation_is_not_perfect_zero(self):
        x=self.poses();x[:,:,3]=0;r=self.compare(x,x)
        self.assertIsNone(r['normalized_joint_error_torso_units']['mean']);self.assertIsNone(r['angle_error_degrees']['mean']);self.assertIsNone(r['visible_jaccard'])
        self.assertEqual(r['normalized_joint_error_torso_units']['count'],0)

    def test_visible_perturbation_changes_measured_geometry(self):
        x=self.poses();y=x.copy();y[:,16,0]+=.1
        self.assertGreater(self.compare(x,y)['normalized_joint_error_torso_units']['mean'],0)
        y[:,:,3]=0;r=self.compare(x,y);self.assertEqual(r['common_visible'],0);self.assertLess(r['visibility_mask_agreement'],1)

    def test_frame_alignment_coordinate_and_train_guards(self):
        x=self.poses();profile={'measurement_joint_sets':{'right':['right_wrist']}}
        with self.assertRaises(ValueError):compare_world_poses(x,x,np.arange(6),np.arange(6)+1,reference_space='world_xyz',current_space='world_xyz',profile=profile)
        with self.assertRaises(ValueError):compare_world_poses(x,x,np.arange(6),np.arange(6),reference_space='image_pixel_xy',current_space='world_xyz',profile=profile)
        with self.assertRaises(ValueError):require_training_source(dict(partition='test',source_id='rehab26',exercise_id='E13'),source_id='rehab26',exercise_id='E13')


if __name__=='__main__':unittest.main()
