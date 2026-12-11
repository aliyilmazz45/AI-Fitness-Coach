from pathlib import Path
import json
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ai_fitness_coach.features.quality import (
    JOINT_INDEX, joint_validity, required_joint_quality, normalization_available,
)
from ai_fitness_coach.features.world import WorldFeatureEncoder


class PoseQualityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profiles = {e['id']: e for e in json.loads((ROOT/'configs/exercises.json').read_text(encoding='utf-8'))['exercises']}

    def test_single_side_requires_one_complete_chain(self):
        p = self.profiles['E01']
        mask = np.ones((2, 33), bool)
        mask[0, JOINT_INDEX['right_knee']] = False
        self.assertTrue(required_joint_quality(mask[:1], p)[0])
        mask[1, JOINT_INDEX['right_knee']] = False
        mask[1, JOINT_INDEX['left_ankle']] = False
        self.assertFalse(required_joint_quality(mask[1:], p)[0])

    def test_source_side_is_required_and_bilateral_does_not_fallback(self):
        mask = np.ones((1, 33), bool); mask[:,JOINT_INDEX['left_ankle']] = False
        p = self.profiles['E11']
        self.assertFalse(required_joint_quality(mask, p)[0])
        self.assertTrue(required_joint_quality(mask, p, source_side='right')[0])
        self.assertFalse(required_joint_quality(mask, p, source_side='left')[0])
        mask[:,JOINT_INDEX['left_wrist']] = False
        self.assertFalse(required_joint_quality(mask, self.profiles['E03'])[0])

    def test_image_bounds_and_unknown_pixels(self):
        p = np.ones((1,33,4), np.float32)*0.5; p[:,:,3] = 1
        p[0,0,0] = 1.1; p[0,1,2] = np.nan
        self.assertFalse(joint_validity(p, coordinate_space='image_normalized_xy')[0,:2].any())
        self.assertTrue(joint_validity(p, coordinate_space='world_xyz')[0,0])
        with self.assertRaises(ValueError): joint_validity(p, coordinate_space='image_pixel_xy')

    def test_optional_ear_does_not_block_shoulder_motion(self):
        mask = np.ones((1,33),bool); mask[:,JOINT_INDEX['right_ear']]=False
        self.assertTrue(required_joint_quality(mask, self.profiles['E13'])[0])
        mask[:,JOINT_INDEX['right_shoulder']]=False
        self.assertFalse(required_joint_quality(mask, self.profiles['E13'])[0])
        self.assertEqual(len(self.profiles),13)
        for p in self.profiles.values():
            self.assertTrue(all(names for names in p['measurement_joint_sets'].values()))
            self.assertTrue(all(n in JOINT_INDEX for names in p['measurement_joint_sets'].values() for n in names))

    def test_vectorized_normalization_matches_streaming_encoder(self):
        rng=np.random.default_rng(42);p=rng.normal(size=(20,33,4)).astype(np.float32)
        p[:,:,3]=rng.uniform(0,1,(20,33));p[:5,:,3]=1
        expected=[];encoder=WorldFeatureEncoder()
        for i, frame in enumerate(p):expected.append(encoder.encode(frame,i/30,coordinate_space='world_xyz').normalization_valid)
        np.testing.assert_array_equal(normalization_available(p),expected)


if __name__ == '__main__': unittest.main()
