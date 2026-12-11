"""Numerical and causal contracts, independent of datasets and model weights."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ai_fitness_coach.features.world import (
    FEATURE_DIM, WorldFeatureEncoder, causal_resample, encode_sequence, load_config,
)


def pose():
    p = np.zeros((33, 4), np.float32)
    p[:, 3] = 1
    p[23, :3], p[24, :3] = [-0.2, 0, 0], [0.2, 0, 0]
    p[11, :3], p[12, :3] = [-0.2, -1, 0], [0.2, -1, 0]
    p[13, :3], p[15, :3] = [-0.8, -1, 0], [-0.8, -1.7, 0]
    return p


class WorldFeatureTests(unittest.TestCase):
    def test_translation_scale_invariance_and_rotation_preserved(self):
        p = pose()
        q = p.copy(); q[:, :3] = p[:, :3] * 3.2 + [4, -6, 2]
        a = WorldFeatureEncoder().encode(p, 0, coordinate_space="world_xyz")
        b = WorldFeatureEncoder().encode(q, 0, coordinate_space="world_xyz")
        np.testing.assert_allclose(a.vector, b.vector, atol=2e-6)
        self.assertAlmostEqual(float(a.vector[297]), 0.5)
        q = p.copy(); q[:, :3] *= [-1, 1, -1]
        c = WorldFeatureEncoder().encode(q, 0, coordinate_space="world_xyz")
        self.assertFalse(np.allclose(a.vector[:99], c.vector[:99]))
        np.testing.assert_array_equal(p, pose())  # Raw landmarks are not modified.

    def test_missing_anchors_low_visibility_and_nan_are_masked(self):
        p = pose(); p[15, 0] = np.nan; p[13, 3] = 0.1
        p[12, 3] = 0.1  # One visible torso side still supplies the scale.
        f = WorldFeatureEncoder().encode(p, 0, coordinate_space="world_xyz")
        self.assertTrue(f.normalization_valid)
        self.assertFalse(f.joint_mask[[12, 13, 15]].any())
        self.assertFalse(f.angle_mask[0])
        self.assertTrue(np.isfinite(f.vector).all())
        p[24, 3] = 0.1
        f = WorldFeatureEncoder().encode(p, 0, coordinate_space="world_xyz")
        self.assertFalse(f.normalization_valid)
        self.assertFalse(f.joint_mask.any())
        f = WorldFeatureEncoder().encode(None, 0, coordinate_space="world_xyz")
        self.assertFalse(f.vector.any())

    def test_velocity_gap_visibility_loss_and_recording_reset(self):
        e = WorldFeatureEncoder(); p = pose()
        e.encode(p, 0, coordinate_space="world_xyz")
        p[15, 0] += 0.1
        f = e.encode(p, 0.05, coordinate_space="world_xyz")
        self.assertAlmostEqual(float(f.vector[165 + 15 * 3]), 2.0, places=4)
        e.encode(None, 0.1, coordinate_space="world_xyz")
        self.assertFalse(e.encode(p, 0.15, coordinate_space="world_xyz").velocity_mask.any())
        self.assertFalse(e.encode(p, 1, coordinate_space="world_xyz").velocity_mask.any())
        e.reset()
        self.assertFalse(e.encode(p, 0, coordinate_space="world_xyz").velocity_mask.any())

    def test_stream_offline_parity_and_future_causality(self):
        p = np.stack([pose()] * 5); t = np.arange(5) / 20
        p[2:, 15, 0] += 0.1
        e = WorldFeatureEncoder()
        live = np.stack([e.encode(x, y, coordinate_space="world_xyz").vector for x, y in zip(p, t)])
        offline = encode_sequence(p, t, coordinate_space="world_xyz")
        np.testing.assert_array_equal(live, offline)
        p[4, :, :3] += 99
        changed = encode_sequence(p, t, coordinate_space="world_xyz")
        np.testing.assert_array_equal(changed[:4], offline[:4])
        self.assertEqual(offline.shape, (5, FEATURE_DIM))
        self.assertEqual(load_config()["feature_dim"], FEATURE_DIM)

    def test_resampling_never_uses_future_or_bridges_long_gap(self):
        x = np.ones((3, FEATURE_DIM), np.float32); x[1] *= 2; x[2] *= 3
        out, times, mask = causal_resample(x, [0, 0.08, 0.4], target_hz=20, max_age_s=0.1)
        self.assertEqual(out[1, 0], 1)  # 0.05 cannot use the 0.08 observation.
        self.assertEqual(out[2, 0], 2)
        self.assertFalse(mask[4:8].any())
        self.assertFalse(out[4:8].any())
        self.assertEqual(out[-1, 0], 3)
        self.assertAlmostEqual(times[-1], 0.4)

    def test_reject_space_shape_and_nonmonotonic_time(self):
        e = WorldFeatureEncoder()
        with self.assertRaises(ValueError):
            e.encode(pose(), 0, coordinate_space="image_pixel_xy")
        with self.assertRaises(ValueError):
            e.encode(np.zeros((26, 4)), 0, coordinate_space="world_xyz")
        e.encode(pose(), 1, coordinate_space="world_xyz")
        with self.assertRaises(ValueError):
            e.encode(pose(), 1, coordinate_space="world_xyz")
        with self.assertRaises(ValueError):
            causal_resample(np.zeros((2, FEATURE_DIM)), [1, 0])


if __name__ == "__main__":
    unittest.main()
