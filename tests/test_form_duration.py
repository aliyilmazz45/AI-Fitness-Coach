from pathlib import Path
import sys
import unittest
import importlib.util
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from ai_fitness_coach.data.form_duration import rebuild_windows, assert_fold, grouped_folds, compare_duration_oof, stable_quality_windows


class DurationTests(unittest.TestCase):
    def test_exact_threshold_is_independent_of_float32_comparison_promotion(self):
        x = np.zeros((40, 314), np.float32)
        x[:32, 313] = 1
        mask = x[:, 132:165].copy().reshape(-1); mask[:594] = 1
        x[:, 132:165] = mask.reshape(40, 33)  # Exactly 45 percent, float32 mean rounds below .45.
        settings = dict(window_frames=40, stride_frames=20, minimum_normalized_fraction=.8, minimum_mean_joint_fraction=.45)
        self.assertEqual(len(stable_quality_windows(x, settings)), 1)
        x[0, 132] = 0
        self.assertEqual(stable_quality_windows(x, settings), [])

    def test_short_source_rep_is_recovered_without_crossing_bounds(self):
        x = np.ones((80, 314), np.float32)
        bag = dict(source_id='rehab26', native_frames=120, source_first_frame=10, source_last_frame=55)
        settings = dict(window_frames=40, stride_frames=20, minimum_normalized_fraction=.8, minimum_mean_joint_fraction=.45)
        self.assertEqual(rebuild_windows(bag, {}, x, settings), [])
        shorter = rebuild_windows(bag, {}, x, dict(settings, window_frames=20, stride_frames=10))
        self.assertTrue(shorter)
        for w in shorter:
            self.assertEqual(w['window_stop'] - w['window_start'], 20)
            self.assertGreaterEqual(w['support_velocity_predecessor_min'], 10)
            self.assertLessEqual(w['support_native_max'], 55)
            self.assertNotIn('form_target', w)

    def test_missing_pose_is_not_recovered_by_filling(self):
        x = np.zeros((80, 314), np.float32)
        bag = dict(source_id='seven')
        settings = dict(window_frames=20, stride_frames=10, minimum_normalized_fraction=.8, minimum_mean_joint_fraction=.45)
        self.assertEqual(rebuild_windows(bag, {}, x, settings), [])

    @unittest.skipUnless(importlib.util.find_spec('sklearn'), 'Training sklearn environment required')
    def test_internal_groups_are_source_TRAIN_only(self):
        rows = [dict(partition='train', source_id='source', subject_id=str(g), capture_group_id=str(g),
                     source_sha256=str(g), feature_path=str(g), class_index=0, exercise_id='E01', form_target=f, windows=[{}])
                for g in range(3) for f in [0, 1]]
        folds, _ = grouped_folds(rows, 42, 3)
        self.assertEqual(sorted(s for fold in folds for s in fold), ['0', '1', '2'])
        fit = [r for r in rows if r['subject_id'] != '0']; held = [r for r in rows if r['subject_id'] == '0']
        assert_fold(fit, held)
        with self.assertRaises(ValueError): assert_fold(fit, [dict(r, partition='validation') for r in held])
        with self.assertRaises(ValueError): assert_fold(fit, [dict(r, source_sha256='1') for r in held])

    @unittest.skipUnless(importlib.util.find_spec('sklearn'), 'Training sklearn environment required')
    def test_candidate_cannot_win_by_changing_references_or_labels(self):
        a = [dict(bag_id=str(i), source_id='source', exercise_id='E01', truth=i % 2, prediction=0) for i in range(8)]
        b = [dict(r, prediction=r['truth']) for r in a]
        gate = dict(minimum_pooled_macro_f1_gain=.02, minimum_equal_source_macro_f1_gain=.01,
                    minimum_common_covered_source_macro_f1_delta=-.02, common_covered_false_correct_must_not_increase=True)
        self.assertTrue(compare_duration_oof(a, b, gate)['candidate_passed'])
        with self.assertRaises(ValueError): compare_duration_oof(a, b[:-1], gate)
        with self.assertRaises(ValueError): compare_duration_oof(a, [dict(r, truth=1) for r in b], gate)


if __name__ == '__main__': unittest.main()
