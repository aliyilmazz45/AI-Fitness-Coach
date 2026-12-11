"""Source units, holdout isolation and native temporal support for current13."""
import copy
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from ai_fitness_coach.data.current13 import rgb_repetition_windows, validate_current13
from ai_fitness_coach.data.training import CATALOG_IDS
from run_current13_pipeline import train_ready


def fixture():
    records, bags = [], []
    for partition in ['train', 'validation']:
        for i, exercise in enumerate(CATALOG_IDS):
            source = 'seven' if i < 7 else 'rehab24' if i < 12 else 'rehab26'
            row = dict(feature_path=f'{partition}/{exercise}.npy', source_path=f'{partition}/{exercise}.mp4',
                       source_id=source, exercise_id=exercise, class_index=i, partition=partition,
                       subject_id=f'{source}:{partition}', capture_group_id=f'{source}:{partition}:{exercise}',
                       source_sha256=f'{source}:{partition}:{exercise}', frames=100, source_domain='current_rgb_full_world')
            records.append(row)
            for form in [0, 1]:
                unit = {'seven': 'video', 'rehab24': 'repetition_core_view', 'rehab26': 'repetition'}[source]
                window = dict(window_start=0, window_stop=40)
                if source == 'rehab26':
                    window.update(support_velocity_predecessor_min=0, support_native_min=1, support_native_max=59)
                bags.append(dict(row, bag_id=f'{partition}/{exercise}/{form}', form_target=form, annotation_unit=unit,
                                 source_first_frame=0, source_last_frame=99, windows=[window]))
    return dict(schema='current13_conditional_bag_index_v1', catalog_ids=list(CATALOG_IDS), class_schema_version=3,
                source_domain='current_rgb_full_world', runtime_activation_allowed=False, global_person_independence_verified=False,
                test_arrays_opened=0, rehab24_exact_boundaries_verified=False, settings=dict(window_frames=40), recordings=records, bags=bags)


class Current13Tests(unittest.TestCase):
    def test_all_13_source_units_and_labels_valid(self):
        self.assertEqual(validate_current13(fixture())['usable_bags'], 52)

    def test_holdout_or_legacy_rejected_before_coordinate_loading(self):
        for key, value in [('partition', 'test'), ('source_domain', 'rehab26_legacy_estimated_world')]:
            index = fixture(); index['recordings'][0][key] = value
            with self.assertRaises(ValueError): validate_current13(index)

    def test_source_subject_cannot_cross_train_validation(self):
        index = fixture()
        index['recordings'][13]['subject_id'] = index['recordings'][0]['subject_id']
        with self.assertRaisesRegex(ValueError, 'split leakage'): validate_current13(index)

    def test_rep_frame_label_invention_and_missing_class_rejected(self):
        index = fixture(); index['bags'][0]['annotation_unit'] = 'repetition'
        with self.assertRaisesRegex(ValueError, 'supervision unit'): validate_current13(index)
        index = fixture(); index['bags'] = [b for b in index['bags'] if b['exercise_id'] != 'E13']
        with self.assertRaisesRegex(ValueError, 'All 13'): validate_current13(index)
        index = fixture(); index['bags'][0]['windows'][0]['form_target'] = 0
        with self.assertRaisesRegex(ValueError, 'invented frame'): validate_current13(index)

    def test_both_form_labels_required_per_class_partition(self):
        index = fixture()
        index['bags'][-1]['form_target'] = 0
        with self.assertRaisesRegex(ValueError, 'both source form labels'): validate_current13(index)

    def test_native_bounds_include_velocity_predecessor(self):
        x = np.ones((133, 314), np.float32)
        settings = dict(target_hz=20., window_frames=40, stride_frames=20,
                        minimum_normalized_fraction=.8, minimum_mean_joint_fraction=.45)
        windows = rgb_repetition_windows(x, 200, 30, 120, settings)
        self.assertTrue(windows)
        for w in windows:
            self.assertGreaterEqual(w['support_velocity_predecessor_min'], 30)
            self.assertLessEqual(w['support_native_max'], 120)
            self.assertNotIn('form_target', w)
        self.assertEqual(rgb_repetition_windows(x, 200, 30, 40, settings), [])
        with self.assertRaises(ValueError): rgb_repetition_windows(x, 200, 0, 200, settings)

    def test_native_support_tampering_rejected(self):
        index = fixture(); index['bags'][-1]['windows'][0]['support_velocity_predecessor_min'] = -1
        with self.assertRaisesRegex(ValueError, 'support crossed'): validate_current13(index)

    def test_supervisor_waits_and_does_not_restart_failed_writer(self):
        running = dict(run_id='frozen', status='running', completed_videos=3)
        self.assertFalse(train_ready(running, 'frozen'))
        complete = dict(run_id='frozen', status='complete_TRAIN_preprocessing_not_training_approval', completed_videos=27)
        self.assertTrue(train_ready(complete, 'frozen'))
        for row in [dict(running, status='failed_resumable'), dict(running, run_id='other')]:
            with self.assertRaises(ValueError): train_ready(row, 'frozen')


if __name__ == '__main__': unittest.main()
