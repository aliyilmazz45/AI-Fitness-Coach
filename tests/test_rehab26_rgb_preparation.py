"""TRAIN isolation and unverified timing must survive RGB preprocessing."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import prepare_rehab26_rgb as prep
import test_pose_cache as cache_tests


class Rehab26RGBPreparationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = prep.read_csv(prep.INPUTS[1])
        cls.roles = prep.read_csv(prep.INPUTS[2])
        cls.arrays = prep.read_csv(prep.INPUTS[3])
        cls.refs = prep.read_csv(prep.INPUTS[4])

    def test_all_views_of_train_people_and_no_holdout_header_open(self):
        selected = prep.train_queue(self.manifest, self.roles, self.arrays)
        self.assertEqual(len(selected), 27)
        self.assertEqual({r['source_partition'] for r in selected}, {'train'})
        self.assertEqual(len({r['capture_group_id'] for r in selected}), 9)
        # The plan may read headers only after TRAIN filtering.
        expected = {str(prep.ROOT / r['local_path']): r for r in selected}
        opened = []

        class Header:
            def __init__(self, name):
                self.row = expected[name]  # Fails immediately if any holdout is opened.
                opened.append(name)

            def isOpened(self): return True
            def release(self): pass
            def get(self, prop):
                return {prep.cv2.CAP_PROP_FRAME_COUNT: self.row['expected_frames'] + 10,
                        prep.cv2.CAP_PROP_FPS: 30., prep.cv2.CAP_PROP_FRAME_WIDTH: 1080,
                        prep.cv2.CAP_PROP_FRAME_HEIGHT: 1920}[prop]

        with patch.object(prep.cv2, 'VideoCapture', Header):
            result = prep.plan()
        self.assertEqual(len(opened), 27)
        self.assertEqual(result['legacy_RGB_frame_count_matches'], 0)
        self.assertFalse(result['annotation_transfer_allowed'])
        self.assertFalse(result['legacy_RGB_temporal_alignment_verified'])
        self.assertEqual(result['test_videos_opened'], 0)

    def test_role_mismatch_cannot_admit_a_holdout(self):
        manifest = copy.deepcopy(self.manifest)
        train = next(r for r in manifest if r['source_partition'] == 'train')
        holdout = next(r for r in manifest if r['source_partition'] == 'test')
        train['source_partition'], holdout['source_partition'] = 'test', 'train'
        with self.assertRaisesRegex(ValueError, 'role/class/subject'):
            prep.train_queue(manifest, self.roles, self.arrays)

    def test_duplicate_training_view_rejected(self):
        manifest = copy.deepcopy(self.manifest)
        indices = [i for i, r in enumerate(manifest) if r['source_partition'] == 'train']
        manifest[indices[1]] = dict(manifest[indices[0]])
        with self.assertRaisesRegex(ValueError, 'unique TRAIN'):
            prep.train_queue(manifest, self.roles, self.arrays)

    def test_legacy_intervals_are_not_RGB_supervision(self):
        row = prep.train_queue(self.manifest, self.roles, self.arrays)[0]
        result = prep.check_intervals(self.refs, row)
        self.assertFalse(result['transfer_to_RGB_allowed'])
        self.assertFalse(result['labels_assigned'])
        refs = copy.deepcopy(self.refs)
        ref = next(r for r in refs if r['local_path'] == row['legacy_source_path'])
        ref['last_frame'] = str(row['expected_frames'])
        with self.assertRaisesRegex(ValueError, 'out-of-bounds'):
            prep.check_intervals(refs, row)

    def test_complete_cache_to_features_and_resume_without_replacement(self):
        # A complete tiny decoded stream exercises the real cache and feature code.
        # This is a synthetic contract test, not dataset/model accuracy evidence.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'source.mp4'
            source.write_bytes(b'contract-fixture')
            row = dict(frames=3, fps=30., width=8, height=6, bytes=source.stat().st_size,
                       sha256=prep.sha256(source))
            spec = dict(model_sha256='contract-fixture', mediapipe_version='test')
            target = root / (prep.cache_key(row['sha256'], spec) + '.npz')
            prep.extract_video(source, row, target, spec, cache_tests.FakeEstimator,
                               capture_factory=lambda _: cache_tests.FakeCapture(), reserve_bytes=0)
            for name in [prep.INPUTS[7], prep.INPUTS[8]]:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes((prep.ROOT / name).read_bytes())
            settings = prep.load_config()
            destination = root / 'features'
            destination.mkdir()
            profile = {'measurement_joint_sets': {'right': ['right_shoulder', 'right_hip']}}
            with patch.object(prep, 'ROOT', root), patch.object(prep, 'FEATURES', destination):
                first = prep.features(row, target, spec, settings, profile)
                feature = root / first['feature_path']
                modified = feature.stat().st_mtime_ns
                self.assertEqual(first, prep.features(row, target, spec, settings, profile))
                self.assertEqual(feature.stat().st_mtime_ns, modified)
                self.assertFalse(first['training_approved'])
                self.assertEqual(first['quality']['pose_detected_frames'], 2)
                self.assertEqual(first['quality']['normalization_valid_frames'], 0)


if __name__ == '__main__':
    unittest.main()
