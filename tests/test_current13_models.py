"""Synthetic model contracts only; these are not dataset performance results."""
import json
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'Torch training environment required')
class Current13ModelTests(unittest.TestCase):
    def test_entire_training_comparison_with_synthetic_contract_fixture(self):
        # Real optimizer/evaluation/save/reload for both architectures, isolated
        # in a temporary directory. No generated metric is a dataset result.
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
        from test_current13 import fixture
        import train_current13
        from ai_fitness_coach.data.pose_cache import sha256
        real_root = train_current13.ROOT
        config = json.loads((real_root / 'configs/current13_pipeline.json').read_text())
        config.update(max_epochs=1, batch_size=64)
        index = fixture(); index['settings'] = config
        index['feature_config'] = json.loads((real_root / 'configs/features.json').read_text())
        index['provenance_sha256'] = {}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for i, row in enumerate(index['recordings']):
                path = root / row['feature_path']; path.parent.mkdir(parents=True, exist_ok=True)
                x = np.random.default_rng(i).normal(size=(100, 314)).astype(np.float32)
                x[:, 99:165] = 1; x[:, 264:297] = 1; x[:, 305:314] = 1
                np.save(path, x, allow_pickle=False); row['feature_sha256'] = sha256(path)
            parent = root / 'results/current13_preparation/contract'
            parent.mkdir(parents=True)
            path = parent / 'index.json'; path.write_text(json.dumps(index))
            (parent.parent / 'latest.json').write_text(json.dumps(dict(index_path=path.relative_to(root).as_posix())))
            registry = root / 'results/source_model_registry.json'; registry.write_text('{"synthetic_contract_fixture": true}')
            before = sha256(registry)
            files = ['scripts/train_current13.py', 'scripts/train_temporal_bags.py',
                     'src/ai_fitness_coach/data/current13.py', 'src/ai_fitness_coach/inference/current13.py',
                     'src/ai_fitness_coach/features/scaling.py', 'src/ai_fitness_coach/training/bags.py',
                     'src/ai_fitness_coach/training/models.py']
            for name in files:
                destination = root / name; destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes((real_root / name).read_bytes())
            with patch.object(train_current13, 'ROOT', root), patch.object(torch, 'set_num_interop_threads'), contextlib.redirect_stdout(io.StringIO()):
                train_current13.train()
            pointer = json.loads((root / 'results/current13_training/latest.json').read_text())
            summary = json.loads((root / pointer['summary_path']).read_text())
            self.assertEqual(set(summary['architectures']), {'gru', 'cnn'})
            self.assertTrue(all(r['reload_reproduced'] for r in summary['architectures'].values()))
            self.assertFalse(summary['final_test_evaluated'])
            self.assertFalse(summary['runtime_activation_allowed'])
            self.assertEqual(sha256(registry), before)
            import verify_current13
            with patch.object(verify_current13, 'ROOT', root), contextlib.redirect_stdout(io.StringIO()):
                verify_current13.verify()
            verification = json.loads((root / pointer['summary_path']).with_name('verification.json').read_text())
            self.assertTrue(verification['passed'])
            self.assertTrue(verification['scaler_TRAIN_refit_reproduced'])
            import report_current13
            (root / 'docs').mkdir()
            with patch.object(report_current13, 'ROOT', root), contextlib.redirect_stdout(io.StringIO()):
                report_current13.report()
            self.assertTrue((root / 'docs/CURRENT13_RESULTS.md').exists())
            self.assertTrue((root / pointer['summary_path']).with_name('report.html').exists())

    def test_checkpoint_roundtrip_domain_and_runtime_guards(self):
        from ai_fitness_coach.data.training import CATALOG_IDS
        from ai_fitness_coach.data.pose_cache import sha256
        from ai_fitness_coach.features.scaling import MaskedStandardizer
        from ai_fitness_coach.inference.current13 import Current13Checkpoint
        from ai_fitness_coach.training.bags import TemporalBagNet
        torch.set_num_threads(2)
        scaler = MaskedStandardizer()
        scaler.fit_recording(np.ones((80, 314), np.float32), partition='train'); scaler.freeze()
        model_config = dict(architecture='gru', feature_dim=314, num_classes=13, projection_dim=8, hidden_dim=8, dropout=0.)
        model = TemporalBagNet(**model_config)
        meta = dict(schema='current13_conditional_checkpoint_v1', class_schema_version=3, feature_schema='world_torso_v1',
                    catalog_ids=list(CATALOG_IDS), trained_exercise_ids=list(CATALOG_IDS), form_trained_exercise_ids=list(CATALOG_IDS),
                    source_domain='current_rgb_full_world', output_unit='source_annotation_bag', feature_dim=314, window_frames=40,
                    runtime_activation_allowed=False, global_person_independence_verified=False, final_test_evaluated=False,
                    rehab24_exact_boundaries_verified=False, model_config=model_config, scaler=scaler.to_dict())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'contract_only.pt'
            torch.save(dict(metadata=meta, state_dict=model.state_dict()), path)
            sidecar = dict(meta, checkpoint_sha256=sha256(path))
            path.with_suffix('.metadata.json').write_text(json.dumps(sidecar))
            with self.assertRaises(ValueError): Current13Checkpoint(path)
            loaded = Current13Checkpoint(path, allow_conditional_research=True)
            prediction = loaded.predict_source_unit(np.ones((2, 40, 314), np.float32), source_domain='current_rgb_full_world', exercise_id='E13')
            self.assertEqual(prediction['exercise_probabilities'].shape, (13,))
            self.assertEqual(prediction['form_probabilities'].shape, (2,))
            self.assertFalse(prediction['runtime_activation_allowed'])
            empty = loaded.predict_source_unit(np.empty((0, 40, 314), np.float32), source_domain='current_rgb_full_world')
            self.assertIsNone(empty['form_probabilities'])
            with self.assertRaises(ValueError): loaded.predict_source_unit(np.ones((1, 40, 314)), source_domain='rehab26_legacy_estimated_world')
            sidecar['runtime_activation_allowed'] = True
            path.with_suffix('.metadata.json').write_text(json.dumps(sidecar))
            with self.assertRaises(ValueError): Current13Checkpoint(path, allow_conditional_research=True)


if __name__ == '__main__': unittest.main()
