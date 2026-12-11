import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'Torch environment required')
class DurationModelTests(unittest.TestCase):
    def test_variable_duration_form_gradients_and_strict_checkpoint(self):
        from ai_fitness_coach.training.form_only import FormOnlyBagCNN
        from ai_fitness_coach.features.scaling import MaskedStandardizer
        from ai_fitness_coach.inference.duration_form import DurationFormCheckpoint
        from ai_fitness_coach.data.training import CATALOG_IDS
        from ai_fitness_coach.data.pose_cache import sha256
        torch.set_num_threads(2)
        mc = dict(feature_dim=314, projection_dim=8, hidden_dim=8, dropout=0.)
        model = FormOnlyBagCNN(**mc)
        for duration in [20, 40]:
            loss = torch.nn.functional.cross_entropy(model.forward_bags(torch.ones(2, duration, 314), torch.tensor([0, 1]), torch.tensor([0, 12])), torch.tensor([0, 1]))
            model.zero_grad(); loss.backward()
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.project.parameters()))
        scaler = MaskedStandardizer(); scaler.fit_recording(np.ones((40, 314), np.float32), partition='train'); scaler.freeze()
        meta = dict(schema='duration_form_checkpoint_v1', window_frames=20, feature_schema='world_torso_v1', feature_dim=314,
                    source_domain='current_rgb_full_world', runtime_activation_allowed=False, final_test_evaluated=False,
                    recognizer_weights_changed=False, class_schema_version=3, output_unit='source_annotation_bag_manual_exercise',
                    trained_exercise_ids=list(CATALOG_IDS), fit_subjects=['train'], heldout_subjects=[],
                    training_scope='all_source_TRAIN_final', model_config=mc, scaler=scaler.to_dict())
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / 'fixture.pt'
            torch.save(dict(metadata=meta, state_dict=model.state_dict()), p)
            sidecar = dict(meta, checkpoint_sha256=sha256(p)); p.with_suffix('.metadata.json').write_text(json.dumps(sidecar))
            with self.assertRaises(ValueError): DurationFormCheckpoint(p)
            restored = DurationFormCheckpoint(p, allow_research=True)
            self.assertEqual(restored.predict_source_unit(np.ones((1, 20, 314), np.float32), 'E13')['form_probabilities'].shape, (2,))
            self.assertIsNone(restored.predict_source_unit(np.empty((0, 20, 314), np.float32), 'E13')['form_probabilities'])
            with self.assertRaises(ValueError): restored.predict_source_unit(np.ones((1, 40, 314)), 'E13')
            sidecar['runtime_activation_allowed'] = True; p.with_suffix('.metadata.json').write_text(json.dumps(sidecar))
            with self.assertRaises(ValueError): DurationFormCheckpoint(p, allow_research=True)


if __name__ == '__main__': unittest.main()
