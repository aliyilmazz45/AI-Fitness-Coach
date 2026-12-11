import importlib.util,json,hashlib,tempfile
from pathlib import Path
import sys,unittest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
if importlib.util.find_spec('torch') is None:raise unittest.SkipTest('Offline PyTorch training environment required')
import torch
import numpy as np
from ai_fitness_coach.training.models import TemporalExerciseNet
from ai_fitness_coach.features.scaling import MaskedStandardizer
from ai_fitness_coach.inference.temporal import TemporalCheckpoint
from ai_fitness_coach.data.training import CATALOG_IDS,PILOT_IDS


class TemporalModelTests(unittest.TestCase):
    def test_both_architectures_emit_13_classes_and_conditioned_binary_form(self):
        torch.set_num_threads(2)
        for architecture in ['gru','cnn']:
            model=TemporalExerciseNet(architecture=architecture);model.eval()
            x=torch.zeros(3,40,314);known=torch.tensor([0,9,12])
            logits,forms=model(x,known)
            self.assertEqual(tuple(logits.shape),(3,13));self.assertEqual(tuple(forms.shape),(3,2))
            self.assertTrue(torch.isfinite(logits).all());self.assertTrue(torch.isfinite(forms).all())
            changed_condition,_=model(x,torch.tensor([12,0,9]))
            torch.testing.assert_close(logits,changed_condition)  # Manual form context must not leak the class label into recognition.
            _,predicted_form=model(x)
            self.assertEqual(tuple(predicted_form.shape),(3,2))

    def test_backward_reaches_shared_encoder_and_both_heads(self):
        model=TemporalExerciseNet();x=torch.randn(4,40,314);y=torch.tensor([0,9,12,0])
        logits,form=model(x,y)
        loss=torch.nn.functional.cross_entropy(logits,y)+torch.nn.functional.cross_entropy(form,torch.tensor([0,1,0,1]))
        loss.backward()
        for parameter in [model.project[0].weight,model.exercise_head.weight,model.form_head[-1].weight]:
            self.assertIsNotNone(parameter.grad);self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_checkpoint_reload_scope_domain_shape_and_checksum_guards(self):
        model=TemporalExerciseNet();scaler=MaskedStandardizer()
        x=np.zeros((40,314),np.float32);x[:,132:165]=1;x[:,313]=1
        scaler.fit_recording(x,partition='train');scaler.freeze()
        metadata=dict(schema='temporal_checkpoint_v1',num_exercise_classes=13,catalog_ids=list(CATALOG_IDS),
            class_schema_version=3,coordinate_space='world_xyz',
            trained_exercise_ids=list(PILOT_IDS),runtime_activation_allowed=False,feature_schema='world_torso_v1',feature_dim=314,
            form_trained_exercise_ids=list(PILOT_IDS),
            source_domain='fixture_world',window_frames=40,model_config=dict(architecture='gru'),scaler=scaler.to_dict())
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'best.pt';torch.save(dict(metadata=metadata,state_dict=model.state_dict()),path)
            sidecar=dict(metadata,checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            path.with_suffix('.metadata.json').write_text(json.dumps(sidecar))
            with self.assertRaises(ValueError):TemporalCheckpoint(path)
            restored=TemporalCheckpoint(path,allow_incomplete_research=True)
            prediction=restored.predict(x,source_domain='fixture_world',known_exercise_index=0)
            self.assertAlmostEqual(float(prediction['exercise_probabilities'].sum()),1.,places=5)
            self.assertTrue(prediction['research_only'])
            with self.assertRaises(ValueError):restored.predict(x,source_domain='wrong')
            with self.assertRaises(ValueError):restored.predict(x,source_domain='fixture_world',known_exercise_index=1)
            with self.assertRaises(ValueError):restored.predict(x[:-1],source_domain='fixture_world')
            with path.open('ab') as stream:stream.write(b'changed')
            with self.assertRaises(ValueError):TemporalCheckpoint(path,allow_incomplete_research=True)
