import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
if importlib.util.find_spec('torch') is None:
    raise unittest.SkipTest('Separate PyTorch training environment required')
import torch
import numpy as np
from ai_fitness_coach.training.form_probe import FrozenFormHead
from ai_fitness_coach.training.bags import TemporalBagNet
from ai_fitness_coach.features.bag_statistics import fit_statistics_scaler
from ai_fitness_coach.inference.form_probe import FrozenFormProbe
from ai_fitness_coach.data.pose_cache import sha256


class FrozenFormModelTests(unittest.TestCase):
    def test_form_training_cannot_modify_frozen_parent(self):
        torch.set_num_threads(2);torch.manual_seed(42)
        parent=TemporalBagNet().requires_grad_(False).eval()
        before={k:v.clone() for k,v in parent.state_dict().items()}
        with torch.inference_mode():latent=parent.encode(torch.randn(2,40,314))
        head=FrozenFormHead();head.train()
        # Clone outside inference mode: this input is used by a trainable layer.
        x=torch.cat([latent,latent,latent],dim=1).clone()
        embed=parent.exercise_embedding(torch.tensor([0,1])).detach().clone()
        torch.nn.functional.cross_entropy(head(x,embed),torch.tensor([0,1])).backward()
        self.assertIsNotNone(head.head[-1].weight.grad)
        for k,v in parent.state_dict().items():torch.testing.assert_close(v,before[k],rtol=0,atol=0)
        self.assertTrue(all(p.grad is None for p in parent.parameters()))

    def test_probe_roundtrip_domain_parent_scope_and_checksum_guards(self):
        torch.manual_seed(42);model=FrozenFormHead();model.eval()
        x=np.zeros((2,144),np.float32)
        meta=dict(schema='frozen_encoder_video_form_v1',runtime_activation_allowed=False,final_test_evaluated=False,
            output_unit='complete_source_video',class_schema_version=3,variant='mean_std_max',
            supported_exercise_indices=list(range(7)),source_domain='current_rgb_full_world',
            model_config=dict(statistics_dim=144,embedding_dim=8),
            frozen_exercise_embeddings=np.zeros((13,8)).tolist(),parent_checkpoint_sha256='parent',
            statistics_scaler=fit_statistics_scaler(x,partition='train'))
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'best.pt';torch.save(dict(state_dict=model.state_dict(),metadata=meta),path)
            path.with_suffix('.metadata.json').write_text(json.dumps(dict(meta,checkpoint_sha256=sha256(path))))
            with self.assertRaises(ValueError):FrozenFormProbe(path)
            restored=FrozenFormProbe(path,allow_research=True)
            kwargs=dict(source_domain='current_rgb_full_world',parent_checkpoint_sha256='parent')
            p=restored.predict_statistics(x,[0,6],**kwargs)
            np.testing.assert_allclose(p.sum(1),1)
            with self.assertRaises(ValueError):restored.predict_statistics(x,[0,7],**kwargs)
            with self.assertRaises(ValueError):restored.predict_statistics(x,[0,1],**{**kwargs,'source_domain':'other'})
            with self.assertRaises(ValueError):restored.predict_statistics(x,[0,1],**{**kwargs,'parent_checkpoint_sha256':'other'})
            path.write_bytes(b'changed')
            with self.assertRaises(ValueError):FrozenFormProbe(path,allow_research=True)
