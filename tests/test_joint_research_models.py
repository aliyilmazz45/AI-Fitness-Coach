from pathlib import Path
import json,sys,tempfile,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
try:import torch
except ImportError:raise unittest.SkipTest('PyTorch is checked in the training environment')
from ai_fitness_coach.data.pose_cache import sha256
from ai_fitness_coach.data.training import CATALOG_IDS
from ai_fitness_coach.training.bags import TemporalBagNet
from ai_fitness_coach.features.scaling import MaskedStandardizer
from ai_fitness_coach.inference.joint_research import JointResearchCheckpoint
from ai_fitness_coach.inference.bags import TemporalBagCheckpoint


class JointResearchModelTests(unittest.TestCase):
    def test_no_form_no_live_and_domain_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'final.pt';config=dict(architecture='gru',feature_dim=314,num_classes=13,projection_dim=8,hidden_dim=8,dropout=0.)
            model=TemporalBagNet(**config)
            with torch.no_grad():model.exercise_head.weight.zero_();model.exercise_head.bias.zero_();model.exercise_head.bias[12]=20
            scaler=MaskedStandardizer();scaler.fit_recording(np.ones((40,314),np.float32),partition='train');scaler.freeze()
            domains={e:['current_rgb_full_world'] if e!='E13' else ['rehab26_legacy_estimated_world'] for e in CATALOG_IDS}
            meta=dict(schema='joint13_train_only_checkpoint_v1',class_schema_version=3,catalog_ids=list(CATALOG_IDS),trained_exercise_ids=list(CATALOG_IDS),form_trained_exercise_ids=[],feature_dim=314,
                      coordinate_space='world_xyz',feature_schema='world_torso_v1',output_unit='source_recording_recognition_only',training_domains_by_exercise=domains,
                      runtime_activation_allowed=False,person_independence_verified=False,domain_equivalence_verified=False,validation_evaluated=False,final_test_evaluated=False,model_config=config,scaler=scaler.to_dict())
            torch.save(dict(metadata=meta,state_dict=model.state_dict()),path);path.with_suffix('.metadata.json').write_text(json.dumps(dict(meta,checkpoint_sha256=sha256(path))))
            with self.assertRaises(ValueError):JointResearchCheckpoint(path)
            with self.assertRaises(ValueError):TemporalBagCheckpoint(path,allow_incomplete_research=True)
            loader=JointResearchCheckpoint(path,allow_research=True);x=np.ones((1,40,314),np.float32)
            prediction=loader.predict_recording(x,source_domain='current_rgb_full_world')
            self.assertIsNone(prediction['form_probabilities']);self.assertFalse(prediction['predicted_class_has_training_domain'])
            self.assertEqual(loader.predict_recording(x[:0],source_domain='current_rgb_full_world')['decision'],'unknown')
            with self.assertRaises(ValueError):loader.predict_recording(x,source_domain='image_pixel_xy')


if __name__=='__main__':unittest.main()
