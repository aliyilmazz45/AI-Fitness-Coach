import importlib.util,sys,unittest,tempfile,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
if importlib.util.find_spec('torch') is None:raise unittest.SkipTest('Separate PyTorch training environment required')
import torch
import numpy as np
from ai_fitness_coach.training.bags import TemporalBagNet,supervised_bag_loss
from ai_fitness_coach.inference.bags import TemporalBagCheckpoint
from ai_fitness_coach.inference.temporal import TemporalCheckpoint
from ai_fitness_coach.features.scaling import MaskedStandardizer
from ai_fitness_coach.data.training import CATALOG_IDS,PILOT_IDS
from ai_fitness_coach.data.pose_cache import sha256
from train_temporal_bags import evaluate


class BagModelTests(unittest.TestCase):
    def test_pooling_is_order_invariant_and_does_not_weight_long_bags_more(self):
        torch.set_num_threads(2);torch.manual_seed(42)
        for arch in ['gru','cnn']:
            model=TemporalBagNet(architecture=arch,dropout=0);model.eval()
            x=torch.randn(3,40,314);owners=torch.tensor([0,1,1]);known=torch.tensor([0,9])
            a=model.forward_bags(x,owners,2,known)
            b=model.forward_bags(x[[2,0,1]],owners[[2,0,1]],2,known,chunk_size=1)
            for left,right in zip(a,b):torch.testing.assert_close(left,right,rtol=1e-5,atol=1e-6)
            repeat=model.forward_bags(torch.cat([x,x[1:]]),torch.tensor([0,1,1,1,1]),2,known)
            for left,right in zip(a,repeat):torch.testing.assert_close(left,right,rtol=1e-5,atol=1e-6)
            loss=supervised_bag_loss(*a,known,torch.tensor([-1,1]));loss.backward()
            self.assertGreater(float(model.project[0].weight.grad.abs().sum()),0)
            self.assertGreater(float(model.form_head[-1].weight.grad.abs().sum()),0)
            with self.assertRaises(ValueError):model.forward_bags(x,owners,3)

    def test_missing_validation_bag_is_unknown_in_full_denominator(self):
        model=TemporalBagNet();metrics=evaluate(model,[],[dict(bag_id='missing',class_index=0,form_target=0,annotation_unit='video')],[0],128)
        self.assertEqual(metrics['coverage'],0);self.assertEqual(metrics['recognition']['accuracy'],0)
        self.assertEqual(metrics['manual_form']['accuracy'],0)
        self.assertEqual(metrics['recognition']['confusion_labels'],[0,13])

    def test_unlabeled_form_produces_no_fake_form_metric_or_gradient(self):
        model=TemporalBagNet();model.train();y=torch.tensor([0,9]);forms=torch.tensor([-1,-1])
        logits,form=model.forward_bags(torch.zeros(2,40,314),torch.tensor([0,1]),2,y)
        supervised_bag_loss(logits,form,y,forms).backward()
        self.assertIsNone(model.form_head[-1].weight.grad)
        self.assertIsNotNone(model.exercise_head.weight.grad)
        metrics=evaluate(model,[],[dict(bag_id='missing',class_index=0,form_target=-1,annotation_unit='video')],[0],128)
        self.assertIsNone(metrics['manual_form']);self.assertIsNone(metrics['joint_auto_exercise_and_form_accuracy'])

    def test_safe_roundtrip_and_single_window_loader_refuses_bag_model(self):
        torch.manual_seed(2);model=TemporalBagNet(architecture='cnn');model.eval()
        scaler=MaskedStandardizer();scaler.fit_recording(np.zeros((40,314),np.float32),partition='train');scaler.freeze()
        mc=dict(architecture='cnn')
        meta=dict(schema='temporal_bag_checkpoint_v1',class_schema_version=3,catalog_ids=list(CATALOG_IDS),num_exercise_classes=13,
            coordinate_space='world_xyz',feature_schema='world_torso_v1',feature_dim=314,pooling='mean_window_latent',
            model_config=mc,scaler=scaler.to_dict(),runtime_activation_allowed=False,window_frames=40,source_domain='source',
            trained_exercise_ids=list(PILOT_IDS),form_trained_exercise_ids=list(PILOT_IDS))
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'model.pt';torch.save(dict(metadata=meta,state_dict=model.state_dict()),p)
            p.with_suffix('.metadata.json').write_text(json.dumps(dict(meta,checkpoint_sha256=sha256(p))))
            with self.assertRaises(ValueError):TemporalBagCheckpoint(p)
            with self.assertRaises(ValueError):TemporalCheckpoint(p,allow_incomplete_research=True)
            restored=TemporalBagCheckpoint(p,allow_incomplete_research=True)
            result=restored.predict_bag(np.zeros((2,40,314)),source_domain='source',known_exercise_index=0)
            self.assertEqual(len(result['exercise_probabilities']),13);self.assertTrue(result['research_only'])
            with self.assertRaises(ValueError):restored.predict_bag(np.zeros((2,40,314)),source_domain='current_rgb_full_world')
            with self.assertRaises(ValueError):restored.predict_bag(np.zeros((2,40,314)),source_domain='source',known_exercise_index=1)
            p.write_bytes(b'changed')
            with self.assertRaises(ValueError):TemporalBagCheckpoint(p,allow_incomplete_research=True)
