from pathlib import Path
import sys
import unittest
import importlib.util
import tempfile
import json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
if importlib.util.find_spec('torch') is None:raise unittest.SkipTest('Separate PyTorch training environment required')
import numpy as np
import torch
from ai_fitness_coach.training.bags import TemporalBagNet
from ai_fitness_coach.training.observed_form import ObservedFormBagNet,observed_bag_loss
from ai_fitness_coach.inference.observed_form import ObservedFormCheckpoint
from ai_fitness_coach.inference.bags import TemporalBagCheckpoint
from ai_fitness_coach.data.training import CATALOG_IDS
from ai_fitness_coach.data.pose_cache import sha256
from ai_fitness_coach.features.scaling import MaskedStandardizer


class ObservedFormModelTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(2);torch.manual_seed(42)

    def test_control_matches_parent_and_observation_never_changes_recognition(self):
        model=ObservedFormBagNet(dropout=0).eval();parent=TemporalBagNet(dropout=0).eval();parent.load_state_dict(model.state_dict())
        x=torch.randn(4,40,314);owners=torch.tensor([0,0,1,1]);ids=torch.tensor([0,1])
        a,b=parent.forward_bags(x,owners,2,ids);c,d,available=model.forward_observed(x,owners,2,None,ids)
        torch.testing.assert_close(a,c,rtol=0,atol=0);torch.testing.assert_close(b,d,rtol=0,atol=0)
        masks=torch.zeros(4,13,dtype=torch.bool);masks[0,0]=True
        logits,forms,available=model.forward_observed(x,owners,2,masks,ids)
        torch.testing.assert_close(a,logits,rtol=1e-6,atol=1e-6)
        self.assertEqual(available.tolist(),[True,False])

    def test_both_arms_sample_identical_parent_windows_and_keep_aligned_evidence(self):
        sys.path.insert(0,str(ROOT/'scripts'))
        from train_temporal_bags import Bags
        from train_observed_form import EvidenceBags
        raw=np.zeros((150,314),np.float32);raw[:,0]=np.arange(150)
        row=dict(feature_path='p',class_index=0,form_target=1,bag_id='b',
            windows=[dict(window_start=i*10,window_stop=i*10+40) for i in range(12)])
        settings=dict(seed=42,max_train_windows_per_bag=8)
        masks=np.zeros((12,13),bool);masks[::2,0]=True
        parent=Bags([row],{'p':raw},settings,training=True)
        child=EvidenceBags([row],{'p':raw},settings,{'b':masks},training=True)
        for epoch in [1,3,8]:
            parent.epoch=child.epoch=epoch
            a=parent[0];b=child[0]
            torch.testing.assert_close(a[0],b[0],rtol=0,atol=0)
            indices=(b[0][:,0,0].numpy()/10).astype(int)
            np.testing.assert_array_equal(b[4].numpy(),masks[indices])
            self.assertEqual(a[1:],b[1:4])

    def test_missing_form_evidence_cannot_create_form_gradient_or_mutate_source_targets(self):
        model=ObservedFormBagNet();forms=torch.tensor([0,1]);original=forms.clone()
        logits,pred,available=model.forward_observed(torch.randn(2,40,314),torch.tensor([0,1]),2,
            torch.zeros(2,13,dtype=torch.bool),torch.tensor([0,1]))
        observed_bag_loss(logits,pred,torch.tensor([0,1]),forms,available).backward()
        self.assertIsNone(model.form_head[-1].weight.grad)
        self.assertIsNotNone(model.exercise_head.weight.grad)
        torch.testing.assert_close(forms,original,rtol=0,atol=0)

    def test_auto_profile_uses_prediction_instead_of_reference_class(self):
        model=ObservedFormBagNet(dropout=0).eval()
        with torch.no_grad():model.exercise_head.weight.zero_();model.exercise_head.bias.zero_();model.exercise_head.bias[1]=10
        x=torch.randn(2,40,314);owners=torch.tensor([0,0]);mask=torch.zeros(2,13,dtype=torch.bool);mask[:,0]=True
        a,_,manual=model.forward_observed(x,owners,1,mask,torch.tensor([0]))
        b,_,auto=model.forward_observed(x,owners,1,mask,None)
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        self.assertEqual(manual.tolist(),[True]);self.assertEqual(auto.tolist(),[False])
        with self.assertRaises(ValueError):model.forward_observed(x,owners,1,mask.float())

    def test_research_loader_rejects_live_wrong_domain_wrong_schema_and_missing_evidence(self):
        model=ObservedFormBagNet().eval();scaler=MaskedStandardizer()
        scaler.fit_recording(np.zeros((40,314)),partition='train');scaler.freeze()
        meta=dict(schema='observed_form_bag_checkpoint_v1',class_schema_version=3,num_exercise_classes=13,
            catalog_ids=list(CATALOG_IDS),feature_schema='world_torso_v1',feature_dim=314,coordinate_space='world_xyz',
            source_domain='current_rgb_full_world',variant='observed_form_windows',output_unit='complete_source_video',
            runtime_activation_allowed=False,final_test_evaluated=False,model_config={},scaler=scaler.to_dict(),
            window_frames=40,form_trained_exercise_ids=['E01'])
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'best.pt';torch.save(dict(state_dict=model.state_dict(),metadata=meta),path)
            path.with_suffix('.metadata.json').write_text(json.dumps(dict(meta,checkpoint_sha256=sha256(path))))
            with self.assertRaises(ValueError):ObservedFormCheckpoint(path)
            with self.assertRaises(ValueError):TemporalBagCheckpoint(path,allow_incomplete_research=True)
            restored=ObservedFormCheckpoint(path,allow_research=True)
            x=np.zeros((1,40,314),np.float32);mask=np.zeros((1,13),bool)
            r=restored.predict_bag(x,mask,source_domain='current_rgb_full_world',known_exercise_index=0)
            self.assertFalse(r['form_available']);self.assertIsNone(r['form_probabilities'])
            with self.assertRaises(ValueError):restored.predict_bag(x,mask,source_domain='legacy')
            with self.assertRaises(ValueError):restored.predict_bag(x,mask,source_domain='current_rgb_full_world',known_exercise_index=1)
            path.write_bytes(b'changed')
            with self.assertRaises(ValueError):ObservedFormCheckpoint(path,allow_research=True)
