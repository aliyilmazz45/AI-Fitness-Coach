from pathlib import Path
import copy,json,sys,tempfile,unittest
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'src'),str(Path(__file__).resolve().parents[1]/'scripts')]
import numpy as np
try:import torch
except ImportError:raise unittest.SkipTest('PyTorch runs separately in training environment')
from ai_fitness_coach.training.form_only import FormOnlyBagCNN
from ai_fitness_coach.features.invariant_form import InvariantFormScaler
from ai_fitness_coach.inference.form_only import GroupedFormCheckpoint
from ai_fitness_coach.data.pose_cache import sha256
from train_grouped_form_trial import train_only_inventory,fold_partition,FormBags,choose_candidate


class GroupedFormModelTests(unittest.TestCase):
    def test_form_loss_per_bag_and_missing_bag_guard(self):
        model=FormOnlyBagCNN(88,8,8,0.)
        x=torch.randn(3,40,88);owners=torch.tensor([0,0,1]);exercise=torch.tensor([0,7]);result=model.forward_bags(x,owners,exercise)
        self.assertEqual(tuple(result.shape),(2,2));torch.nn.functional.cross_entropy(result,torch.tensor([0,1])).backward()
        self.assertIsNotNone(model.head[-1].weight.grad)
        with self.assertRaises(ValueError):model.forward_bags(x,torch.zeros(3,dtype=torch.long),exercise)

    def test_person_and_camera_group_leakage_rejected(self):
        rows=[dict(partition='train',subject_id=s,capture_group_id=s,source_sha256=s,physical_rep_id=s,exercise_id='E08',form_target=f,windows=[{}]) for s in ['a','b'] for f in [0,1]]
        fit,held=fold_partition(rows,'a');self.assertEqual({r['subject_id'] for r in fit},{'b'})
        bad=copy.deepcopy(rows);bad[-1]['capture_group_id']='a'
        with self.assertRaises(ValueError):fold_partition(bad,'a')
        bad=copy.deepcopy(rows);bad[0]['partition']='validation'
        with self.assertRaises(ValueError):fold_partition(bad,'a')

    def test_fold_loader_and_wrong_live_metadata_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'final.pt';config=dict(feature_dim=88,projection_dim=8,hidden_dim=8,dropout=0.);model=FormOnlyBagCNN(**config)
            scaler=InvariantFormScaler();scaler.fit_recording(np.ones((40,88),np.float32),partition='train');scaler.freeze()
            meta=dict(schema='train_grouped_form_checkpoint_v1',variant='invariant_form_cnn',model_config=config,
                      heldout_subject='rehab24:1',fit_subjects=['rehab24:'+str(i) for i in [3,6,7,8,9,10]],epoch=12,
                      output_unit='conditional_repetition_core_view_manual_exercise',checkpoint_rule='fixed_final_epoch_no_heldout_selection',
                      trained_exercise_ids=['E01','E08','E09','E10','E11','E12'],source_domain='current_rgb_full_world',
                      runtime_activation_allowed=False,external_validation_evaluated=False,final_test_evaluated=False,scaler=scaler.to_dict())
            torch.save(dict(metadata=meta,state_dict=model.state_dict()),path);side=dict(meta,checkpoint_sha256=sha256(path));path.with_suffix('.metadata.json').write_text(json.dumps(side))
            GroupedFormCheckpoint(path,allow_research=True)
            with self.assertRaises(ValueError):GroupedFormCheckpoint(path)
            side['fit_subjects'][0]='rehab24:1';path.with_suffix('.metadata.json').write_text(json.dumps(side))
            with self.assertRaises(ValueError):GroupedFormCheckpoint(path,allow_research=True)


if __name__=='__main__':unittest.main()
