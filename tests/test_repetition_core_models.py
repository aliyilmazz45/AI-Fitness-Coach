import copy,json,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np
try:
    import torch
except ImportError:
    raise unittest.SkipTest('PyTorch is tested in the separate training environment')
from torch.utils.data import DataLoader
from ai_fitness_coach.training.bags import TemporalBagNet
from ai_fitness_coach.features.scaling import MaskedStandardizer
from ai_fitness_coach.data.training import CATALOG_IDS
from ai_fitness_coach.data.pose_cache import sha256
from ai_fitness_coach.inference.repetition_core import RepetitionCoreCheckpoint,CORE_IDS,OUTPUT_UNIT
from ai_fitness_coach.inference.bags import TemporalBagCheckpoint
from train_rehab24_cores import validate_protocol,load_core_arrays
from train_temporal_bags import Bags,collate,evaluate


class ConditionalCoreModelTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.path=Path(self.temp.name)/'best.pt'
        config=dict(architecture='gru',feature_dim=314,num_classes=13,projection_dim=8,hidden_dim=8,dropout=0.)
        model=TemporalBagNet(**config);scaler=MaskedStandardizer();scaler.fit_recording(np.ones((80,314),np.float32),partition='train');scaler.freeze()
        self.meta=dict(schema='conditional_core_checkpoint_v1',class_schema_version=3,num_exercise_classes=13,catalog_ids=list(CATALOG_IDS),
                       trained_exercise_ids=list(CORE_IDS),form_trained_exercise_ids=list(CORE_IDS),form_output_unit=OUTPUT_UNIT,
                       form_supervision='one_source_label_per_conditional_core_view',pooling='mean_window_latent',feature_dim=314,
                       feature_schema='world_torso_v1',coordinate_space='world_xyz',source_domain='current_rgb_full_world',
                       runtime_activation_allowed=False,exact_repetition_boundaries_verified=False,final_test_evaluated=False,
                       model_config=config,scaler=scaler.to_dict(),window_frames=40)
        torch.save(dict(metadata=self.meta,state_dict=model.state_dict()),self.path)
        self.path.with_suffix('.metadata.json').write_text(json.dumps(dict(self.meta,checkpoint_sha256=sha256(self.path))))

    def test_loader_output_unit_missing_evidence_and_domain_guards(self):
        with self.assertRaises(ValueError):RepetitionCoreCheckpoint(self.path)
        with self.assertRaises(ValueError):TemporalBagCheckpoint(self.path,allow_incomplete_research=True)
        loader=RepetitionCoreCheckpoint(self.path,allow_research=True)
        windows=np.ones((2,40,314),np.float32)
        result=loader.predict_core(windows,source_domain='current_rgb_full_world',output_unit=OUTPUT_UNIT,known_exercise_index=7)
        self.assertEqual(result['form_probabilities'].shape,(2,));self.assertEqual(result['output_unit'],OUTPUT_UNIT)
        result=loader.predict_core(windows[:0],source_domain='current_rgb_full_world',output_unit=OUTPUT_UNIT)
        self.assertIsNone(result['form_probabilities']);self.assertIsNone(result['exercise_probabilities'])
        for arguments in [dict(source_domain='legacy_world',output_unit=OUTPUT_UNIT),dict(source_domain='current_rgb_full_world',output_unit='live_frame'),dict(source_domain='current_rgb_full_world',output_unit=OUTPUT_UNIT,known_exercise_index=1)]:
            with self.assertRaises(ValueError):loader.predict_core(windows,**arguments)
        windows[0,0,0]=np.nan
        with self.assertRaises(ValueError):loader.predict_core(windows,source_domain='current_rgb_full_world',output_unit=OUTPUT_UNIT)

    def test_metadata_and_checksum_cannot_silently_change(self):
        path=self.path.with_suffix('.metadata.json');original=json.loads(path.read_text())
        for flag in ['runtime_activation_allowed','exact_repetition_boundaries_verified','final_test_evaluated']:
            changed=copy.deepcopy(original);changed[flag]=True;path.write_text(json.dumps(changed))
            with self.assertRaises(ValueError):RepetitionCoreCheckpoint(self.path,allow_research=True)
        path.write_text(json.dumps(original));self.path.write_bytes(self.path.read_bytes()+b'changed')
        with self.assertRaises(ValueError):RepetitionCoreCheckpoint(self.path,allow_research=True)

    def test_empty_reference_remains_in_metric_denominator(self):
        loader=RepetitionCoreCheckpoint(self.path,allow_research=True);settings=dict(seed=42,max_train_windows_per_bag=8)
        refs=[dict(bag_id='visible',feature_path='x',windows=[dict(window_start=0,window_stop=40)],class_index=0,form_target=0,annotation_unit='repetition_core_view'),
              dict(bag_id='empty',feature_path='x',windows=[],class_index=0,form_target=1,annotation_unit='repetition_core_view')]
        data=DataLoader(Bags(refs,{'x':np.ones((40,314),np.float32)},settings),batch_size=2,collate_fn=collate)
        result=evaluate(loader.model,data,refs,[0],128)
        self.assertEqual(result['reference_bags'],2);self.assertEqual(result['covered_bags'],1)
        self.assertEqual(result['coverage'],.5);self.assertIn(2,result['manual_form']['confusion_labels'])
        self.assertLessEqual(result['manual_form']['accuracy'],.5)

    def test_protocol_and_test_partition_rejected_before_coordinate_open(self):
        protocol=json.loads((ROOT/'configs/rehab24_core_training.json').read_text());index=json.loads((ROOT/protocol['index_path']).read_text())
        validate_protocol(protocol,index)
        bad=copy.deepcopy(protocol);bad['conditional_core_research_training_allowed']=False
        with self.assertRaises(ValueError):validate_protocol(bad,index)
        bad=copy.deepcopy(index);bad['recordings'][0]['partition']='test'
        with patch('train_rehab24_cores.np.load') as coordinate_open:
            with self.assertRaises(ValueError):load_core_arrays(bad)
            coordinate_open.assert_not_called()
        bad=copy.deepcopy(index)
        for b in bad['bags']:
            if b['partition']=='validation' and b['exercise_id']=='E08' and b['form_target']==1:b['windows']=[]
        with self.assertRaises(ValueError):validate_protocol(protocol,bad)


if __name__=='__main__':unittest.main()
