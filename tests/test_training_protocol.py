import copy,json,tempfile
from pathlib import Path
import sys,unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from ai_fitness_coach.data.training import validate_source_roles,validate_training_index,repetition_windows,CATALOG_IDS,PILOT_IDS,require_full_runtime_checkpoint
from ai_fitness_coach.inference.temporal import TemporalCheckpoint


class TrainingProtocolTests(unittest.TestCase):
    def fixture(self):
        rows=[];recordings=[]
        for p in ['train','validation']:
            for e in PILOT_IDS:
                path=f'{p}_{e}.npy'
                rows.append(dict(partition=p,source_id='rehab26',feature_path=path,source_path=path,exercise_id=e,
                    class_index=CATALOG_IDS.index(e),subject_id=p,capture_group_id=p+e,
                    form_target=0,annotation_unit='repetition',window_start=0,window_stop=40))
                recordings.append(dict(feature_path=path,partition=p,frames=80))
        return dict(schema='temporal_window_index_v1',status='source_local_pilot_not_full_13_acceptance',
            protocol='rehab26_pilot',class_schema_version=3,catalog_ids=list(CATALOG_IDS),supported_exercise_ids=list(PILOT_IDS),
            windows=rows,recordings=recordings,reference_views=[],settings=dict(window_frames=40))

    def test_pilot_is_explicit_and_full13_guard_does_not_accept_it(self):
        index=self.fixture();validate_training_index(index,'rehab26_pilot')
        with self.assertRaises(ValueError):validate_training_index(index,'full_13')
        index['supported_exercise_ids']=['E01']
        with self.assertRaises(ValueError):validate_training_index(index,'rehab26_pilot')

    def test_test_recording_rejected_even_when_no_test_windows_exist(self):
        index=self.fixture();index['recordings'].append(dict(feature_path='never_open.npy',partition='test',frames=80))
        with self.assertRaises(ValueError):validate_training_index(index,'rehab26_pilot')

    def test_person_camera_fold_mismatch_video_form_and_bounds_rejected(self):
        for kind in ['person','partition','video_form','bounds']:
            index=self.fixture()
            if kind=='person':index['windows'][3]['subject_id']='train'
            elif kind=='partition':index['recordings'][0]['partition']='validation'
            elif kind=='video_form':index['windows'][0]['annotation_unit']='video'
            else:index['windows'][0].update(window_start=70,window_stop=110)
            with self.assertRaises(ValueError):validate_training_index(index,'rehab26_pilot')
        with self.assertRaises(ValueError):validate_source_roles([
            dict(subject_id='same',capture_group_id='a',proposed_partition='train'),
            dict(subject_id='same',capture_group_id='b',proposed_partition='test')])

    def test_windows_never_cross_repetition_boundary_or_accept_pending_indexing(self):
        settings=json.loads((ROOT/'configs/training.json').read_text())
        features=np.zeros((120,314),np.float32);features[:,132:165]=1;features[:,313]=1
        times=np.arange(120)/20
        references=[dict(first_frame=30,last_frame=119,frame_indexing='0_based_inclusive',interval_check='in_bounds',
                         physical_rep_id='r1',form_label='incorrect'),
                    dict(first_frame=120,last_frame=179,frame_indexing='pending',interval_check='in_bounds',
                         physical_rep_id='r2',form_label='correct')]
        windows,excluded=repetition_windows(features,times,references,settings)
        self.assertTrue(windows);self.assertEqual(excluded['unverified_interval'],1)
        for w in windows:
            self.assertGreaterEqual(times[w['window_start']],1.)
            self.assertLessEqual(times[w['window_stop']-1],119/30)
            self.assertEqual(w['form_target'],1)

    def test_runtime_rejects_partial_checkpoint_before_pytorch_or_weights_are_needed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'best.pt'
            path.with_suffix('.metadata.json').write_text(json.dumps(dict(num_exercise_classes=13,
                catalog_ids=list(CATALOG_IDS),trained_exercise_ids=list(PILOT_IDS),runtime_activation_allowed=False,
                feature_schema='world_torso_v1',feature_dim=314)))
            with self.assertRaises(ValueError):TemporalCheckpoint(path)
            self.assertFalse(path.exists())

    def test_full_movement_coverage_does_not_imply_full_form_coverage(self):
        meta=dict(num_exercise_classes=13,catalog_ids=list(CATALOG_IDS),trained_exercise_ids=list(CATALOG_IDS),
                  class_schema_version=3,coordinate_space='world_xyz',
                  form_trained_exercise_ids=list(PILOT_IDS),runtime_activation_allowed=True,feature_schema='world_torso_v1',feature_dim=314)
        with self.assertRaises(ValueError):require_full_runtime_checkpoint(meta)
        meta['form_trained_exercise_ids']=list(CATALOG_IDS)
        require_full_runtime_checkpoint(meta)
