import copy,sys,unittest,tempfile
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
from ai_fitness_coach.data.bags import quality_windows,from_repetition_index,validate_bag_index
from ai_fitness_coach.data.training import CATALOG_IDS,PILOT_IDS


class BagProtocolTests(unittest.TestCase):
    def fixture(self):
        recordings=[];bags=[]
        for part in ['train','validation']:
            for exercise in PILOT_IDS:
                r=dict(feature_path=part+exercise,source_path=part+exercise,source_sha256=part+exercise,
                    partition=part,source_id='rehab26',subject_id=part,capture_group_id=part+exercise,
                    exercise_id=exercise,class_index=CATALOG_IDS.index(exercise),frames=80)
                recordings.append(r);bags.append(dict(r,bag_id=part+exercise,annotation_unit='repetition',form_target=1,
                    windows=[dict(window_start=0,window_stop=40)]))
        return dict(schema='temporal_bag_index_v1',protocol='rehab26_bag_pilot',class_schema_version=3,
            catalog_ids=list(CATALOG_IDS),supported_exercise_ids=list(PILOT_IDS),recordings=recordings,bags=bags,
            settings=dict(window_frames=40),runtime_activation_allowed=False)

    def test_bag_targets_stay_off_windows_and_empty_references_are_kept(self):
        index=self.fixture();validate_bag_index(index)
        ref=dict(index['bags'][0],physical_rep_id='r1');ref.pop('windows');ref.pop('bag_id')
        window=dict(ref,window_start=0,window_stop=40)
        empty=dict(ref,physical_rep_id='r2')
        bags=from_repetition_index(dict(reference_views=[ref,empty],windows=[window]))
        self.assertEqual(len(bags),2);self.assertEqual(bags[1]['windows'],[])
        self.assertNotIn('form_target',bags[0]['windows'][0])

    def test_test_files_label_copy_wrong_units_and_group_leakage_fail(self):
        for kind in ['test','target','bounds','group','hash','mismatch','duplicate','runtime']:
            x=self.fixture()
            if kind=='test':x['recordings'].append(dict(x['recordings'][0],partition='test',feature_path='do_not_open'))
            elif kind=='target':x['bags'][0]['windows'][0]['form_target']=1
            elif kind=='bounds':x['bags'][0]['windows'][0].update(window_start=70,window_stop=110)
            elif kind=='group':x['recordings'][3]['subject_id']='train';x['bags'][3]['subject_id']='train'
            elif kind=='hash':x['recordings'][3]['source_sha256']=x['recordings'][0]['source_sha256']
            elif kind=='mismatch':x['bags'][0]['capture_group_id']='other'
            elif kind=='duplicate':x['bags'].append(copy.deepcopy(x['bags'][0]))
            else:x['runtime_activation_allowed']=True
            with self.subTest(kind=kind),self.assertRaises(ValueError):validate_bag_index(x)

    def test_seven_video_labels_cannot_become_rep_labels_and_full13_needs_approval(self):
        x=self.fixture();x['protocol']='full_13_bags'
        with self.assertRaises(ValueError):validate_bag_index(x)
        x=self.fixture();x['protocol']='seven_bag_pilot';x['supported_exercise_ids']=list(CATALOG_IDS[:7])
        x['bags']=[];x['recordings']=[]
        for part in ['train','validation']:
            for e in CATALOG_IDS[:7]:
                r=dict(feature_path=part+e,source_path=part+e,source_sha256=part+e,partition=part,source_id='seven',
                    subject_id=part,capture_group_id=part+e,exercise_id=e,class_index=CATALOG_IDS.index(e),frames=40)
                x['recordings'].append(r);x['bags'].append(dict(r,bag_id=part+e,annotation_unit='video',form_target=0,
                    windows=[dict(window_start=0,window_stop=40)]))
        validate_bag_index(x);x['bags'][0]['annotation_unit']='repetition'
        with self.assertRaises(ValueError):validate_bag_index(x)

    def test_video_windows_have_no_synthetic_repetition_boundaries(self):
        x=np.zeros((100,314),np.float32);x[:,132:165]=1;x[:,313]=1
        settings=dict(window_frames=40,stride_frames=20,minimum_normalized_fraction=.8,minimum_mean_joint_fraction=.45)
        windows=quality_windows(x,settings)
        self.assertEqual(len(windows),4);self.assertTrue(all(set(w)=={'window_start','window_stop'} for w in windows))
        x[:,313]=0;self.assertEqual(quality_windows(x,settings),[])

    def test_rehab24_video_recognition_keeps_all_form_targets_unknown(self):
        x=self.fixture();x.update(protocol='rehab24_recognition_pilot',supported_exercise_ids=['E01','E08','E09','E10','E11','E12'],recordings=[],bags=[])
        for part in ['train','validation']:
            for e in x['supported_exercise_ids']:
                r=dict(feature_path=part+e,source_path=part+e,source_sha256=part+e,partition=part,source_id='rehab24',
                    subject_id=part,capture_group_id=part+e,exercise_id=e,class_index=CATALOG_IDS.index(e),frames=40)
                x['recordings'].append(r);x['bags'].append(dict(r,bag_id=part+e,annotation_unit='video',form_target=-1,
                    windows=[dict(window_start=0,window_stop=40)]))
        validate_bag_index(x)
        x['bags'][0]['form_target']=0
        with self.assertRaises(ValueError):validate_bag_index(x)

    def test_preparation_snapshot_survives_latest_inventory_updates(self):
        from unittest.mock import patch
        import prepare_bag_training
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);latest=root/'latest.json';latest.write_text('{"videos": 100}')
            with patch.object(prepare_bag_training,'ROOT',root):
                path,digest=prepare_bag_training.immutable_input(latest)
                latest.write_text('{"videos": 200}')
                self.assertEqual((root/path).read_text(),'{"videos": 100}')
                other,_=prepare_bag_training.immutable_input(latest)
                self.assertNotEqual(path,other)
                (root/other).write_text('tampered')
                with self.assertRaises(ValueError):prepare_bag_training.immutable_input(latest)
