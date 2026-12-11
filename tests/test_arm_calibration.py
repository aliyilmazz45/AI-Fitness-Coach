import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
from ai_fitness_coach.analysis.arm_calibration import arm_angle_sequence,fit_arm_candidates
from ai_fitness_coach.analysis.motion_signals import MotionSignalExtractor
from calibrate_arm_counters import replay,summarize_angles,load_sources


class ArmCalibrationTests(unittest.TestCase):
    def settings(self):return json.loads((ROOT/'configs/arm_calibration.json').read_text())

    def poses(self,angles,exercise_id):
        p=np.zeros((len(angles),33,4),np.float32);p[:,:,3]=1
        p[:,23,:3]=[-.2,0,0];p[:,24,:3]=[.2,0,0]
        p[:,12,:3]=[.2,1,0];p[:,11,:3]=[-.2,1,0]
        a=np.radians(angles)
        arm=np.stack([np.sin(a) if exercise_id=='E10' else np.zeros(len(a)),
                      -np.cos(a),np.sin(a) if exercise_id=='E13' else np.zeros(len(a))],axis=1)*.4
        p[:,14,:3]=p[:,12,:3]+arm;p[:,16,:3]=p[:,14,:3]+arm
        return p

    def test_vectorized_signed_angles_match_raw_geometry_in_both_planes(self):
        raw=MotionSignalExtractor(json.loads((ROOT/'configs/exercises.json').read_text(encoding='utf-8'))['exercises'])
        for ex,name in [('E10','arm_abduction_deg'),('E13','shoulder_extension_deg')]:
            p=self.poses([-45,0,30,90,135],ex);p[:,11,3]=0  # Far shoulder not fabricated/required.
            angles,mask,oop=arm_angle_sequence(p,ex,coordinate_space='world_xyz')
            self.assertTrue(mask.all());np.testing.assert_allclose(angles,[-45,0,30,90,135],atol=1e-5)
            for i,frame in enumerate(p):
                signal=raw.extract(ex,frame,coordinate_space='world_xyz').channels['right']
                self.assertTrue(signal.valid)
                self.assertAlmostEqual(angles[i],signal.values[name],places=6)
                self.assertAlmostEqual(oop[i],signal.values['out_of_plane_ratio'],places=6)

    def test_masks_missing_degenerate_and_rejects_coordinate_confusion(self):
        p=self.poses([30]*5,'E13')
        p[1,16,3]=.2;p[2,23,0]=np.nan;p[3,14,:3]=p[3,12,:3];p[4,23,:3]=p[4,24,:3]
        values,mask,_=arm_angle_sequence(p,'E13',coordinate_space='world_xyz')
        np.testing.assert_array_equal(mask,[True,False,False,False,False]);self.assertTrue(np.isnan(values[1:]).all())
        with self.assertRaises(ValueError):arm_angle_sequence(p,'E13',coordinate_space='image_pixel_xy')
        with self.assertRaises(ValueError):arm_angle_sequence(np.zeros((5,26,4)),'E13',coordinate_space='world_xyz')
        with self.assertRaises(ValueError):arm_angle_sequence(p,'E01',coordinate_space='world_xyz')

    def test_training_candidates_keep_positive_hysteresis_and_reject_flat_data(self):
        ranges=[dict(p10=-2+i%3,p90=45+i%5) for i in range(20)]
        candidates=fit_arm_candidates(ranges,self.settings())
        self.assertEqual(len(candidates),4)
        self.assertEqual(candidates,fit_arm_candidates(list(reversed(ranges)),self.settings()))
        self.assertTrue(all(c['direction']==1 and c['baseline_threshold']<c['target_threshold'] for c in candidates))
        with self.assertRaises(ValueError):fit_arm_candidates(ranges[:2],self.settings())
        with self.assertRaises(ValueError):fit_arm_candidates([dict(p10=0,p90=1)]*20,self.settings())

    def test_elevation_counts_excursion_without_calling_wrong_plane_correct_form(self):
        # Lateral motion while the selected exercise is extension remains a
        # measurable excursion; it is never relabeled as correct extension.
        p=self.poses([0,30,60,90],'E10')
        elevation,mask,_=arm_angle_sequence(p,'E13',coordinate_space='world_xyz',signal_kind='elevation')
        np.testing.assert_allclose(elevation,[0,30,60,90],atol=1e-5);self.assertTrue(mask.all())
        signed,signed_mask,_=arm_angle_sequence(p,'E13',coordinate_space='world_xyz')
        np.testing.assert_allclose(signed[:3],0,atol=1e-5);self.assertFalse(signed_mask[-1])
        with self.assertRaises(ValueError):arm_angle_sequence(p,'E13',coordinate_space='world_xyz',signal_kind='unknown')

    def test_rigid_coordinate_change_preserves_both_count_signals(self):
        p=self.poses([-30,0,30,80],'E13')
        rotation=np.array([[0,0,1],[0,1,0],[-1,0,0]],dtype=float)
        transformed=p.copy();transformed[:,:,:3]=(p[:,:,:3]@rotation.T)*2.3+[1,2,3]
        for kind in ['signed_plane','elevation']:
            original=arm_angle_sequence(p,'E13',coordinate_space='world_xyz',signal_kind=kind)
            actual=arm_angle_sequence(transformed,'E13',coordinate_space='world_xyz',signal_kind=kind)
            np.testing.assert_array_equal(original[1],actual[1])
            np.testing.assert_allclose(original[0],actual[0],atol=3e-5)

    def fixture(self):
        cycle=np.concatenate([np.zeros(15),np.linspace(0,60,20),np.full(6,60),np.linspace(60,0,20),np.zeros(15)])
        values=np.tile(cycle,2)
        refs=[dict(first_frame=0,last_frame=75,physical_rep_id='a',form_label='correct',relative_camera_angle_deg='0'),
              dict(first_frame=76,last_frame=151,physical_rep_id='b',form_label='incorrect',relative_camera_angle_deg='90')]
        return values,refs

    def test_continuous_cycles_and_angle_recall_do_not_predict_form(self):
        values,refs=self.fixture()
        seq=dict(values=values,mask=np.ones(len(values),bool),references=refs,
                 row=dict(local_path='synthetic',subject_id='fixture',capture_group_id='fixture'),sha256='fixture')
        candidate=dict(baseline_threshold=10,target_threshold=45,direction=1,phase_hold_s=.08,min_cycle_s=.6,max_cycle_s=12)
        r=replay(seq,candidate,self.settings())
        self.assertEqual((r['tp'],r['fp'],r['fn']),(2,0,0))
        self.assertEqual(r['counter_summary']['unknown'],2)
        self.assertEqual(r['counter_summary']['correct'],0)
        bins=summarize_angles([r]);self.assertEqual(bins['0']['recall'],1);self.assertEqual(bins['90']['reference'],1)
        seq['values']=np.zeros_like(values)
        self.assertEqual(replay(seq,candidate,self.settings())['predicted'],0)

    def test_loader_never_opens_test_arrays_and_rejects_subject_leakage(self):
        values,reference_template=self.fixture();world=self.poses(values,'E10')
        proposals=[];arrays=[];refs=[]
        for i,role in enumerate(['train']*3+['validation','test']):
            path=f'fixture_{i}.npy'
            proposals.append(dict(source_id='rehab26',class_id='E10',local_path=path,proposed_partition=role))
            arrays.append(dict(source_id='rehab26',exercise_id='E10',coordinate_space='world_xyz',local_path=path,
                               subject_id=str(i),capture_group_id=str(i),frames=len(world)))
            refs.extend({**r,'source_id':'rehab26','local_path':path,'interval_check':'in_bounds','frame_indexing':'0_based_inclusive'}
                        for r in reference_template)
        with patch('calibrate_arm_counters.np.load',return_value=world) as loader,patch('calibrate_arm_counters.sha256',return_value='fixture'):
            loaded,ranges,_,_,_=load_sources('E10',self.settings(),proposals,arrays,refs)
            self.assertEqual(len(loaded['train']),3);self.assertEqual(len(loaded['validation']),1)
            self.assertEqual(loader.call_count,4)
            self.assertTrue(all('fixture_4' not in str(c.args[0]) for c in loader.call_args_list))
            loader.reset_mock()
            train_only,_,_,_,_=load_sources('E10',self.settings(),proposals,arrays,refs,partitions=('train',))
            self.assertEqual(loader.call_count,3);self.assertFalse(train_only['validation'])
            with self.assertRaises(ValueError):load_sources('E10',self.settings(),proposals,arrays,refs,partitions=('test',))
            arrays[-1]['subject_id']='0'
            with self.assertRaises(ValueError):load_sources('E10',self.settings(),proposals,arrays,refs)


if __name__=='__main__':unittest.main()
