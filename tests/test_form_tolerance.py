from pathlib import Path
import sys
import unittest
import json
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from ai_fitness_coach.analysis.form_tolerance import select_abstention_policy,tolerance_decisions,SustainedFormDecision
from ai_fitness_coach.features.form_geometry import geometry_channels,summarize_geometry
from ai_fitness_coach.features.batch import encode_sequence_batch
from ai_fitness_coach.analysis.geometry_form_model import fit_video_scaler,scale_videos,VideoGeometryFormModel


class FormToleranceTests(unittest.TestCase):
    def settings(self):return json.loads((ROOT/'configs/geometry_form.json').read_text())

    def test_tolerance_abstains_instead_of_approving_ambiguous_bad_motion(self):
        y=np.array([0]*6+[1]*6);p=np.array([.95]*6+[.2]*5+[.7])
        policy=select_abstention_policy(y,p,self.settings())
        self.assertEqual(policy['correct_min'],.8)
        decision=tolerance_decisions(np.r_[p,np.nan],policy)
        self.assertEqual(decision[-2],2);self.assertEqual(decision[-1],2)
        self.assertFalse((decision[:12][y==1]==0).any())
        self.assertTrue((decision[:6]==0).all())
        uncertain=select_abstention_policy(y,np.full(12,.5),self.settings())
        np.testing.assert_array_equal(tolerance_decisions(p,uncertain),2)
        with self.assertRaises(ValueError):tolerance_decisions([1.1],policy)

    def test_persistence_requires_observed_time_and_does_not_bridge_gaps(self):
        monitor=SustainedFormDecision()
        for t in [0,.1,.2,.3,.4]:self.assertEqual(monitor.update(0,t),2)
        self.assertEqual(monitor.update(0,.51),0)
        self.assertEqual(monitor.update(1,.6),2)
        self.assertEqual(monitor.update(0,.7),2)
        self.assertEqual(monitor.update(0,1.5),2)
        for t in [1.6,1.7,1.8,1.9]:self.assertEqual(monitor.update(1,t),2)
        self.assertEqual(monitor.update(1,2.01),1)
        self.assertEqual(monitor.update(1,2.1,measurement_allowed=False),2)
        self.assertEqual(monitor.update(1,2.2),2)
        with self.assertRaises(ValueError):monitor.update(1,2.2)

    def features(self):
        p=np.zeros((80,33,4),np.float32);p[:,:,3]=1
        for i,xyz in {11:(-.2,1,0),12:(.2,1,0),23:(-.15,0,0),24:(.15,0,0),
                      25:(-.15,-.8,0),26:(.15,-.8,0),27:(-.15,-1.6,0),28:(.15,-1.6,0),
                      13:(-.4,.5,0),14:(.4,.5,0),15:(-.4,0,0),16:(.4,0,0)}.items():p[:,i,:3]=xyz
        return p,encode_sequence_batch(p,np.arange(80)/20,coordinate_space='world_xyz')

    def test_geometry_uses_degrees_and_rotates_with_body_not_camera_axes(self):
        p,x=self.features();a,_=geometry_channels(x)
        expected=180-np.degrees(np.arctan(.05))
        np.testing.assert_allclose(a['left_body_line'],expected,atol=.01)
        theta=.7;r=np.array([[np.cos(theta),-np.sin(theta),0],[np.sin(theta),np.cos(theta),0],[0,0,1]])
        p[:,:,:3]=p[:,:,:3]@r.T*2+[4,7,2]
        b,_=geometry_channels(encode_sequence_batch(p,np.arange(80)/20,coordinate_space='world_xyz'))
        for name in a:np.testing.assert_allclose(a[name],b[name],atol=.03,equal_nan=True)

    def test_missing_pose_stays_unmeasurable_and_static_phase_is_not_fabricated(self):
        _,x=self.features();profile=json.loads((ROOT/'configs/exercises.json').read_text(encoding='utf-8'))['exercises'][0]
        vector,info=summarize_geometry(x,profile,self.settings())
        self.assertTrue(info['observable']);self.assertFalse(info['phase_is_annotated_repetition'])
        self.assertEqual(info['phase_span_deg'],0)
        self.assertTrue(np.isnan(vector.reshape(-1,7)[:,5:]).all())
        vector,info=summarize_geometry(np.zeros((80,314)),profile,self.settings())
        self.assertFalse(info['observable']);self.assertTrue(np.isnan(vector).all())
        with self.assertRaises(ValueError):geometry_channels(np.zeros((80,26)))

    def test_video_scaler_never_fits_validation_or_interprets_missing_as_zero_angle(self):
        x=np.array([[30,np.nan,np.nan],[50,100,np.nan]],float)
        scaler=fit_video_scaler(x,partition='train')
        self.assertEqual(scaler['median'],[40,100,0])
        np.testing.assert_array_equal(scale_videos(x,scaler)[:,1:],0)
        with self.assertRaises(ValueError):fit_video_scaler(x,partition='validation')
        with self.assertRaises(ValueError):scale_videos([[np.inf,0,0]],scaler)

    def test_source_video_loader_keeps_missing_unknown_and_rejects_live_or_new_domain(self):
        base=dict(feature_names=['a','b','c'],scaler=fit_video_scaler([[0,0,0]],partition='train'),
                  coefficient=[0,0,0],intercept=-5.,policy=dict(correct_min=.9,incorrect_max=.1))
        artifact=dict(schema='geometry_video_form_v1',runtime_activation_allowed=False,output_unit='complete_source_video',
            class_schema_version=3,source_domain='current_rgb_full_world',models={f'E{i:02d}':base for i in range(1,8)})
        with self.assertRaises(ValueError):VideoGeometryFormModel(artifact)
        model=VideoGeometryFormModel(artifact,allow_research=True)
        p,d=model.predict_vectors([[0,0,0],[0,0,0]],[True,False],'E01',source_domain='current_rgb_full_world')
        np.testing.assert_array_equal(d,[0,2]);self.assertTrue(np.isnan(p[1]))
        with self.assertRaises(ValueError):model.predict_vectors([[0,0,0]],[True],'E08',source_domain='current_rgb_full_world')
        with self.assertRaises(ValueError):model.predict_vectors([[0,0,0]],[True],'E01',source_domain='legacy')
