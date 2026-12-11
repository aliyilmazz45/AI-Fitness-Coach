"""Synthetic geometry contracts; no claim of calibrated exercise performance."""
import json
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from ai_fitness_coach.analysis.motion_signals import (
    MotionSignalExtractor, MotionSignal, ComponentRange, project_bilateral_phase,
)
from ai_fitness_coach.features.quality import JOINT_INDEX as J


def pose():
    p=np.zeros((33,4),np.float32);p[:,3]=1
    positions={
        'left_hip':(-.2,0,0),'right_hip':(.2,0,0),
        'left_shoulder':(-.2,1,0),'right_shoulder':(.2,1,0),
        'left_elbow':(-.2,.5,0),'right_elbow':(.2,.5,0),
        'left_wrist':(-.2,0,0),'right_wrist':(.2,0,0),
        'left_knee':(-.2,-.5,0),'right_knee':(.2,-.5,0),
        'left_ankle':(-.2,-1,0),'right_ankle':(.2,-1,0)}
    for name,xyz in positions.items():p[J[name],:3]=xyz
    return p


class MotionSignalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.extractor=MotionSignalExtractor(json.loads((ROOT/'configs/exercises.json').read_text(encoding='utf-8'))['exercises'])

    def extract(self,key,p=None,**kwargs):
        return self.extractor.extract(key,pose() if p is None else p,coordinate_space='world_xyz',**kwargs)

    def test_all_13_have_observable_components_with_explicit_sides(self):
        for i in range(1,14):
            key=f'E{i:02d}'
            f=self.extract(key,tracking_side='left',active_side='left' if key in {'E09','E11'} else None)
            self.assertTrue(f.valid,(key,f))
            for signal in f.channels.values():
                self.assertEqual(set(signal.values),set(signal.units))
                self.assertTrue(all(np.isfinite(v) for v in signal.values.values()))

    def test_joint_angles_and_degenerate_bone(self):
        f=self.extract('E01',tracking_side='left')
        self.assertAlmostEqual(f.channels['motion'].values['knee_angle_deg'],180)
        p=pose();p[J['left_ankle'],:3]=[-.7,-.5,0]
        f=self.extract('E01',p,tracking_side='left')
        self.assertAlmostEqual(f.channels['motion'].values['knee_angle_deg'],90)
        p[J['left_ankle'],:3]=p[J['left_knee'],:3]
        self.assertFalse(self.extract('E01',p,tracking_side='left').valid)

    def test_missing_side_confidence_and_image_bounds_fail_closed(self):
        self.assertFalse(self.extract('E01').valid)
        self.assertEqual(self.extract('E09').reason,'active_side_required')
        self.assertEqual(self.extract('E11').reason,'active_side_required')
        self.assertEqual(self.extract('E13',active_side='left').reason,'unsupported_source_side')
        p=pose();p[J['right_wrist'],3]=0.2
        self.assertFalse(self.extract('E03',p).valid)
        image=np.ones((33,4),np.float32)*.5;image[:,3]=1
        image[J['right_wrist'],0]=1.2
        self.assertFalse(self.extract('E10',image=image).valid)
        p=pose();p[J['right_elbow'],0]=np.nan
        self.assertFalse(self.extract('E13',p).valid)

    def test_wrong_coordinate_spaces_and_sensor_schema_are_rejected(self):
        with self.assertRaises(ValueError):self.extractor.extract('E01',pose(),coordinate_space='image_pixel_xy')
        with self.assertRaises(ValueError):self.extractor.extract('E01',np.zeros((26,4)),coordinate_space='world_xyz')
        with self.assertRaises(ValueError):self.extract('E01',image=pose(),image_coordinate_space='image_pixel_xy')
        self.assertFalse(self.extractor.extract('E01',None,coordinate_space='world_xyz').valid)

    def test_abduction_extension_and_forward_flexion_are_distinct(self):
        p=pose();p[J['right_elbow'],:3]=[.7,1,0];p[J['right_wrist'],:3]=[1.2,1,0]
        f=self.extract('E10',p);self.assertAlmostEqual(f.channels['right'].values['arm_abduction_deg'],90)
        self.assertFalse(self.extract('E13',p).valid)  # Pure lateral vector has no extension-plane direction.
        p=pose();p[J['right_elbow'],:3]=[.2,1,.5];p[J['right_wrist'],:3]=[.2,1,1]
        f=self.extract('E13',p);self.assertAlmostEqual(f.channels['right'].values['shoulder_extension_deg'],90)
        self.assertFalse(self.extract('E10',p).valid)
        p[J['right_elbow'],2]=-.5;p[J['right_wrist'],2]=-1
        self.assertAlmostEqual(self.extract('E13',p).channels['right'].values['shoulder_extension_deg'],-90)

    def test_leg_abduction_and_body_relative_side_bend(self):
        p=pose();p[J['left_knee'],:3]=[-.7,0,0];p[J['left_ankle'],:3]=[-1.2,0,0]
        self.assertAlmostEqual(self.extract('E11',p,active_side='left').channels['left'].values['leg_abduction_deg'],90)
        p=pose();p[J['left_shoulder'],0]+=.5;p[J['right_shoulder'],0]+=.5
        f=self.extract('E07',p)
        self.assertAlmostEqual(f.channels['motion'].values['trunk_lateral_deg'],26.565051,places=4)

    def test_translation_scale_rotation_invariance_and_inputs_unchanged(self):
        p=pose();p[J['right_elbow'],:3]=[.45,.75,.2]
        before=p.copy();theta=.7
        roll=np.array([[np.cos(theta),-np.sin(theta),0],[np.sin(theta),np.cos(theta),0],[0,0,1]])
        yaw=np.array([[np.cos(.4),0,np.sin(.4)],[0,1,0],[-np.sin(.4),0,np.cos(.4)]])
        rotation=roll@yaw
        q=p.copy();q[:,:3]=p[:,:3]@rotation.T*3.2+[4,-2,6]
        for key in ['E01','E03','E04','E07','E09','E10','E11','E12','E13']:
            kwargs=dict(tracking_side='left',active_side='left' if key in {'E09','E11'} else None)
            a,b=self.extract(key,p,**kwargs),self.extract(key,q,**kwargs)
            self.assertEqual(a.valid,b.valid)
            for channel in a.channels:
                for name,value in a.channels[channel].values.items():
                    self.assertAlmostEqual(value,b.channels[channel].values[name],places=3,msg=(key,name))
        np.testing.assert_array_equal(p,before)

    def test_bilateral_height_is_torso_relative_and_both_arms_required(self):
        p=pose();p[J['left_wrist'],1]=2;p[J['right_wrist'],1]=1.5
        f=self.extract('E04',p);values=f.channels['motion'].values
        self.assertAlmostEqual(values['left_wrist_height'],1)
        self.assertAlmostEqual(values['right_wrist_height'],.5)
        p[J['left_wrist'],3]=0
        self.assertFalse(self.extract('E04',p).valid)
        self.assertFalse(self.extract('E12',p).valid)

    def test_projection_requires_both_component_targets_not_average(self):
        units={'left_elbow_deg':'degrees','right_elbow_deg':'degrees','left_wrist_height':'torso_lengths','right_wrist_height':'torso_lengths'}
        ranges={k:ComponentRange(0,1,u) for k,u in units.items()}
        def signal(values):return MotionSignal(dict(zip(units,values)),units,1,True,'fixture')
        self.assertEqual(project_bilateral_phase(signal([0,0,0,0]),ranges),0)
        self.assertEqual(project_bilateral_phase(signal([1,1,1,1]),ranges),1)
        self.assertEqual(project_bilateral_phase(signal([1,0,1,0]),ranges),.5)
        self.assertEqual(project_bilateral_phase(signal([0,1,0,1]),ranges),.5)
        with self.assertRaises(ValueError):project_bilateral_phase(signal([0,0,0,0]),{})
        with self.assertRaises(ValueError):ComponentRange(0,1,'pixels')
        with self.assertRaises(ValueError):project_bilateral_phase(signal([float('nan'),0,0,0]),ranges)

    def test_vw_decreasing_components_use_separate_calibration_direction(self):
        units={'left_elbow_deg':'degrees','right_elbow_deg':'degrees','left_wrist_height':'torso_lengths','right_wrist_height':'torso_lengths'}
        ranges={name:ComponentRange(170,90,unit) if unit=='degrees' else ComponentRange(1,.4,unit) for name,unit in units.items()}
        v=MotionSignal(dict(zip(units,[170,170,1,1])),units,1,True,'fixture')
        w=MotionSignal(dict(zip(units,[90,90,.4,.4])),units,1,True,'fixture')
        one_arm=MotionSignal(dict(zip(units,[90,170,.4,1])),units,1,True,'fixture')
        self.assertEqual(project_bilateral_phase(v,ranges),0)
        self.assertEqual(project_bilateral_phase(w,ranges),1)
        self.assertEqual(project_bilateral_phase(one_arm,ranges),.5)


if __name__=='__main__':unittest.main()
