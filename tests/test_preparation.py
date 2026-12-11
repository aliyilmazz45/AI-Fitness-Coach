import json
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from ai_fitness_coach.analysis.preparation import PreparationFlow
from ai_fitness_coach.ui.ghost import draw_ghost,load_ghost
from ai_fitness_coach.features.quality import JOINT_INDEX


class PreparationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profiles={e['id']:e for e in json.loads((ROOT/'configs/exercises.json').read_text(encoding='utf-8'))['exercises']}

    def pose(self,x=0.5):
        p=np.full((33,4),0.5,np.float32);p[:,0]=x;p[:,3]=1
        return p

    def flow(self,key='E01'):
        return PreparationFlow(self.profiles[key],stability_s=0.1,countdown_s=0.2,max_gap_s=0.5)

    def ready(self,f,p,start=0):
        for t in [0,0.05,0.11,0.2,0.32]:s=f.update(p,start+t,world_valid=True)
        return s

    def test_stability_countdown_ghost_hides_and_live_measurement_ready(self):
        f=self.flow();p=self.pose()
        self.assertEqual(f.update(p,0,world_valid=True).phase,'stabilizing')
        s=f.update(p,0.11,world_valid=True);self.assertEqual(s.phase,'countdown');self.assertTrue(s.show_ghost)
        s=f.update(p,0.32,world_valid=True);self.assertEqual(s.phase,'ready')
        self.assertFalse(s.show_ghost);self.assertTrue(s.measurement_allowed)

    def test_loss_immediately_pauses_and_does_not_restore_ghost_during_session(self):
        f=self.flow();p=self.pose();self.ready(f,p)
        s=f.update(None,0.4,world_valid=False)
        self.assertEqual(s.phase,'paused');self.assertFalse(s.measurement_allowed or s.show_ghost)
        self.assertTrue(s.reset_measurements)
        self.assertFalse(f.update(p,0.45,world_valid=True).measurement_allowed)
        self.assertTrue(f.update(p,0.76,world_valid=True).measurement_allowed)
        f.reset();self.assertTrue(f.state.show_ghost);self.assertFalse(f.state.measurement_allowed)

    def test_complete_side_not_mixed_fragments_and_world_anchors_required(self):
        f=self.flow();p=self.pose()
        p[JOINT_INDEX['left_knee'],3]=0
        p[JOINT_INDEX['right_ankle'],3]=0
        s=f.update(p,0,world_valid=True);self.assertEqual(s.reason,'missing_joints')
        self.assertFalse(s.measurement_allowed)
        s=f.update(self.pose(),0.1,world_valid=False);self.assertEqual(s.reason,'world_unmeasurable')

    def test_frame_gap_and_side_switch_force_fresh_countdown(self):
        f=self.flow();p=self.pose();self.ready(f,p)
        s=f.update(p,1,world_valid=True);self.assertEqual(s.reason,'frame_gap');self.assertFalse(s.measurement_allowed)
        f=self.flow();self.ready(f,p)
        p[JOINT_INDEX['left_knee'],3]=0
        s=f.update(p,0.4,world_valid=True);self.assertEqual(s.reason,'chain_changed');self.assertTrue(s.reset_measurements)

    def test_user_can_stand_at_different_positions_without_ghost_matching(self):
        for x in [0.2,0.5,0.8]:self.assertTrue(self.ready(self.flow(),self.pose(x)).measurement_allowed)
        p=self.pose();p[JOINT_INDEX['left_ankle'],0]=0.001;p[JOINT_INDEX['right_ankle'],0]=0.999
        self.assertFalse(self.ready(self.flow(),p).measurement_allowed)

    def test_all_13_profiles_and_source_leg_both_visible_without_new_selector(self):
        self.assertEqual(len(self.profiles),13)
        for key in self.profiles:self.assertTrue(self.ready(self.flow(key),self.pose()).measurement_allowed,key)
        p=self.pose();p[JOINT_INDEX['right_ankle'],3]=0
        self.assertFalse(self.ready(self.flow('E11'),p).measurement_allowed)
        p=self.pose();p[JOINT_INDEX['right_ear'],3]=0
        self.assertTrue(self.ready(self.flow('E13'),p).measurement_allowed)

    def test_static_ghost_drawing_does_not_modify_reference_or_measurements(self):
        xy=np.zeros((33,2),np.float32);xy[11]=[-0.2,-0.3];xy[12]=[0.2,-0.3]
        mask=np.zeros(33,bool);mask[[11,12]]=True
        before=xy.copy();frame=np.zeros((300,400,3),np.uint8)
        draw_ghost(frame,(xy,mask));self.assertTrue(frame.any());np.testing.assert_array_equal(xy,before)
        self.assertIsNone(load_ghost(ROOT,dict(id='E01',ghost_asset=None)))
        with self.assertRaises(ValueError):load_ghost(ROOT,dict(id='E01',ghost_asset='README.md'))

    def test_invalid_clock_settings_and_large_position_jump_do_not_start_measurement(self):
        with self.assertRaises(ValueError):PreparationFlow(self.profiles['E01'],stability_s=float('nan'))
        with self.assertRaises(ValueError):PreparationFlow(self.profiles['E01'],margin=0.5)
        f=self.flow();self.ready(f,self.pose(0.2))
        s=f.update(self.pose(0.8),0.4,world_valid=True)
        self.assertEqual(s.reason,'position_jump');self.assertTrue(s.reset_measurements)
        self.assertFalse(s.measurement_allowed or s.show_ghost)
        with self.assertRaises(ValueError):f.update(self.pose(),0.3,world_valid=True)


if __name__=='__main__':unittest.main()
