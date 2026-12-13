"""Offscreen preparation/display integration, without datasets or a camera."""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from PySide6.QtWidgets import QApplication,QComboBox,QCheckBox

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from ai_fitness_coach.ui.window import CoachWindow
from ai_fitness_coach.ui.skeleton import draw_skeleton
from ai_fitness_coach.ui.ghost import draw_ghost
from ai_fitness_coach.capture.worker import FramePacket


class StubWorker:
    source=0
    packet=None
    def take_latest(self):
        packet,self.packet=self.packet,None
        return packet
    def requestInterruption(self):pass


class PreparationUITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.app=QApplication.instance() or QApplication([])

    def test_ghost_hides_but_live_skeleton_remains_and_loss_pauses(self):
        window=CoachWindow(ROOT,ROOT/'models/not_loaded_in_this_test.task');window.mode.setCurrentIndex(0)
        stub=StubWorker()
        try:
            window.runtime['ready_stability_s']=0.1;window.runtime['countdown_s']=0.2
            window.exercises.setCurrentIndex(2)
            window.reset_preparation();window.worker=stub
            window.ghost_reference=(np.zeros((33,2),np.float32),np.ones(33,bool))
            points=np.full((33,4),0.5,np.float32);points[:,3]=1
            before=points.copy()
            def feed(t,p):
                stub.packet=FramePacket(1,np.zeros((480,640,3),np.uint8),p,None,1,1,t,
                                        SimpleNamespace(normalization_valid=True))
                with patch('ai_fitness_coach.ui.window.perf_counter',return_value=t):window.refresh()
            with patch('ai_fitness_coach.ui.window.draw_skeleton',wraps=draw_skeleton) as live, patch('ai_fitness_coach.ui.window.draw_ghost',wraps=draw_ghost) as ghost:
                feed(10,points);feed(10.12,points)
                self.assertEqual(ghost.call_count,2)
                feed(10.35,points)
                self.assertEqual(ghost.call_count,2);self.assertEqual(live.call_count,3)
                self.assertEqual(window.last_preparation_state.phase,'ready')
                self.assertFalse(window.preview.pixmap().isNull())
                hidden=points.copy();hidden[15,3]=0
                feed(10.4,hidden)
                self.assertEqual(window.last_preparation_state.phase,'paused')
                self.assertFalse(window.last_preparation_state.measurement_allowed)
                self.assertEqual(ghost.call_count,2);self.assertEqual(live.call_count,4)
            np.testing.assert_array_equal(points,before)
            old=window.preparation_resets;window.exercises.setCurrentIndex(0)
            self.assertGreater(window.preparation_resets,old)
            self.assertTrue(window.preparation.state.show_ghost)
            window.mode.setCurrentIndex(1);self.assertIsNone(window.preparation)
            self.assertEqual(len(window.findChildren(QComboBox)),2)
            self.assertEqual(window.findChildren(QCheckBox),[])
        finally:
            window.worker=None;window.close()

    def test_no_new_packets_and_stop_remove_measurement_readiness(self):
        window=CoachWindow(ROOT,ROOT/'models/not_loaded_in_this_test.task');window.mode.setCurrentIndex(0)
        stub=StubWorker();window.worker=stub
        try:
            window.preparation.stability_s=0;window.preparation.countdown_s=0
            p=np.full((33,4),0.5,np.float32);p[:,3]=1
            window.preparation.update(p,10,world_valid=True);window.last_packet_time=10
            with patch('ai_fitness_coach.ui.window.perf_counter',return_value=11):window.refresh()
            self.assertFalse(window.last_preparation_state.measurement_allowed)
            window.preparation.reset();window.preparation.update(p,12,world_valid=True)
            with patch('ai_fitness_coach.ui.window.perf_counter',return_value=12.1):window.stop()
            self.assertTrue(window.stopping)
            self.assertFalse(window.last_preparation_state.measurement_allowed)
        finally:
            window.worker=None;window.close()


if __name__=='__main__':unittest.main()
