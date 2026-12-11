import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from pathlib import Path
import sys,unittest
from time import perf_counter
import numpy as np
from PySide6.QtWidgets import QApplication,QComboBox

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from ai_fitness_coach.ui.window import CoachWindow
from ai_fitness_coach.analysis.session import AnalysisSession
from ai_fitness_coach.capture.worker import FramePacket


class StubWorker:
    source='fixture'
    packet=None
    def take_latest(self):
        packet=self.packet;self.packet=None;return packet


class Classifier:
    def predict(self,geometry):return ('suitable',1.) if geometry.valid else ('unknown',0.)


class PostureUITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.app=QApplication.instance() or QApplication([])

    def test_duration_display_summary_and_stale_context_rejection(self):
        window=CoachWindow(ROOT,ROOT/'models/not_used.task')
        stub=StubWorker()
        try:
            window.mode.setCurrentIndex(2);window.worker=stub;window.analysis_revision=2
            session=AnalysisSession(ROOT,posture_classifier=Classifier());session.configure(2,'E01',2)
            session.posture.stable_s=0
            p=np.zeros((33,4),np.float32)
            for j,xy in {0:(.64,.20),7:(.59,.20),11:(.55,.38),23:(.52,.68)}.items():p[j,:2]=xy;p[j,3]=1
            for t in [0,.1,.25]:
                snapshot=session.update(p,None,t,(640,480))
                stub.packet=FramePacket(0,np.zeros((480,640,3),np.uint8),p,None,0,0,perf_counter(),source_timestamp_s=t,analysis=snapshot)
                window.refresh()
            self.assertIn('Uygun',window.analysis_status.text())
            self.assertIn('0.2 sn',window.analysis_status.text())
            window.show_analysis(session.finish(),finished=True)
            self.assertIn('Seans özeti',window.analysis_status.text())
            window.last_analysis=None;window.analysis_revision=3
            stub.packet=FramePacket(0,np.zeros((480,640,3),np.uint8),p,None,0,0,perf_counter(),analysis=snapshot)
            window.refresh()
            self.assertIsNone(window.last_analysis)
            self.assertEqual(len(window.findChildren(QComboBox)),2)
        finally:window.worker=None;window.close()
