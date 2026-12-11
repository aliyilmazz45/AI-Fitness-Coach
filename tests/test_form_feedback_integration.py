"""Worker/counter/display integration; all accepted providers below are fixtures."""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from time import perf_counter
import numpy as np
from PySide6.QtWidgets import QApplication

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from test_form_feedback import FixtureProvider,pose
import test_analysis_session
from ai_fitness_coach.analysis.form_feedback import FormFeedbackMonitor,unknown_feedback
from ai_fitness_coach.analysis.session import AnalysisSnapshot
from ai_fitness_coach.ui.window import CoachWindow
from ai_fitness_coach.ui.skeleton import draw_form_highlight
from ai_fitness_coach.capture.worker import FramePacket


class FormSessionIntegrationTests(unittest.TestCase):
    def test_fixture_form_reaches_completed_cycles_and_legacy_registry_remains_closed(self):
        helper=test_analysis_session.AnalysisSessionTests()
        for label in ['correct','incorrect','unknown']:
            s=helper.session(enabled=True);p=FixtureProvider();p.labels['right']=label
            s.form_monitor=FormFeedbackMonitor(p)
            angles=list(np.r_[np.zeros(10),np.linspace(0,90,20),np.full(10,90),np.linspace(90,0,20),np.zeros(10)])
            r,_=helper.feed(s,angles)
            self.assertEqual(r.counter['total'],1)
            self.assertEqual(r.counter[label],1)
            self.assertEqual(r.counter['total'],sum(r.counter[k] for k in ['correct','incorrect','unknown']))
            final=s.finish();self.assertEqual(final.form['reason'],'source_ended')
            self.assertFalse(final.form['highlight_joints'])
        s=helper.session();p=FixtureProvider();s.form_monitor=FormFeedbackMonitor(p,stability_s=0)
        r,_=helper.feed(s,[0]*12)
        self.assertIsNone(s.counter)  # legacy D78 registry stays closed
        self.assertTrue(r.counter['available']);self.assertEqual(r.counter['total'],0)  # D79 counter, no motion

    def test_context_and_source_clock_reset_clear_form_evidence(self):
        helper=test_analysis_session.AnalysisSessionTests();s=helper.session(enabled=True)
        s.form_monitor=FormFeedbackMonitor(FixtureProvider(),stability_s=.1)
        r,t=helper.feed(s,[0]*12);self.assertEqual(r.form['label'],'incorrect')
        r=s.update(None,None,None,(640,480));self.assertEqual(r.form['reason'],'source_clock')
        s.configure(0,'E10',2)
        r,_=helper.feed(s,[0],t);self.assertEqual(r.form['label'],'unknown')
        s.configure(2,'E10',3)
        r=s.update(None,None,t+.1,(640,480));self.assertIsNone(r.form)


class FormDisplayIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.app=QApplication.instance() or QApplication([])

    def test_only_fresh_matching_snapshot_highlights_and_stall_clears_preview(self):
        class Worker:
            source='existing.mp4'
            packet=None
            def take_latest(self):p,self.packet=self.packet,None;return p
            def requestInterruption(self):pass
        window=CoachWindow(ROOT,ROOT/'models/not_loaded.task');worker=Worker();window.worker=worker
        try:
            now=perf_counter();p=pose();p[12,:2]=[.3,.3];p[14,:2]=[.4,.5];p[16,:2]=[.5,.7]
            feedback=unknown_feedback('provider_unavailable')
            feedback.update(label='incorrect',message='Formunu kontrol et.',
                issues=({'code':'fixture','message':'Dirseğini kontrol et.','joints':('right_elbow',)},),
                highlight_joints=('right_shoulder','right_elbow','right_wrist'))
            def packet(revision=0,completed=now):
                snap=AnalysisSnapshot(revision,0,'E01',None,None,None,'Fixture',feedback)
                return FramePacket(1,np.zeros((480,640,3),np.uint8),p,p,1,1,completed,
                    SimpleNamespace(normalization_valid=True),now,snap)
            with patch('ai_fitness_coach.ui.window.draw_form_highlight',wraps=draw_form_highlight) as draw:
                worker.packet=packet();window.refresh();self.assertEqual(draw.call_count,1)
                self.assertIn('Dirseğini',window.form_status.text())
                worker.packet=packet(revision=99);window.refresh();self.assertEqual(draw.call_count,1)
                self.assertIn('Güncel görüntü',window.form_status.text())
                worker.packet=packet(completed=now-1);window.refresh();self.assertEqual(draw.call_count,1)
                window.last_packet_time=now-1;window.refresh()
                self.assertTrue(window.preview.pixmap() is None or window.preview.pixmap().isNull())
                window.stop();self.assertIn('durduruldu',window.form_status.text())
                window.reset_preparation();self.assertEqual(window.form_status.text(),'')
        finally:window.worker=None;window.close()

    def test_overlay_cannot_reconstruct_hidden_joints_or_mutate_pose(self):
        p=pose();p[12,:2]=[.2,.2];p[14,:2]=[.5,.5];p[16,:2]=[.8,.8];before=p.copy()
        mask=np.zeros(33,bool);frame=np.zeros((100,100,3),np.uint8)
        draw_form_highlight(frame,p,mask,('right_shoulder','right_elbow','right_wrist'))
        self.assertFalse(frame.any())
        mask[14]=True;draw_form_highlight(frame,p,mask,('right_elbow',))
        self.assertTrue(frame.any());self.assertFalse(frame[80,80].any())
        np.testing.assert_array_equal(p,before)
