"""D82: retired form providers cannot affect the active counter/UI."""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from pathlib import Path
import sys,unittest
from unittest.mock import patch
from PySide6.QtWidgets import QApplication
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import test_analysis_session as session_tests
from ai_fitness_coach.ui.window import CoachWindow
from ai_fitness_coach.analysis.session import AnalysisSnapshot


class CountOnlyBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.app=QApplication.instance() or QApplication([])

    def test_form_model_loaders_are_not_called_by_session(self):
        with patch('ai_fitness_coach.analysis.live_coach.load_form_bank',side_effect=AssertionError('Form loaded')):
            s=session_tests.AnalysisSessionTests().session()
            result,_=session_tests.AnalysisSessionTests().feed(s,[0]*20)
            self.assertIsNone(result.form)
            self.assertFalse(hasattr(s,'form_bank'))

    def test_legacy_form_payload_is_not_displayed(self):
        w=CoachWindow(ROOT,ROOT/'models/not_loaded.task')
        try:
            snap=AnalysisSnapshot(1,1,'E01',None,dict(total=7,available=True),None,'Counting',dict(message='FORM ERROR'))
            w.show_analysis(snap)
            self.assertIn('7',w.analysis_status.text())
            self.assertFalse(hasattr(w,'form_status'))
            self.assertNotIn('FORM ERROR',w.analysis_status.text())
        finally:w.close()

    def test_form_fields_absent_after_clock_loss_and_reset(self):
        helper=session_tests.AnalysisSessionTests();s=helper.session()
        result,_=helper.feed(s,[0]*10)
        self.assertNotIn('correct',result.counter)
        self.assertIsNone(s.update(None,None,None,(640,480)).form)
        s.configure(1,'E10',2)
        self.assertIsNone(s.update(None,None,1,(640,480)).form)
