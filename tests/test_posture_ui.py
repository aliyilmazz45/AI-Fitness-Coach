"""Posture is archived, not a D82 active UI choice."""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from pathlib import Path
import sys,unittest
from PySide6.QtWidgets import QApplication
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from ai_fitness_coach.ui.window import CoachWindow


class ActiveScopeUITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.app=QApplication.instance() or QApplication([])
    def test_only_manual_and_automatic_counting_are_exposed(self):
        w=CoachWindow(ROOT,ROOT/'models/not_loaded.task')
        try:
            self.assertEqual(w.mode.count(),2)
            self.assertEqual(w.mode.currentIndex(),1)
            self.assertEqual(w.exercises.count(),13)
            self.assertFalse(w.exercises.isEnabled())
            w.mode.setCurrentIndex(0)
            self.assertTrue(w.exercises.isEnabled())
            self.assertIsNotNone(w.preparation)
        finally:w.close()
