import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from PySide6.QtWidgets import QApplication, QComboBox
from ai_fitness_coach.ui.window import CoachWindow


class JobStatusUITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.app = QApplication.instance() or QApplication([])

    def test_background_notice_updates_without_extra_controls_or_camera(self):
        with patch('ai_fitness_coach.ui.window.background_status', return_value='Veri hazırlığı kesildi: 3/27 video korunuyor.'):
            window = CoachWindow(ROOT, ROOT / 'models/not_used.task')
        try:
            self.assertIn('kesildi', window.background_status.text())
            self.assertIsNone(window.worker)
            self.assertEqual(len(window.findChildren(QComboBox)), 2)
            with patch('ai_fitness_coach.ui.window.background_status', return_value='13 hareket için tanıma ve form modelleri eğitiliyor.'):
                window.refresh_background_status()
            self.assertIn('eğitiliyor', window.background_status.text())
            self.assertNotIn('kesildi', window.background_status.text())
        finally:
            window.close()
        self.assertFalse(window.background_timer.isActive())


if __name__ == '__main__': unittest.main()
