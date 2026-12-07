"""Regression checks for the requested simple face/hand display."""
from pathlib import Path
import sys
import unittest
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / "src"))
from ai_fitness_coach.ui.skeleton import visible_landmarks, draw_skeleton


class SimpleSkeletonTests(unittest.TestCase):
    def test_small_face_and_original_hand_remain_visible_without_moving_ear(self):
        points = np.full((33,4),np.nan,dtype=np.float32)
        # A small face occupies only 6% of the frame, independent of distance gates.
        for i,x,y in [(0,.50,.12),(1,.49,.10),(2,.48,.10),(3,.47,.11),(7,.45,.12),
                      (4,.51,.10),(5,.52,.10),(6,.53,.11),(8,.55,.12),(9,.49,.15),(10,.51,.15),
                      (15,.2,.6),(17,.18,.5),(19,.24,.5),(21,.26,.58)]:
            points[i] = [x,y,0,1]
        before = points.copy()
        frame = np.zeros((400,600,3),dtype=np.uint8)
        valid = visible_landmarks(points)
        draw_skeleton(frame,points,valid)
        for i in (7,8,9,10,17,19,21):
            x,y = (points[i,:2] * [600,400]).astype(int)
            self.assertTrue(frame[y,x].any())
        self.assertTrue(frame[200,126].any())  # Original coarse hand's tip-to-tip edge.
        np.testing.assert_array_equal(points,before)

    def test_missing_or_low_visibility_joint_is_not_drawn(self):
        points = np.full((33,4),np.nan,dtype=np.float32)
        points[7] = [0.3,0.3,0,0.1]
        points[29] = [0.7,0.8,0,1]
        frame = np.zeros((200,200,3),dtype=np.uint8)
        draw_skeleton(frame,points,visible_landmarks(points))
        self.assertFalse(frame[60,60].any())
        self.assertTrue(frame[160,140].any())
        self.assertFalse(visible_landmarks(None).any())


if __name__ == "__main__":
    unittest.main(verbosity=2)
