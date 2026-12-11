from pathlib import Path
import sys
import unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from ai_fitness_coach.data.form_observation import stable_chain_fractions


class FormObservationTests(unittest.TestCase):
    def test_opposite_partial_chains_do_not_become_one_stable_full_window(self):
        x=np.zeros((40,314));x[:,313]=1;x[:,132:165]=1
        x[:20,132+11]=0;x[20:,132+12]=0
        profile=dict(measurement_joint_sets=dict(left=['left_shoulder'],right=['right_shoulder']))
        fractions,_=stable_chain_fractions(x,profile,[dict(window_start=0,window_stop=40)])
        self.assertEqual(fractions.tolist(),[.5])
        # Plenty of generic visible joints does not establish either complete arm.
        self.assertGreater(float(x[:,132:165].mean()),.9)

    def test_bilateral_missing_and_out_of_bounds_are_explicit(self):
        x=np.zeros((40,314));x[:,313]=1;x[:,132:165]=1;x[:,132+12]=0
        profile=dict(measurement_joint_sets=dict(bilateral=['left_shoulder','right_shoulder']))
        f,_=stable_chain_fractions(x,profile,[dict(window_start=0,window_stop=40)])
        self.assertEqual(f.tolist(),[0.])
        with self.assertRaises(ValueError):stable_chain_fractions(x,profile,[dict(window_start=0,window_stop=41)])
        self.assertEqual(len(stable_chain_fractions(x,profile,[])[0]),0)
