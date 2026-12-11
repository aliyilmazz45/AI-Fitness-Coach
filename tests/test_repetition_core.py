from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from ai_fitness_coach.data.repetition_core import common_core,causal_feature_support,core_windows


class RepetitionCoreTests(unittest.TestCase):
    def test_intersection_is_subset_of_every_hypothesis(self):
        for first in range(1,10):
            for last in range(first+2,20):
                core=common_core(first,last,25)
                selected=set(range(core['core_start'],core['core_stop']))
                for a,z in core['hypotheses'].values():self.assertLessEqual(selected,set(range(a,z)))
        self.assertEqual((common_core(5,10,20)['core_start'],common_core(5,10,20)['core_stop']),(5,9))

    def test_out_of_bounds_never_clipped_or_resolved(self):
        for first,last,n in [(1012,1095,1095),(3390,3440,3440),(1110,1185,1184),(0,50,80),(-1,5,20),(5,4,20)]:
            core=common_core(first,last,n)
            self.assertEqual(core['status'],'quarantined_invalid_hypothesis')
            self.assertIsNone(core['core_start'])
        with self.assertRaises(ValueError):common_core(1.2,10,20)

    def test_velocity_support_and_both_endpoint_interpretations(self):
        times=np.arange(301)/30;grid,indices,usable=causal_feature_support(times)
        x=np.ones((len(grid),314),dtype=np.float32)
        core=common_core(30,240,301)
        windows=core_windows(x,core,indices,usable,dict(window_frames=40,stride_frames=20,minimum_normalized_fraction=.8,minimum_mean_joint_fraction=.45))
        self.assertTrue(windows)
        for w in windows:
            values=indices[w['window_start']:w['window_stop']]
            self.assertGreaterEqual(values.min()-1,30);self.assertLess(values.max(),239)
        self.assertFalse(core['exact_boundary_verified'])

    def test_missing_or_stale_support_never_fills_a_window(self):
        _,indices,usable=causal_feature_support(np.arange(301)/30)
        usable[::20]=False
        x=np.ones((len(indices),314),dtype=np.float32)
        self.assertEqual(core_windows(x,common_core(1,299,301),indices,usable,dict(window_frames=40,stride_frames=20,minimum_normalized_fraction=.8,minimum_mean_joint_fraction=.45)),[])
        with self.assertRaises(ValueError):causal_feature_support([0,.2,.1])


if __name__=='__main__':unittest.main()
