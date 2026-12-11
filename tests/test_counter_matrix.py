from pathlib import Path
import sys,unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from ai_fitness_coach.analysis.counter_matrix import fit_ranges,replay_components


class CounterMatrixTests(unittest.TestCase):
    def test_TRAIN_only_ranges_and_missing_labels_do_not_create_good_form(self):
        values=np.r_[np.zeros(25),np.ones(25)*90]
        signal=dict(values={'phase':values},valid=np.ones(50,bool))
        with self.assertRaises(ValueError):fit_ranges([dict(partition='validation',components={'motion':signal})],'E10')
        ranges=fit_ranges([dict(partition='train',components={'motion':signal})],'E10')
        self.assertEqual(ranges['phase']['baseline'],0);self.assertEqual(ranges['phase']['target'],90)
        wave=np.r_[np.zeros(10),np.linspace(0,90,20),np.ones(10)*90,np.linspace(90,0,20),np.zeros(10)]
        r=replay_components({'right':dict(values={'phase':wave},valid=np.ones(len(wave),bool))},ranges)
        self.assertEqual(r['total'],1);self.assertEqual(r['summary']['unknown'],1)

    def test_invisible_gap_does_not_join_a_cycle_or_fabricate_source_side(self):
        values=np.r_[np.zeros(10),np.ones(10)*90,np.zeros(10)]
        valid=np.ones(30,bool);valid[15]=False
        r=replay_components({'right':dict(values={'phase':values},valid=valid)},dict(phase=dict(baseline=0,target=90)))
        self.assertEqual(r['total'],0)
        self.assertIsNone(replay_components({},dict(phase=dict(baseline=0,target=90)))['total'])
