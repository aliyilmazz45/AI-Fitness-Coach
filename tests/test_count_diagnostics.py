"""Synthetic logic tests; never dataset/model performance claims."""
import json
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'scripts'))
from diagnose_squat_counter import longest_dwell,interval_evidence,trace_sequence
from ai_fitness_coach.analysis.calibration import fit_relaxed_squat_candidates


class CounterDiagnosticTests(unittest.TestCase):
    def candidate(self):
        return dict(baseline_threshold=155.,target_threshold=125.,direction=-1,
                    phase_hold_s=.08,min_cycle_s=.6,max_cycle_s=12.)

    def test_dwell_counts_elapsed_span_and_missing_breaks_hold(self):
        self.assertEqual(longest_dwell([True]),0)
        self.assertAlmostEqual(longest_dwell([True]*4),.1)
        self.assertEqual(longest_dwell([True,False,True]),0)
        with self.assertRaises(ValueError):longest_dwell([True],fps=float('nan'))
        local=interval_evidence([160]*5+[140]*10+[np.nan]+[160]*5,self.candidate())
        self.assertIn('measurement_missing',local['flags'])
        self.assertIn('target_dwell_absent_in_interval',local['flags'])
        self.assertNotIn('baseline_dwell_absent_in_interval',local['flags'])

    def test_continuous_replay_does_not_make_shallow_or_static_pose_a_rep(self):
        # Two annotated shallow excursions remain incomplete, not forced counts.
        values=np.array([165]*15+[140]*20+[165]*15+[140]*20+[165]*15,dtype=float)
        seq=dict(frames=len(values),left=(values,np.ones(len(values),bool)),
                 right=(values,np.ones(len(values),bool)),row={'local_path':'synthetic'},sha256='fixture',
                 references=[dict(first_frame=15,last_frame=49,physical_rep_id='a',form_label='incorrect'),
                             dict(first_frame=50,last_frame=84,physical_rep_id='b',form_label='incorrect')])
        result=trace_sequence(seq,self.candidate())
        self.assertEqual((result['tp'],result['fp'],result['fn']),(0,0,2))
        self.assertEqual(result['partial_reasons']['incomplete_range'],2)
        self.assertTrue(all('target_dwell_absent_in_interval' in r['flags'] for r in result['missed']))

    def test_train_quantile_alternatives_preserve_hysteresis_and_cycle_guards(self):
        config=json.loads((ROOT/'configs/squat_calibration.json').read_text())
        q=dict(p90={'0.1':155,'0.25':160},p10={'0.75':120,'0.9':140})
        candidates=fit_relaxed_squat_candidates(q,config)
        self.assertEqual(len(candidates),4)
        for c in candidates:
            self.assertGreater(c['baseline_threshold'],c['target_threshold'])
            self.assertEqual(c['min_cycle_s'],.6)
            self.assertEqual(c['phase_hold_s'],.08)
        changed={**config,'minimum_train_span_deg':100}
        with self.assertRaises(ValueError):fit_relaxed_squat_candidates(q,changed)
        with self.assertRaises(ValueError):fit_relaxed_squat_candidates(q,{**config,'hysteresis_inset_fraction':.5})
        with self.assertRaises(ValueError):fit_relaxed_squat_candidates(
            dict(p90={'0.1':float('nan'),'0.25':160},p10=q['p10']),config)


if __name__=='__main__':unittest.main()
