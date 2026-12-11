from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from ai_fitness_coach.analysis.adaptive_range import AdaptiveRangeSettings,CausalRangeCounter,recommend_review_method


class AdaptiveRangeTests(unittest.TestCase):
    def settings(self,**kw):
        return AdaptiveRangeSettings(**dict(dict(window_s=4,warmup_s=1,minimum_samples=10),**kw))

    def cycles(self):
        return np.tile(np.r_[np.zeros(15),np.linspace(0,30,20),np.full(8,30),np.linspace(30,0,20),np.zeros(15)],5)

    def test_static_pose_and_small_jitter_do_not_calibrate_or_count(self):
        engine=CausalRangeCounter(self.settings())
        for i,v in enumerate(25+np.sin(np.arange(300))*.6):engine.update(v,i/30)
        self.assertIsNone(engine.bounds);self.assertFalse(engine.calibrations)
        self.assertEqual(engine.engine.summary()['total'],0)

    def test_warmup_and_missing_reset_never_create_repetitions(self):
        engine=CausalRangeCounter(self.settings())
        for i,v in enumerate(self.cycles()[:200]):engine.update(v,i/30)
        self.assertGreaterEqual(engine.engine.summary()['total'],1)
        count=engine.engine.summary()['total']
        engine.update(None,200/30)
        self.assertIsNone(engine.bounds);self.assertEqual(len(engine.history),0)
        self.assertEqual(engine.engine.summary()['total'],count)
        for i in range(201,220):engine.update(0,i/30)
        self.assertEqual(engine.engine.summary()['total'],count)
        self.assertEqual(engine.reason,'warming_up')
        self.assertEqual(engine.engine.summary()['unknown'],count)

    def test_future_changes_cannot_change_prefix_and_range_is_frozen(self):
        values=self.cycles();cut=190
        trajectories=[]
        for version in [values,np.r_[values[:cut],np.full(len(values)-cut,1000)]]:
            engine=CausalRangeCounter(self.settings());prefix=[]
            for i,v in enumerate(version):
                previous_bounds=engine.bounds;previous_phase=engine.engine.phase
                event=engine.update(v,i/30)
                if previous_bounds is not None and engine.bounds is not None and previous_phase in {'outbound','returning'}:
                    self.assertEqual(previous_bounds,engine.bounds)
                if i<cut:prefix.append((engine.bounds,engine.engine.phase,engine.engine.summary()['total']))
            self.assertTrue(all(c['history_last_s']<c['at_s'] for c in engine.calibrations))
            trajectories.append(prefix)
        self.assertEqual(trajectories[0],trajectories[1])

    def test_gap_explicit_reset_and_invalid_settings(self):
        engine=CausalRangeCounter(self.settings())
        for i,v in enumerate(self.cycles()[:100]):engine.update(v,i/30)
        engine.update(10,10)
        self.assertEqual(engine.reason,'frame_gap');self.assertFalse(engine.history)
        engine.update(10,10.1,reset_measurements=True)
        self.assertIsNone(engine.bounds);self.assertFalse(engine.history)
        with self.assertRaises(ValueError):engine.update(10,10.1)
        for settings in [dict(warmup_s=0),dict(minimum_span_deg=float('nan')),dict(minimum_samples=3.5),dict(low_quantile=.9,high_quantile=.1)]:
            with self.assertRaises(ValueError):AdaptiveRangeSettings(**settings)

    def test_unarmed_range_expires_after_offset_change_without_false_count(self):
        engine=CausalRangeCounter(self.settings())
        values=np.r_[np.linspace(0,30,45),np.full(300,100)]
        for i,v in enumerate(values):engine.update(v,i/30)
        self.assertTrue(engine.calibrations)
        self.assertIsNone(engine.bounds)
        self.assertEqual(engine.engine.summary()['total'],0)

    def test_worse_or_equal_adaptation_cannot_replace_frozen_baseline(self):
        baseline=dict(event_f1=.85,count_mae=28)
        self.assertEqual(recommend_review_method(baseline,dict(event_f1=.75,count_mae=42)),'retain_static_research_baseline')
        self.assertEqual(recommend_review_method(baseline,baseline),'retain_static_research_baseline')
        self.assertEqual(recommend_review_method(baseline,dict(event_f1=.85,count_mae=20)),'adaptive_research_candidate')
        with self.assertRaises(ValueError):recommend_review_method(baseline,dict(event_f1=float('nan'),count_mae=0))


if __name__=='__main__':unittest.main()
