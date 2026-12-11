from pathlib import Path
import sys,unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from ai_fitness_coach.analysis.gap_counter import GapAwareCycleCounter
from ai_fitness_coach.analysis.repetitions import CycleSettings


class GapCounterTests(unittest.TestCase):
    def engine(self):return GapAwareCycleCounter(CycleSettings(10,45,1,phase_hold_s=.06),missing_grace_s=.15)

    def feed(self,engine,values,start=0,allowed=True):
        for i,v in enumerate(values):engine.update(v,start+i/30,measurement_allowed=allowed)
        return start+len(values)/30

    def test_short_loss_does_not_make_hidden_target_or_hidden_return_evidence(self):
        e=self.engine()
        t=self.feed(e,[0]*10+[20]*10+[None]*2+[20]*10+[0]*10)
        self.assertEqual(e.summary()['total'],0)
        # Target is fully observed before loss. Missing frames cannot complete
        # return; a new observed baseline dwell is required.
        t=self.feed(e,[0]*10+[20]*10+[60]*5+[20]*5+[None]*2,t)
        self.assertEqual(e.summary()['total'],0)
        self.feed(e,[0]*5,t)
        self.assertEqual(e.summary()['unknown'],1)

    def test_grace_cannot_bridge_long_loss_or_explicit_framing_loss(self):
        for mode in ['long','framing']:
            e=self.engine();t=self.feed(e,[0]*10+[30]*10+[60]*5)
            t=self.feed(e,[None]*8 if mode=='long' else [None]*2,t,allowed=mode!='framing')
            self.feed(e,[0]*10,t)
            self.assertEqual(e.summary()['total'],0)

    def test_gap_does_not_accumulate_target_dwell_or_emit_during_missing(self):
        e=self.engine();t=self.feed(e,[0]*10+[30]*10+[60])
        for i in range(2):self.assertIsNone(e.update(None,t+i/30))
        t+=2/30
        self.feed(e,[60]+[0]*10,t)
        self.assertEqual(e.summary()['total'],0)

    def test_clock_parameters_and_future_independence(self):
        with self.assertRaises(ValueError):GapAwareCycleCounter(CycleSettings(10,45,1),missing_grace_s=.2)
        a=self.engine();b=self.engine()
        prefix=[0]*10+[30]*10+[60]*5+[None]*2
        t=self.feed(a,prefix);self.feed(b,prefix)
        self.assertEqual(a.summary(),b.summary());self.assertEqual(a.phase,b.phase)
        with self.assertRaises(ValueError):a.update(None,t-1/30)
        self.feed(a,[0]*10,t);self.feed(b,[60]*10,t)
        self.assertEqual(a.summary()['total'],1);self.assertEqual(b.summary()['total'],0)
