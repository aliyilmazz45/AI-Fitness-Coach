"""Known synthetic motion timelines, not measured exercise/model performance."""
from dataclasses import replace
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from ai_fitness_coach.analysis.repetitions import (
    CycleSettings, CycleCounter, CounterSession, FormEvidence,
)
from ai_fitness_coach.analysis.counter_profiles import load_counter_profiles,build_counter_session


def settings():
    return CycleSettings(0.2,0.8,1,phase_hold_s=0.1,min_cycle_s=0.6,max_cycle_s=3,min_partial_s=0.15)


def wave(t):
    if t<0:return 0.0
    t=t%2.2
    if t<0.3:return 0.0
    if t<0.9:return (t-0.3)/0.6
    if t<1.15:return 1.0
    if t<1.75:return 1-(t-1.15)/0.6
    return 0.0


def replay(counter,seconds=4.4,hz=20,form=None):
    events=[]
    for i in range(int(seconds*hz)+1):
        t=i/hz
        event=counter.update(wave(t),t,form=form(t) if form else None)
        if event:events.append(event)
    return events


class RepetitionTests(unittest.TestCase):
    def test_two_full_cycles_unknown_form_and_no_hold_double_count(self):
        c=CycleCounter(settings(),event_prefix='demo')
        events=replay(c)
        self.assertEqual(len(events),2)
        self.assertEqual(c.summary(),dict(total=2,correct=0,incorrect=0,unknown=2,partial=0))
        for i in range(1,31):c.update(0,4.4+i/20)
        self.assertEqual(c.summary()['total'],2)

    def test_sampling_rate_and_decreasing_angle_direction(self):
        for hz in [15,20,30,60]:
            c=CycleCounter(settings());replay(c,hz=hz)
            self.assertEqual(c.summary()['total'],2,hz)
        c=CycleCounter(replace(settings(),baseline_threshold=160,target_threshold=100,direction=-1))
        for i in range(89):c.update(180-90*wave(i/20),i/20)
        self.assertEqual(c.summary()['total'],2)

    def test_starting_mid_rep_does_not_count_return_as_a_full_cycle(self):
        c=CycleCounter(settings())
        for i in range(21):c.update(1 if i<12 else 0,i/20)
        self.assertEqual(c.summary()['total'],0)
        for i in range(45):c.update(wave(i/20),1.1+i/20)
        self.assertEqual(c.summary()['total'],1)

    def test_incomplete_range_counts_partial_not_total(self):
        c=CycleCounter(settings())
        for i in range(45):c.update(wave(i/20)*0.6,i/20)
        self.assertEqual(c.summary()['total'],0)
        self.assertEqual(c.summary()['partial'],1)
        self.assertEqual(c.partials[0].reason,'incomplete_range')

    def test_jitter_and_single_target_spike_never_complete_rep(self):
        c=CycleCounter(settings())
        for i in range(20):c.update(0,i/20)
        for i in range(1,61):c.update(0.21 if i%2 else 0.19,0.95+i/20)
        self.assertEqual(c.summary()['total'],0)
        self.assertEqual(c.summary()['partial'],0)
        c=CycleCounter(settings())
        for i in range(21):c.update(1 if i==10 else 0,i/20)
        self.assertEqual(c.summary()['total'],0)

    def test_short_cycle_is_not_a_rep(self):
        c=CycleCounter(replace(settings(),phase_hold_s=0.02,min_partial_s=0.05))
        for i in range(51):
            c.update(1 if 20<=i<30 else 0,i/100)
        self.assertEqual(c.summary()['total'],0)
        self.assertEqual(c.partials[0].reason,'too_fast')

    def test_missing_measurement_and_recovery_cannot_bridge_cycle(self):
        c=CycleCounter(settings())
        for i in range(21):c.update(wave(i/20),i/20)
        c.update(None,1.05)
        for i in range(1,15):c.update(None,1.05+i/20,measurement_allowed=False)
        for i in range(1,7):c.update(0,1.75+i/20)
        self.assertEqual(c.summary()['total'],0)
        self.assertEqual(c.summary()['partial'],1)
        for i in range(45):c.update(wave(i/20),2.1+i/20)
        self.assertEqual(c.summary()['total'],1)

    def test_gap_low_confidence_reset_and_timeout_abort(self):
        for mode in ['gap','confidence','reset','timeout']:
            c=CycleCounter(settings())
            for i in range(21):c.update(wave(i/20),i/20)
            if mode=='gap':c.update(0,2.0)
            elif mode=='confidence':c.update(0,1.05,confidence=0.1)
            elif mode=='reset':c.update(0,1.05,reset_measurements=True)
            else:
                for i in range(1,70):c.update(1,1+i/20)
            self.assertEqual(c.summary()['total'],0,mode)
            self.assertEqual(c.summary()['partial'],1,mode)

    def test_stale_gap_does_not_invent_partial_duration(self):
        c=CycleCounter(settings())
        for i in range(7):c.update(0,i/20)
        c.update(1,0.35)
        c.update(None,10,measurement_allowed=False)
        self.assertEqual(c.summary()['partial'],0)

    def test_form_correct_incorrect_and_unknown_coverage(self):
        c=CycleCounter(settings())
        replay(c,form=lambda t:FormEvidence('incorrect' if 0.5<=t<=1 else 'correct',0.95,'model'))
        self.assertEqual(c.summary()['total'],2)
        self.assertEqual(c.summary()['incorrect'],1)
        self.assertEqual(c.summary()['correct'],1)
        c=CycleCounter(settings());replay(c,form=lambda t:FormEvidence('correct',0.3,'model'))
        self.assertEqual(c.summary()['unknown'],2)
        c=CycleCounter(settings());replay(c,form=lambda t:FormEvidence('correct',0.95,'model') if t%2.2<1 else None)
        self.assertEqual(c.summary()['unknown'],2)

    def test_late_rep_form_is_idempotent_and_total_is_preserved(self):
        c=CycleCounter(settings(),event_prefix='test');events=replay(c)
        good=FormEvidence('correct',0.9,'model',unit='repetition')
        c.resolve_form(events[0].id,good);c.resolve_form(events[0].id,good)
        self.assertEqual(c.summary(),dict(total=2,correct=1,incorrect=0,unknown=1,partial=0))
        with self.assertRaises(ValueError):c.resolve_form(events[0].id,FormEvidence('incorrect',0.9,'model','repetition'))
        with self.assertRaises(KeyError):c.resolve_form('not-an-event',good)
        with self.assertRaises(ValueError):FormEvidence('correct',1,'model','video')
        with self.assertRaises(ValueError):c.resolve_form(events[1].id,FormEvidence('correct',1,'model','frame'))

    def test_invalid_settings_timestamps_and_form_scopes_fail(self):
        with self.assertRaises(ValueError):CycleSettings(1,1,1)
        with self.assertRaises(ValueError):CycleSettings(0,1,-1)
        with self.assertRaises(ValueError):CycleSettings(float('nan'),1,1)
        c=CycleCounter(settings());c.update(0,0)
        with self.assertRaises(ValueError):c.update(0,0)
        with self.assertRaises(ValueError):c.update(0,-1)
        with self.assertRaises(ValueError):c.update(0,1,confidence=2)
        with self.assertRaises(ValueError):c.update(0,1,form=FormEvidence('correct',1,'model','repetition'))


class CounterRoutingTests(unittest.TestCase):
    def test_alternating_curl_counts_each_arm_not_each_pair(self):
        c=CounterSession(settings(),'independent_sides',['left','right'],session_id='curl')
        for i in range(111):c.update(dict(left=wave(i/20),right=wave(i/20-1.1)),i/20)
        s=c.summary();self.assertEqual(s['total'],4)
        self.assertEqual(s['by_side']['left']['total'],2);self.assertEqual(s['by_side']['right']['total'],2)
        self.assertEqual(s['unknown'],4)

    def test_lunge_one_active_leg_and_side_change_cannot_double_count(self):
        c=CounterSession(settings(),'single_active_side',['left','right'])
        with self.assertRaises(ValueError):c.update(dict(left=0,right=0),0)
        for i in range(21):c.update(dict(left=wave(i/20)),i/20)
        c.update(dict(right=0),1.05)
        self.assertEqual(c.summary()['total'],0)
        self.assertEqual(c.summary()['partial'],1)
        for i in range(45):c.update(dict(right=wave(i/20)),1.1+i/20)
        self.assertEqual(c.summary()['total'],1)
        self.assertEqual(c.summary()['by_side']['right']['total'],1)

    def test_missing_curl_side_pauses_both_and_composite_is_single(self):
        c=CounterSession(settings(),'independent_sides',['left','right'])
        for i in range(21):c.update(dict(left=wave(i/20),right=0),i/20)
        c.update(dict(left=0),1.05)
        self.assertEqual(c.summary()['total'],0)
        self.assertEqual(c.summary()['partial'],1)
        for i in range(1,6):c.update(dict(left=0,right=None),1.05+i/20)
        self.assertEqual(c.summary()['total'],0)
        c=CounterSession(settings(),'single_cycle',['motion'])
        for i in range(45):c.update(dict(motion=wave(i/20)),i/20)
        self.assertEqual(c.summary()['total'],1)
        with self.assertRaises(ValueError):CounterSession(settings(),'single_cycle',['left','right'])

    def test_all_13_profiles_are_present_and_uncalibrated_fail_closed(self):
        registry=load_counter_profiles()
        self.assertEqual(len(registry['profiles']),13)
        for exercise_id in registry['profiles']:
            with self.assertRaises(ValueError):build_counter_session(registry,exercise_id)
        self.assertEqual(registry['profiles']['E03']['routing'],'independent_sides')
        self.assertEqual(registry['profiles']['E09']['routing'],'single_active_side')
        self.assertEqual(registry['profiles']['E13']['channels'],['right'])

    def test_validated_synthetic_factory_and_per_exercise_overrides(self):
        registry=deepcopy(load_counter_profiles());p=registry['profiles']['E01']
        p.update(enabled=True,calibration_status='validated',signal_adapter_validated=True,
                 signal_unit='dimensionless',thresholds=dict(baseline_threshold=0.2,target_threshold=0.8,direction=1),
                 engine_overrides=dict(min_cycle_s=0.7))
        session=build_counter_session(registry,'E01',session_id='synthetic_only')
        self.assertEqual(session.engines['motion'].settings.min_cycle_s,0.7)
        for i in range(45):session.update(dict(motion=wave(i/20)),i/20)
        self.assertEqual(session.summary()['total'],1)
        event=session.engines['motion'].repetitions[0]
        session.resolve_form(event.id,FormEvidence('incorrect',0.9,'hybrid','repetition'))
        self.assertEqual(session.summary()['incorrect'],1)
        self.assertEqual(session.summary()['total'],1)


if __name__=='__main__':unittest.main()
