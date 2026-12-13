"""D79: adaptive counter, signals, form bank and live recognition contracts."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ai_fitness_coach.analysis.adaptive_counter import AdaptiveCounterSettings, AdaptiveRepCounter  # noqa: E402
from ai_fitness_coach.analysis.form_features import REP_FEATURES, form_signals, summarize  # noqa: E402
from ai_fitness_coach.analysis.live_coach import LiveRepCoach, load_counter_settings, load_form_bank  # noqa: E402
from ai_fitness_coach.analysis.rep_signals import SPECS, exercise_channels  # noqa: E402

FPS = 30.0


def run(eid, series, settings=None):
    c = AdaptiveRepCounter(eid, settings or AdaptiveCounterSettings())
    for k, values in enumerate(series):
        c.update(values, k / FPS)
    return c


def cycles(n, low, high, period_s=2.0, rest_s=1.0, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(0, n * period_s, 1 / FPS)
    x = low + (high - low) * 0.5 * (1 - np.cos(2 * np.pi * t / period_s))
    x = np.r_[np.full(int(rest_s * FPS), low), x, np.full(int(rest_s * FPS), low)]
    return x + rng.normal(0, noise, len(x))


class AdaptiveCounterTests(unittest.TestCase):
    def test_counts_person_specific_range_without_population_thresholds(self):
        # Squat with knee 170->120 (shallow) and 175->70 (deep): both counted.
        for top, bottom in [(170, 120), (175, 70)]:
            x = cycles(8, bottom, top)[::-1]  # rest = high angle
            c = run("E01", [{"motion": v} for v in top + bottom - x])
            self.assertEqual(c.total, 8)

    def test_noise_and_rest_are_not_counted(self):
        rng = np.random.default_rng(1)
        c = run("E02", [{"motion": 160 + rng.normal(0, 3)} for _ in range(900)])
        self.assertEqual(c.total, 0)

    def test_long_gap_does_not_join_half_cycles(self):
        up = np.linspace(20, 120, 30); down = up[::-1]
        series = [{"left": None, "right": 20.0}] * 30 + [{"right": v} for v in up]
        series += [{"right": None}] * 60 + [{"right": v} for v in down] + [{"right": 20.0}] * 30
        c = run("E10", series)
        self.assertEqual(c.total, 0)

    def test_active_side_ignores_passive_limb_and_bilateral_is_one_rep(self):
        active = cycles(6, 10, 100); passive = 10 + 0.1 * (active - 10)
        c = run("E10", [{"left": p, "right": a} for a, p in zip(active, passive)])
        self.assertEqual(c.total, 6)
        both = run("E10", [{"left": a, "right": a} for a in active])
        self.assertEqual(both.total, 6)

    def test_per_side_counts_each_arm(self):
        left = cycles(5, 40, 160)[::-1]; right = np.roll(left, 30)
        c = run("E03", [{"left": a, "right": b} for a, b in zip(200 - left, 200 - right)])
        self.assertEqual(c.total, 10)

    def test_settings_validation(self):
        with self.assertRaises(ValueError):
            AdaptiveCounterSettings(low_fraction=0.8, high_fraction=0.7)
        settings, cfg = load_counter_settings(ROOT)
        self.assertEqual(cfg["decision"], "D79")
        self.assertIsInstance(settings, AdaptiveCounterSettings)


class SignalAndFormTests(unittest.TestCase):
    def pose(self, knee_bend=0.0):
        w = np.zeros((33, 4)); w[:, 3] = 0.99
        for side, x in (("l", -0.15), ("r", 0.15)):
            sh, el, wr, hip, kn, an = (11, 13, 15, 23, 25, 27) if side == "l" else (12, 14, 16, 24, 26, 28)
            w[sh, :3] = [x, -0.5, 0]; w[el, :3] = [x * 1.3, -0.25, 0]; w[wr, :3] = [x * 1.3, 0.0, 0]
            w[hip, :3] = [x * 0.7, 0, 0]; w[kn, :3] = [x * 0.7, 0.45, 0]
            w[an, :3] = [x * 0.7, 0.9 - 0.3 * math.sin(knee_bend), 0.45 * math.sin(knee_bend)]
        return w

    def test_every_exercise_has_a_signal(self):
        self.assertEqual(set(SPECS), {f"E{i:02d}" for i in range(1, 14)})
        for eid in SPECS:
            ch = exercise_channels(eid, self.pose())
            self.assertTrue(all(np.isfinite(v).all() for v in ch.values()), eid)

    def test_straight_leg_knee_angle_near_180(self):
        knee = exercise_channels("E01", self.pose())["motion"][0]
        self.assertGreater(knee, 175)
        self.assertLess(exercise_channels("E01", self.pose(1.0))["motion"][0], knee)

    def test_preparation_interrupts_before_data_keep_first_repetition(self):
        settings, _ = load_counter_settings(ROOT)
        counter = AdaptiveRepCounter("E10", settings)
        for _ in range(30):  # Ghost/framing preparation: session interrupts every frame
            counter.interrupt()
        t, events = 0.0, []
        for _ in range(3):
            for v in np.r_[np.linspace(5, 80, 30), np.linspace(80, 5, 30), np.full(15, 5.0)]:
                events += counter.update({"left": None, "right": float(v)}, t)
                t += 1 / 30
        self.assertEqual(len(events), 3)

    def test_view_requirement_marks_form_unmeasurable_outside_allowed_angle(self):
        req = {"E12": {"allowed_yaw_deg": [30, 90], "restricted": True, "guidance": "kameraya yan ya da çapraz dur"}}
        coach = LiveRepCoach("E12", form_bank=load_form_bank(ROOT), root=ROOT, view_requirements=req)
        self.assertEqual(coach.view_guidance, "kameraya yan ya da çapraz dur")
        t = 0.0
        for _ in range(4):  # frontal person (yaw ~0) bending/straightening the elbows
            for b in np.r_[np.linspace(0, 1.3, 30), np.linspace(1.3, 0, 30)]:
                w = self.pose(0.0)
                w[15, :3] = w[13, :3] + [0.0, -0.25 * math.sin(b), -0.25 * math.cos(b)]
                w[16, :3] = w[14, :3] + [0.0, -0.25 * math.sin(b), -0.25 * math.cos(b)]
                coach.update(w, t); t += 1 / 30
        events = coach.counter.events
        self.assertGreater(len(events), 0)
        self.assertTrue(all(e.form == "unknown" for e in events))
        self.assertEqual(coach.feedback["reason"], "view_unmeasurable")
        s = coach.summary()
        self.assertEqual(s["total"], s["correct"] + s["incorrect"] + s["unknown"])

    def test_view_requirement_config_covers_13_exercises(self):
        from ai_fitness_coach.analysis.live_coach import load_view_requirements
        req = load_view_requirements(ROOT)
        self.assertEqual(sorted(req), sorted(SPECS))
        for r in req.values():
            lo, hi = r["allowed_yaw_deg"]
            self.assertTrue(0 <= lo < hi <= 90)

    def test_form_bank_covers_13_exercises_and_returns_known_labels(self):
        bank = load_form_bank(ROOT)
        self.assertIsNotNone(bank)
        sig = form_signals(np.stack([self.pose(b) for b in np.linspace(0, 1.2, 40)]))
        for eid in SPECS:
            model = bank.for_exercise(eid)
            self.assertIsNotNone(model, eid)
            full = dict(zip(REP_FEATURES, summarize(sig, eid, 1.3)))
            out = model.predict([full[n] for n in model.features])
            self.assertIn(out["label"], {"correct", "incorrect", "unknown"})

    def test_live_coach_counts_and_keeps_total_identity(self):
        coach = LiveRepCoach("E01", form_bank=load_form_bank(ROOT), root=ROOT)
        bends = np.r_[np.zeros(30), np.tile(np.r_[np.linspace(0, 1.3, 30), np.linspace(1.3, 0, 30)], 5), np.zeros(30)]
        for k, b in enumerate(bends):
            coach.update(self.pose(b), k / FPS)
        s = coach.summary()
        self.assertEqual(s["total"], 5)
        self.assertEqual(s["total"], s["correct"] + s["incorrect"] + s["unknown"])


class LiveRecognitionTests(unittest.TestCase):
    def test_static_pose_is_rest_not_an_exercise(self):
        from ai_fitness_coach.analysis.live_recognition import LiveRecognizer
        r = LiveRecognizer()
        pose = SignalAndFormTests().pose()
        state = None
        for k in range(int((r.window_s + 1) * FPS)):
            state = r.update(pose, k / FPS)
        self.assertEqual(state["label"], "rest")


if __name__ == "__main__":
    unittest.main()
