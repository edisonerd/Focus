"""Unit tests for session_manager.py (stdlib unittest; also runs under pytest)."""
import ast
import os
import unittest

from session_manager import EventKind as K
from session_manager import SessionConfig, SessionManager, State


class FakeClock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t

    def advance(self, secs):
        self.t += secs


class Base(unittest.TestCase):
    def make(self, cfg=None):
        self.clock = FakeClock()
        self.unloads = []
        self.mgr = SessionManager(cfg, clock=self.clock, unload_model_fn=lambda: self.unloads.append(1))
        return self.mgr

    def setUp(self):
        self.make()

    def run_for(self, seconds, step=1.0):
        events = []
        for _ in range(int(round(seconds / step))):
            self.clock.advance(step)
            events.extend(self.mgr.tick())
        return events

    @staticmethod
    def kinds(events):
        return [e.kind for e in events]

    def to_break(self):
        self.mgr.start("write report", 90)
        self.run_for(45 * 60)
        self.assertIs(self.mgr.state, State.FREE_ROAM_BREAK)


class TestPurity(unittest.TestCase):
    def test_only_stdlib_imports(self):
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "session_manager.py")
        with open(path, encoding="utf-8") as f:
            tree = ast.parse(f.read())
        mods = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                mods.update(a.name.split(".")[0] for a in n.names)
            elif isinstance(n, ast.ImportFrom):
                mods.add((n.module or "").split(".")[0])
        self.assertLessEqual(mods, {"__future__", "time", "dataclasses", "enum", "typing"})


class TestLifecycle(Base):
    def test_start_stop_and_validation(self):
        self.assertIs(self.mgr.state, State.IDLE)
        self.assertFalse(self.mgr.should_capture)
        ev = self.mgr.start("  study  ", 30)
        self.assertEqual(self.kinds(ev), [K.SESSION_STARTED])
        self.assertIs(self.mgr.state, State.FOCUS)
        self.assertEqual(self.mgr.goal, "study")
        self.assertTrue(self.mgr.should_capture)
        with self.assertRaises(ValueError):
            self.mgr.start("again", 10)
        ev = self.mgr.stop()
        self.assertEqual(self.kinds(ev), [K.SESSION_STOPPED])
        self.assertIs(self.mgr.state, State.IDLE)
        for bad in (("", 10), ("x", 0), ("x", -5)):
            with self.assertRaises(ValueError):
                self.mgr.start(*bad)
        self.assertEqual(self.mgr.stop(), [])  # no-op when idle

    def test_short_session_completes_without_break(self):
        self.mgr.start("x", 59)
        self.assertFalse(self.mgr.break_planned)
        ev = self.run_for(59 * 60)
        self.assertNotIn(K.BREAK_STARTED, self.kinds(ev))
        self.assertEqual(self.kinds(ev)[-1], K.SESSION_COMPLETE)
        self.assertIs(self.mgr.state, State.IDLE)

    def test_restart_after_complete_resets(self):
        self.mgr.start("x", 1)
        self.run_for(60)
        self.mgr.start("y", 5)
        self.assertEqual(self.mgr.focus_elapsed_s, 0)
        self.assertEqual(self.mgr.nudge_count, 0)

    def test_config_validation(self):
        for kw in ({"break_at_fraction": 1.0}, {"break_at_fraction": 0}, {"strikes_to_nudge": 0}, {"grace_s": 0}):
            with self.assertRaises(ValueError):
                SessionConfig(**kw)


class TestBreak(Base):
    def test_break_threshold_and_midpoint(self):
        self.mgr.start("x", 60)
        self.assertEqual(self.mgr.break_start_at_s, 30 * 60)
        self.mgr.stop()
        self.mgr.start("x", 90)
        self.assertEqual(self.mgr.break_start_at_s, 45 * 60)

    def test_break_starts_at_45_min_and_unloads_model(self):
        self.mgr.start("x", 90)
        ev = self.run_for(45 * 60 - 1)
        self.assertEqual(ev, [])
        self.assertIs(self.mgr.state, State.FOCUS)
        ev = self.run_for(1)
        self.assertEqual(self.kinds(ev), [K.BREAK_STARTED, K.UNLOAD_MODEL])
        self.assertIs(self.mgr.state, State.FREE_ROAM_BREAK)
        self.assertEqual(self.unloads, [1])
        self.assertFalse(self.mgr.should_capture)
        self.assertFalse(self.mgr.poll_due())
        self.assertEqual(self.mgr.break_remaining_s, 600)

    def test_two_minute_warning_fires_once(self):
        self.to_break()
        self.assertNotIn(K.BREAK_WARNING, self.kinds(self.run_for(8 * 60 - 1)))
        ev = self.run_for(1)
        self.assertEqual(self.kinds(ev), [K.BREAK_WARNING])
        self.assertEqual(self.mgr.break_remaining_s, 120)
        self.assertNotIn(K.BREAK_WARNING, self.kinds(self.run_for(60)))

    def test_break_end_then_30s_grace_then_monitoring(self):
        self.to_break()
        ev = self.run_for(10 * 60)
        self.assertEqual(self.kinds(ev)[-1], K.BREAK_ENDED)
        self.assertIs(self.mgr.state, State.GRACE_PERIOD)
        self.assertFalse(self.mgr.should_capture)
        self.assertFalse(self.mgr.poll_due())
        self.run_for(29)
        self.assertIs(self.mgr.state, State.GRACE_PERIOD)
        ev = self.run_for(1)
        self.assertEqual(self.kinds(ev), [K.GRACE_ENDED])
        self.assertIs(self.mgr.state, State.FOCUS)
        self.assertTrue(self.mgr.should_capture)
        self.assertTrue(self.mgr.poll_due())  # first check right after grace

    def test_break_time_not_counted_as_focus(self):
        self.to_break()
        self.run_for(10 * 60 + 30)  # break + grace
        self.assertEqual(self.mgr.focus_elapsed_s, 45 * 60 + 30)
        ev = self.run_for(90 * 60 - (45 * 60 + 30))
        self.assertEqual(self.kinds(ev)[-1], K.SESSION_COMPLETE)

    def test_only_one_break_per_session(self):
        self.to_break()
        ev = self.run_for(10 * 60 + 30 + 44 * 60)
        self.assertNotIn(K.BREAK_STARTED, self.kinds(ev))

    def test_end_break_early(self):
        self.to_break()
        self.run_for(60)
        ev = self.mgr.end_break_early()
        self.assertEqual(self.kinds(ev), [K.BREAK_ENDED])
        self.assertIs(self.mgr.state, State.GRACE_PERIOD)

    def test_single_big_tick_crosses_several_boundaries(self):
        self.mgr.start("x", 90)
        self.clock.advance(54 * 60)  # 45 focus + 9 break, one tick
        ev = self.mgr.tick()
        self.assertEqual(self.kinds(ev), [K.BREAK_STARTED, K.UNLOAD_MODEL, K.BREAK_WARNING])
        self.assertAlmostEqual(self.mgr.break_remaining_s, 60, places=3)
        self.clock.advance(10 * 60)
        ev = self.mgr.tick()
        self.assertEqual(self.kinds(ev), [K.BREAK_ENDED, K.GRACE_ENDED])
        self.assertIs(self.mgr.state, State.FOCUS)

    def test_unload_model_public_method(self):
        self.assertTrue(self.mgr.unload_model())
        self.assertEqual(self.unloads, [1])
        no_fn = SessionManager(clock=FakeClock())
        self.assertFalse(no_fn.unload_model())

        def boom():
            raise RuntimeError("ollama down")

        bad = SessionManager(clock=FakeClock(), unload_model_fn=boom)
        self.assertFalse(bad.unload_model())
        self.assertIsInstance(bad.last_unload_error, RuntimeError)
        bad.start("x", 60)
        bad._clock.advance(30 * 60)
        self.assertIn(K.BREAK_STARTED, self.kinds(bad.tick()))  # failure doesn't break the machine


class TestPollingAndStrikes(Base):
    def test_adaptive_polling_backoff(self):
        self.mgr.start("x", 30)
        self.assertEqual(self.mgr.poll_interval_s, 25)
        self.run_for(299)
        self.assertEqual(self.mgr.poll_interval_s, 25)
        self.run_for(1)
        self.assertEqual(self.mgr.poll_interval_s, 45)
        self.run_for(299)
        self.assertEqual(self.mgr.poll_interval_s, 45)
        self.run_for(1)
        self.assertEqual(self.mgr.poll_interval_s, 60)

    def test_poll_due_follows_interval(self):
        self.mgr.start("x", 30)
        self.run_for(24)
        self.assertFalse(self.mgr.poll_due())
        self.run_for(1)
        self.assertTrue(self.mgr.poll_due())
        self.mgr.record_verdict(True)
        self.assertFalse(self.mgr.poll_due())
        self.run_for(25)
        self.assertTrue(self.mgr.poll_due())

    def test_two_strike_rule_and_tightening(self):
        self.mgr.start("x", 30)
        self.run_for(400)
        self.assertEqual(self.mgr.poll_interval_s, 45)
        ev = self.mgr.record_verdict(False, "youtube")
        self.assertEqual(ev, [])  # strike 1: no nudge
        self.assertEqual(self.mgr.poll_interval_s, 15)
        self.run_for(15)
        self.assertTrue(self.mgr.poll_due())
        ev = self.mgr.record_verdict(False, "youtube")
        self.assertEqual(self.kinds(ev), [K.NUDGE])  # strike 2
        self.assertEqual(ev[0].message, "youtube")
        self.assertEqual(self.mgr.nudge_count, 1)
        self.assertEqual(self.mgr.poll_interval_s, 15)
        self.mgr.record_verdict(True)
        self.assertEqual(self.mgr.strikes, 0)
        self.assertEqual(self.mgr.poll_interval_s, 25)  # streak restarted

    def test_on_task_between_offtask_resets_strikes(self):
        self.mgr.start("x", 30)
        self.assertEqual(self.mgr.record_verdict(False), [])
        self.assertEqual(self.mgr.record_verdict(True), [])
        self.assertEqual(self.mgr.record_verdict(False), [])
        self.assertEqual(self.mgr.nudge_count, 0)

    def test_every_two_consecutive_offtask_checks_nudge(self):
        self.mgr.start("x", 30)
        for n in range(1, 4):
            self.run_for(15)
            self.assertEqual(self.mgr.record_verdict(False), [])          # strike 1 of a fresh run
            self.run_for(15)
            self.assertEqual(self.kinds(self.mgr.record_verdict(False)), [K.NUDGE])   # strike 2
            self.assertEqual(self.mgr.nudge_count, n)

    def test_on_task_between_nudges_restarts_the_two_strikes(self):
        self.mgr.start("x", 30)
        self.mgr.record_verdict(False)
        self.mgr.record_verdict(False)                        # nudge 1
        self.assertEqual(self.mgr.record_verdict(False), [])  # strike 1
        self.assertEqual(self.mgr.record_verdict(True), [])   # back on task
        self.assertEqual(self.mgr.record_verdict(False), [])  # strike 1 again, not 2
        self.assertEqual(self.kinds(self.mgr.record_verdict(False)), [K.NUDGE])

    def test_default_has_no_nudge_cooldown(self):
        self.assertEqual(SessionConfig().nudge_cooldown_s, 0.0)

    def test_custom_strike_count(self):
        self.make(SessionConfig(strikes_to_nudge=3))
        self.mgr.start("x", 30)
        self.assertEqual(self.mgr.record_verdict(False), [])
        self.assertEqual(self.mgr.record_verdict(False), [])
        self.assertEqual(self.kinds(self.mgr.record_verdict(False)), [K.NUDGE])

    def test_verdicts_ignored_outside_focus(self):
        self.to_break()
        self.assertEqual(self.mgr.record_verdict(False), [])
        self.assertEqual(self.mgr.strikes, 0)
        self.run_for(10 * 60)  # now GRACE_PERIOD
        self.assertIs(self.mgr.state, State.GRACE_PERIOD)
        self.mgr.record_verdict(False)
        self.assertEqual(self.mgr.strikes, 0)

    def test_break_clears_strikes_and_backoff(self):
        self.mgr.start("x", 90)
        self.mgr.record_verdict(False)
        self.run_for(45 * 60)
        self.assertEqual(self.mgr.strikes, 0)
        self.run_for(10 * 60 + 30)
        self.assertEqual(self.mgr.poll_interval_s, 25)


class TestPause(Base):
    def test_pause_freezes_time_and_resume_restores(self):
        self.mgr.start("x", 30)
        self.run_for(10)
        self.assertEqual(self.kinds(self.mgr.pause()), [K.PAUSED])
        self.assertIs(self.mgr.state, State.PAUSED)
        self.assertFalse(self.mgr.should_capture)
        self.run_for(600)
        self.assertEqual(self.mgr.focus_elapsed_s, 10)
        self.mgr.record_verdict(False)
        self.assertEqual(self.mgr.strikes, 0)
        self.assertEqual(self.kinds(self.mgr.resume()), [K.RESUMED])
        self.assertIs(self.mgr.state, State.FOCUS)
        self.run_for(5)
        self.assertEqual(self.mgr.focus_elapsed_s, 15)

    def test_pause_during_break_preserves_remaining(self):
        self.mgr.start("x", 90)
        self.run_for(45 * 60 + 60)
        self.mgr.pause()
        self.run_for(1000)
        self.mgr.resume()
        self.assertIs(self.mgr.state, State.FREE_ROAM_BREAK)
        self.assertEqual(self.mgr.break_remaining_s, 540)
        self.assertEqual(self.unloads, [1])  # not re-triggered

    def test_pause_resume_noops(self):
        self.assertEqual(self.mgr.pause(), [])
        self.assertEqual(self.mgr.resume(), [])
        self.assertIs(self.mgr.state, State.IDLE)
        self.mgr.start("x", 30)
        self.assertEqual(self.mgr.resume(), [])

    def test_stop_while_paused(self):
        self.mgr.start("x", 30)
        self.mgr.pause()
        self.assertEqual(self.kinds(self.mgr.stop()), [K.SESSION_STOPPED])
        self.assertIs(self.mgr.state, State.IDLE)


if __name__ == "__main__":
    unittest.main()
