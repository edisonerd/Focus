"""Unit tests for app.py. rumps is replaced by a tiny fake; workers run inline or
under manual control, time is a fake clock, Ollama/screen are fakes. No GUI, no network."""
import ast
import os
import shutil
import sys
import tempfile
import types
import unittest
from unittest import mock

import model_setup
import vision_engine
from model_setup import SetupCode, SetupResult
from session_manager import State

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ----------------------------------------------------------------- fake rumps
def _make_fake_rumps():
    fake = types.ModuleType("rumps")

    class MenuItem:
        def __init__(self, title, callback=None, key=None):
            self.title, self.callback, self.items = title, callback, []

        def set_callback(self, callback, key=None):
            self.callback = callback

        def add(self, item):
            self.items.append(item)

    class App:
        def __init__(self, name, title=None, icon=None, template=None, menu=None, quit_button="Quit"):
            self.name, self.title, self.menu = name, title, []

    class Timer:
        def __init__(self, callback, interval):
            self.callback, self.interval, self.running = callback, interval, False

        def start(self):
            self.running = True

        def stop(self):
            self.running = False

    fake.MenuItem, fake.App, fake.Timer = MenuItem, App, Timer
    fake.separator = object()
    fake.notification = lambda *a, **k: None
    fake.quit_application = lambda *a, **k: None
    fake.alert = lambda *a, **k: 1
    return fake


_orig_rumps = sys.modules.get("rumps")
sys.modules["rumps"] = _make_fake_rumps()
try:
    import app as APP
finally:
    if _orig_rumps is None:
        del sys.modules["rumps"]
    else:
        sys.modules["rumps"] = _orig_rumps


# ---------------------------------------------------------------------- fakes
class FakeClock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class InlineWorker:
    def __init__(self):
        self.shutdowns = 0

    def submit(self, fn):
        fn()

    def shutdown(self, timeout=0):
        self.shutdowns += 1


class ManualWorker(InlineWorker):
    def __init__(self):
        super().__init__()
        self.pending = []

    def submit(self, fn):
        self.pending.append(fn)

    def run_pending(self):
        while self.pending:
            self.pending.pop(0)()


def V(on_task, reason=""):
    return vision_engine.Verdict(on_task, reason)


class FakeEngine:
    def __init__(self, script, clock, log):
        self.script, self.clock, self.log = script, clock, log
        self.check_times, self.suspend_calls = [], 0

    def check(self, goal):
        self.log.append("check")
        self.check_times.append(self.clock.t)
        item = self.script.pop(0) if self.script else V(True)
        if isinstance(item, Exception):
            raise item
        return item

    def suspend(self):
        self.log.append("suspend")
        self.suspend_calls += 1


class FakeSetup:
    def __init__(self, reachable=True, installed=True, result=None):
        self.reachable, self.installed = reachable, installed
        self.result = result or SetupResult(SetupCode.INSTALLED, "qwen3.5:2b-q4_K_M is ready.", "qwen3.5:2b-q4_K_M")
        self.preflights, self.pulls, self.progress_cb, self.cancel_fn = 0, 0, None, None
        self.raise_on_pull = None

    def preflight(self):
        self.preflights += 1
        disk = model_setup.DiskCheck(True, 10 ** 11, 4_400_000_000, "/x")
        return model_setup.Preflight(self.reachable, self.installed, disk)

    def ensure_model(self, progress_cb=None, cancel_fn=None, max_retries=2):
        self.pulls += 1
        self.progress_cb, self.cancel_fn = progress_cb, cancel_fn
        if self.raise_on_pull:
            raise self.raise_on_pull
        if cancel_fn and cancel_fn():
            return SetupResult(SetupCode.CANCELLED, "Download cancelled.", "qwen3.5:2b-q4_K_M")
        return self.result


class FakeRuntime:
    def __init__(self, resolve=None, install=None):
        RC = model_setup.RuntimeCode
        self.resolve_result = resolve or model_setup.RuntimeResult(RC.READY_EXTERNAL, "", model_setup.OLLAMA_URL)
        self.install_result = install or model_setup.RuntimeResult(RC.READY_MANAGED, "", MANAGED_URL)
        self.resolves = self.installs = self.stops = 0

    def resolve(self):
        self.resolves += 1
        return self.resolve_result

    def install(self, progress_cb=None, cancel_fn=None):
        self.installs += 1
        if progress_cb:
            progress_cb(model_setup.PullProgress(model_setup.RUNTIME_STATUS, 10, 100, 10.0))
        return self.install_result

    def stop(self):
        self.stops += 1


MANAGED_URL = "http://127.0.0.1:11435"


def rt_result(code, message="", url=""):
    return model_setup.RuntimeResult(model_setup.RuntimeCode[code], message, url)


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.addCleanup(vision_engine.set_base_url, vision_engine.OLLAMA_URL)

    def make(self, setup=None, infer=None, setup_worker=None, script=None, goal="write report",
             confirm=True, minutes=None, **app_kw):
        self.clock = FakeClock()
        self.notes, self.engines, self.log = [], [], []
        self.sounds, self.overlays, self.hides = 0, [], 0
        self.icons, self.overlay_close = [], None
        self.script = script if script is not None else []
        self.goal, self.goal_calls, self.minutes = goal, 0, minutes
        self.setup = setup or FakeSetup()
        self.runtime = app_kw.pop("runtime", None) or FakeRuntime()
        self.infer = infer or InlineWorker()
        self.setup_worker = setup_worker or InlineWorker()

        def engine_factory(model):
            e = FakeEngine(self.script, self.clock, self.log)
            e.model = model
            self.engines.append(e)
            return e

        def ask_goal(default):
            self.goal_calls += 1
            return self.goal

        def play_sound():
            self.sounds += 1

        def hide_overlay():
            self.hides += 1

        def show_overlay(goal, reason, on_dismiss=None):
            self.overlays.append((goal, reason))
            self.overlay_close = on_dismiss

        self.cfg_path = os.path.join(self.tmp, "config.json")
        self.app = APP.FocusApp(
            clock=self.clock, engine_factory=engine_factory, setup_factory=lambda m: self.setup,
            runtime=self.runtime,
            notify=lambda title, message, subtitle="", sound=False: self.notes.append((title, message, sound)),
            ask_goal=ask_goal, ask_minutes=lambda: self.minutes, confirm=lambda t, m: confirm,
            play_sound=play_sound, show_overlay=show_overlay, hide_overlay=hide_overlay,
            set_icon=self.icons.append,
            infer_worker=self.infer, setup_worker=self.setup_worker, config_path=self.cfg_path,
            auto_start_timer=False, **app_kw)
        return self.app

    def tick(self, seconds=1.0, step=1.0):
        for _ in range(int(round(seconds / step))):
            self.clock.t += step
            self.app._tick()

    def titles(self):
        return [n[0] for n in self.notes]

    def tick_until(self, pred, limit=300):
        for _ in range(limit):
            if pred():
                return
            self.tick(1)
        self.fail("condition not reached")


# ---------------------------------------------------------------------- tests
class TestBasics(unittest.TestCase):
    def test_fmt_clock(self):
        self.assertEqual(APP.fmt_clock(0), "0:00")
        self.assertEqual(APP.fmt_clock(65), "1:05")
        self.assertEqual(APP.fmt_clock(3725), "1:02:05")
        self.assertEqual(APP.fmt_clock(-5), "0:00")

    def test_imports_stay_thin(self):
        with open(os.path.join(ROOT, "app.py"), encoding="utf-8") as f:
            tree = ast.parse(f.read())
        mods = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                mods.update(a.name.split(".")[0] for a in n.names)
            elif isinstance(n, ast.ImportFrom):
                mods.add((n.module or "").split(".")[0])
        self.assertFalse(mods & {"mss", "imagehash", "requests"})   # capture lives in vision_engine

    def test_notify_uses_rumps_then_falls_back_to_osascript(self):
        with mock.patch.object(APP.rumps, "notification") as rn, mock.patch.object(APP.subprocess, "run") as run:
            APP.notify_user("Focus", "hello")
            rn.assert_called_once()
            run.assert_not_called()
        with mock.patch.object(APP.rumps, "notification", side_effect=RuntimeError("no Info.plist")), \
                mock.patch.object(APP.subprocess, "run") as run:
            APP.notify_user('Say "hi"', 'a "quoted"\nmessage', subtitle="sub")
            args = run.call_args[0][0]
            self.assertEqual(args[:2], ["osascript", "-e"])
            self.assertIn('\\"hi\\"', args[2])
            self.assertNotIn("\n", args[2])
            self.assertIn('subtitle "sub"', args[2])


class TestStartup(Base):
    def test_initial_state(self):
        app = self.make()
        self.tick()
        self.assertEqual(app.title, "◎")
        self.assertEqual(app._status_item.title, "Status: Idle")
        for item in (app._pause_item, app._break_item, app._stop_item):
            self.assertIsNone(item.callback)
        self.assertEqual(self.setup.preflights, 1)
        self.assertTrue(app._model_ready)
        self.assertEqual(self.notes, [])
        self.assertEqual(app.model, "qwen3.5:2b-q4_K_M")
        self.assertIsNone(app.mgr._unload_fn)            # unload is event-driven only

    def test_missing_model_prompt_is_a_notification_not_a_modal(self):
        app = self.make(setup=FakeSetup(installed=False))
        self.tick()
        self.assertEqual(self.titles(), ["Focus needs a vision model"])
        self.assertIn("qwen3.5:2b-q4_K_M", self.notes[0][1])
        self.assertIn("2.7 GB", self.notes[0][1])
        self.assertTrue(app._setup_item.title.startswith("⚠"))
        self.assertIs(app._model_ready, False)
        self.tick(3)
        self.assertEqual(len(self.notes), 1)               # not repeated

    def test_cannot_start_session_without_model(self):
        app = self.make(setup=FakeSetup(installed=False))
        self.tick()
        app._start_flow(25)
        self.assertIs(app.mgr.state, State.IDLE)
        self.assertEqual(self.goal_calls, 0)
        self.assertEqual(len(self.notes), 2)               # explicit try re-shows the prompt

    def test_ollama_down_notice_but_session_still_allowed(self):
        app = self.make(setup=FakeSetup(reachable=False))
        self.tick()
        self.assertEqual(self.titles(), ["Ollama isn't running"])
        self.assertIsNone(app._model_ready)
        app._start_flow(25)
        self.assertIs(app.mgr.state, State.FOCUS)
        self.assertEqual(self.setup.preflights, 2)         # re-checks on session start


class TestOnboarding(Base):
    def onboard(self, access=True, **kw):
        self.calls = []
        return self.make(run_onboarding=True,
                         screen_access=lambda: self.calls.append("access") or access,
                         prompt_screen_access=lambda: self.calls.append("prompt"),
                         probe_automation=lambda: self.calls.append("probe"), **kw)

    def test_permission_granted_no_prompt_and_probe_runs_once(self):
        self.onboard(access=True)
        self.tick(3)
        self.assertEqual(self.calls, ["access", "probe"])

    def test_permission_missing_prompts_once_before_probe(self):
        self.onboard(access=False)
        self.tick(3)
        self.assertEqual(self.calls, ["access", "prompt", "probe"])

    def test_failing_permission_check_does_not_break_tick(self):
        app = self.onboard()
        app._screen_access = mock.Mock(side_effect=RuntimeError("boom"))
        self.tick()
        self.assertEqual(self.calls, ["probe"])

    def test_missing_model_offers_download_immediately(self):
        app = self.onboard(setup=FakeSetup(installed=False))
        self.tick()
        self.assertEqual(self.setup.pulls, 1)                # confirm=True -> ensure_model started at launch
        self.assertTrue(app._model_ready)
        self.assertNotIn("Focus needs a vision model", self.titles())

    def test_declined_offer_keeps_notice_off_and_menu_warning(self):
        app = self.onboard(setup=FakeSetup(installed=False), confirm=False)
        self.tick(3)
        self.assertEqual(self.setup.pulls, 0)
        self.assertTrue(app._setup_item.title.startswith("\u26a0"))

    def test_offer_waits_for_first_tick_and_shows_menu_bar_progress(self):
        app = self.onboard(setup=FakeSetup(installed=False), setup_worker=ManualWorker())
        self.setup_worker.run_pending()                      # launch preflight
        self.tick()                                          # onboarding + offer; download queued
        self.assertTrue(app._setup_running)
        app._on_progress(model_setup.PullProgress("pulling 1a2b", 420, 1000, 42.0))
        app._refresh_ui()
        self.assertEqual(app.title, "\u2b07 42%")

    def test_model_installed_or_ollama_down_does_not_offer(self):
        self.onboard(setup=FakeSetup(installed=True))
        self.tick()
        self.assertEqual(self.setup.pulls, 0)
        self.onboard(setup=FakeSetup(reachable=False, installed=False))
        self.tick()
        self.assertEqual(self.setup.pulls, 0)
        self.assertEqual(self.titles(), ["Ollama isn't running"])

    def test_off_by_default(self):
        app = self.make(setup=FakeSetup(installed=False))
        self.tick()
        self.assertEqual(self.setup.pulls, 0)
        self.assertFalse(app._onboard_pending)

    def test_check_screen_access_uses_preflight_then_request(self):
        cg = mock.Mock()
        cg.CGPreflightScreenCaptureAccess.return_value = False
        cg.CGRequestScreenCaptureAccess.return_value = False
        with mock.patch.object(APP.ctypes, "CDLL", return_value=cg):
            self.assertFalse(APP.check_screen_access())
        cg.CGRequestScreenCaptureAccess.assert_called_once()
        cg.CGPreflightScreenCaptureAccess.return_value = True
        cg.CGRequestScreenCaptureAccess.reset_mock()
        with mock.patch.object(APP.ctypes, "CDLL", return_value=cg):
            self.assertTrue(APP.check_screen_access())
        cg.CGRequestScreenCaptureAccess.assert_not_called()
        with mock.patch.object(APP.ctypes, "CDLL", side_effect=OSError):
            self.assertTrue(APP.check_screen_access())       # API unavailable: don't nag

    def test_default_prompt_opens_privacy_screencapture(self):
        with mock.patch.object(APP.rumps, "alert", return_value=1), mock.patch.object(APP.subprocess, "run") as run:
            APP._default_prompt_screen_access()
        self.assertEqual(run.call_args[0][0], ["open", APP.SCREEN_SETTINGS_URL])
        self.assertIn("Privacy_ScreenCapture", APP.SCREEN_SETTINGS_URL)
        with mock.patch.object(APP.rumps, "alert", return_value=0), mock.patch.object(APP.subprocess, "run") as run:
            APP._default_prompt_screen_access()
        run.assert_not_called()

    def test_default_probe_runs_osascript_volume_and_swallows_errors(self):
        with mock.patch.object(APP, "_osascript", return_value="50") as osa:
            APP._default_probe_automation()
        self.assertIn("volume", osa.call_args[0][0])
        with mock.patch.object(APP, "_osascript", side_effect=OSError):
            APP._default_probe_automation()


class TestSession(Base):
    def test_start_stop_and_prefs(self):
        app = self.make()
        app._start_flow(30)
        self.assertIs(app.mgr.state, State.FOCUS)
        self.assertEqual(app.title, "● 30:00")
        self.assertIn("write report", app._status_item.title)
        self.assertEqual(self.engines[0].model, "qwen3.5:2b-q4_K_M")
        cfg = model_setup.load_config(self.cfg_path)
        self.assertEqual((cfg["last_goal"], cfg["last_minutes"]), ("write report", 30))
        self.assertIsNotNone(app._stop_item.callback)
        app._on_stop()
        self.assertIs(app.mgr.state, State.IDLE)
        self.assertEqual(self.engines[0].suspend_calls, 1)
        self.assertIsNone(app._stop_item.callback)

    def test_goal_cancel_and_double_start(self):
        app = self.make(goal=None)
        app._start_flow(25)
        self.assertIs(app.mgr.state, State.IDLE)
        self.assertEqual(self.engines, [])
        self.goal = "x"
        app._start_flow(25)
        app._start_flow(25)
        self.assertIn("A session is already running.", [n[1] for n in self.notes])

    def test_custom_minutes(self):
        app = self.make(minutes=50)
        app._on_start_custom()
        self.assertIs(app.mgr.state, State.FOCUS)
        self.assertFalse(app.mgr.break_planned)
        app._on_stop()
        self.minutes = None
        app._on_start_custom()
        self.assertIs(app.mgr.state, State.IDLE)

    def test_two_strike_nudge_through_the_tick_loop(self):
        app = self.make(script=[V(False, "youtube"), V(False, "youtube")])
        app._start_flow(30)
        self.tick(26)                                       # first poll at 25 s, verdict drained next tick
        self.assertEqual(len(self.engines[0].check_times), 1)
        self.assertEqual(app.mgr.strikes, 1)
        self.assertEqual(app._check_item.title, "Last check: off task (strike 1)")
        self.assertEqual(self.notes, [])                    # strike 1: no nudge
        self.tick(17)                                       # tightened to 15 s
        self.assertEqual(len(self.engines[0].check_times), 2)
        nudges = [n for n in self.notes if n[0].startswith("Back to:")]
        self.assertEqual(nudges, [])                        # no notification: bell + sound instead
        self.assertEqual(self.sounds, 1)
        self.assertEqual(self.overlays, [])
        self.assertIsNotNone(self.icons[-1])                # bell icon on the menu bar
        self.tick(20)
        self.assertEqual(app._check_item.title.startswith("Last check: on task"), True)
        self.assertTrue(app.title.startswith("●"))         # on-task resets the bell
        self.assertIsNone(self.icons[-1])
        self.assertGreaterEqual(self.hides, 1)

    def test_nudge_trigger_is_logged_after_second_strike_only(self):
        app = self.make(script=[V(False, "chess game"), V(False, "chess game")])
        app._start_flow(30)
        with self.assertLogs("focus.app", level="INFO") as cm:
            self.tick(26)
            self.assertFalse([l for l in cm.output if "nudge fired" in l])   # strike 1: logged verdict only
            self.tick(17)
        fired = [l for l in cm.output if "nudge fired" in l]
        self.assertEqual(len(fired), 1)
        self.assertIn("chess game", fired[0])
        self.assertIn("write report", fired[0])
        self.assertEqual(len([l for l in cm.output if "verdict: on_task=False" in l]), 2)

    def test_single_inflight_check_does_not_pile_up(self):
        app = self.make(infer=ManualWorker())
        app._start_flow(30)
        self.tick(120)
        self.assertEqual(len(self.infer.pending), 1)        # poll_due stays true, only one job queued
        self.infer.run_pending()
        self.tick(1)
        self.assertFalse(app._check_inflight)

    def test_failed_checks_back_off_then_notify(self):
        err = RuntimeError("connection refused")
        app = self.make(script=[err, err, err, err])
        app._start_flow(30)
        with self.assertLogs("focus.app", level="WARNING"):
            for _ in range(200):
                self.tick(1)
                if "Focus can't check your screen" in self.titles():
                    break
        self.assertIn("Focus can't check your screen", self.titles())
        times = self.engines[0].check_times
        self.assertEqual(len(times), 3)
        self.assertTrue(all(b - a >= APP.CHECK_ERROR_HOLD_S for a, b in zip(times, times[1:])))
        self.assertEqual(app.mgr.strikes, 0)                # errors are not strikes

    def test_model_not_found_error_prompts_for_download(self):
        app = self.make(script=[RuntimeError("HTTP Error 404: Not Found")])
        app._start_flow(30)
        with self.assertLogs("focus.app", level="WARNING"):
            self.tick(27)
        self.assertIs(app._model_ready, False)
        self.assertEqual(self.titles(), ["Focus needs a vision model"])

    def test_pause_resume_and_menu_state(self):
        app = self.make()
        app._start_flow(90)
        app._on_pause_toggle()
        self.assertIs(app.mgr.state, State.PAUSED)
        self.assertEqual((app.title, app._pause_item.title), ("⏸", "Resume"))
        self.assertEqual(self.engines[0].suspend_calls, 1)      # pause unloads the model
        self.tick(100)
        self.assertEqual(app.mgr.focus_elapsed_s, 0)
        app._on_pause_toggle()
        self.assertIs(app.mgr.state, State.FOCUS)
        self.assertEqual(app._pause_item.title, "Pause")


class TestNudgeEscalation(Base):
    def setUp(self):
        super().setUp()
        self.off = lambda: V(False, "youtube")

    def first_nudge(self, script):
        app = self.make(script=script)
        app._start_flow(30)
        self.tick_until(lambda: app._nudges == 1)
        return app

    def test_first_nudge_rings_red_bell_with_sound_then_settles(self):
        app = self.first_nudge([self.off(), self.off()])
        self.assertEqual((self.sounds, self.overlays, self.notes), (1, [], []))
        frames = app._bell_frames
        self.assertEqual(len(frames), len(APP.BELL_SWINGS))
        self.assertIn(self.icons[-1], frames)
        self.assertNotIn("●", app.title)                     # bell icon replaces the dot
        shown = []
        for _ in range(12):                                  # inside the ring window
            self.clock.t += APP.RING_STEP_S
            app._ring()
            shown.append(self.icons[-1])
        self.assertGreater(len(set(shown)), 3)               # animated: several distinct frames
        self.clock.t += APP.BELL_RING_S
        app._ring()
        self.assertIs(self.icons[-1], frames[0])             # settles on the upright bell
        n = len(self.icons)
        app._ring()
        self.assertEqual(len(self.icons), n)                 # and stops redrawing

    def test_second_nudge_shows_overlay_with_goal_and_reason(self):
        app = self.first_nudge([self.off()] * 16)           # long script: 2 fresh strikes per nudge
        self.tick_until(lambda: app._nudges == 2)
        self.assertEqual(self.overlays, [("write report", "youtube")])
        self.assertEqual(self.sounds, 1)                     # sound only on the 1st nudge
        self.assertEqual(self.notes, [])
        self.assertTrue(app._overlay_open)
        checks = len(self.engines[0].check_times)
        self.tick(90)
        self.assertEqual(len(self.engines[0].check_times), checks)   # no screen checks while it is up
        self.overlay_close()                                 # button / Return / Esc
        self.assertFalse(app._overlay_open)
        self.tick(30)
        self.assertGreater(len(self.engines[0].check_times), checks)

    def test_overlay_failure_falls_back_to_a_notification(self):
        app = self.first_nudge([self.off()] * 16)

        def boom(*_a):
            raise RuntimeError("no window server")
        app._show_overlay = boom
        with self.assertLogs("focus.app", level="ERROR"):
            self.tick_until(lambda: app._nudges == 2)
        self.assertIn(("Back to: write report", "youtube", True), self.notes)
        self.assertFalse(app._overlay_open)

    def test_one_strike_after_returning_on_task_does_not_nudge(self):
        app = self.first_nudge([self.off(), self.off(), V(True), self.off()])
        self.tick_until(lambda: len(self.engines[0].check_times) >= 4)
        self.tick(2)
        self.assertEqual((app.mgr.nudge_count, app._nudges), (1, 0))
        self.assertEqual((self.sounds, self.overlays), (1, []))

    def test_bell_frames_are_in_memory_pngs_without_clipping(self):
        import io
        from PIL import Image
        frames = APP.make_bell_frames()
        self.assertEqual(len(frames), len(APP.BELL_SWINGS))
        self.assertGreater(len(set(frames)), 5)
        for f in frames:
            self.assertEqual(f[:8], b"\x89PNG\r\n\x1a\n")
            im = Image.open(io.BytesIO(f)).convert("RGBA")
            self.assertEqual(im.size, (APP.BELL_ICON_PX,) * 2)
            a, (w, h) = im.getchannel("A"), im.size
            edge = [a.getpixel((x, y)) for x in (0, w - 1) for y in range(h)]
            edge += [a.getpixel((x, y)) for y in (0, h - 1) for x in range(w)]
            self.assertEqual(max(edge), 0)                   # not clipped by the canvas
        im = Image.open(io.BytesIO(frames[0])).convert("RGBA")   # upright frame
        for xy in ((22, 24), (22, 5), (22, 38)):                            # body, top knob, bottom clapper
            r, g, b, alpha = im.getpixel(xy)
            self.assertTrue(r > 200 and g < 100 and b < 100 and alpha > 200, xy)
        self.assertEqual(im.getpixel((4, 22))[3], 0)                       # no circle or ring around it

    def test_on_task_resets_so_next_nudge_is_a_bell_again(self):
        app = self.first_nudge([self.off(), self.off(), V(True)] + [self.off()] * 16)
        self.tick_until(lambda: app._nudges == 0)
        self.assertTrue(app.title.startswith("●"))
        self.assertIsNone(self.icons[-1])
        self.tick_until(lambda: app._nudges == 1)
        self.assertEqual((self.sounds, self.overlays), (2, []))

    def test_stop_pause_and_break_reset(self):
        for how in ("stop", "pause", "break"):
            with self.subTest(how):
                app = self.first_nudge([self.off(), self.off()])
                hides = self.hides
                if how == "stop":
                    app._on_stop()
                elif how == "pause":
                    app._on_pause_toggle()
                else:
                    app._handle([types.SimpleNamespace(kind=APP.K.BREAK_STARTED)])
                    app._refresh_ui()
                self.assertEqual(app._nudges, 0)
                self.assertIsNone(app._bell_at)
                self.assertGreater(self.hides, hides)
                self.assertIsNone(self.icons[-1])

    def test_default_sound_ducks_volume_plays_chime_then_restores(self):
        calls = []

        def run(cmd, **_kw):
            calls.append(cmd)
            return types.SimpleNamespace(stdout="50\n" if "get volume settings" in cmd[-1] else "")

        with mock.patch.object(APP.subprocess, "run", side_effect=run):
            APP._default_play_sound().join(5)
        self.assertEqual(calls[1][-1], "set volume output volume 25")          # ducked to 50 %
        self.assertEqual(calls[2][0], "afplay")
        self.assertEqual(calls[2][-1], APP.NUDGE_SOUND)
        self.assertEqual(calls[3][-1], "set volume output volume 50")          # original restored
        self.assertEqual(len(calls), 4)

    def test_default_sound_restores_volume_even_if_afplay_fails(self):
        calls = []

        def run(cmd, **_kw):
            calls.append(cmd)
            if cmd[0] == "afplay":
                raise OSError("no afplay")
            return types.SimpleNamespace(stdout="40" if "get volume settings" in cmd[-1] else "")

        with mock.patch.object(APP.subprocess, "run", side_effect=run):
            APP._default_play_sound().join(5)
        self.assertEqual(calls[-1][-1], "set volume output volume 40")

    def test_default_sound_does_not_duck_an_already_quiet_volume(self):
        calls = []

        def run(cmd, **_kw):
            calls.append(cmd)
            return types.SimpleNamespace(stdout="6" if "get volume settings" in cmd[-1] else "")

        with mock.patch.object(APP.subprocess, "run", side_effect=run):
            APP._default_play_sound().join(5)
        self.assertEqual([c[0] for c in calls], ["osascript", "afplay"])        # volume left at 6

    def test_default_sound_still_plays_when_volume_is_unreadable(self):
        calls = []

        def run(cmd, **_kw):
            calls.append(cmd)
            return types.SimpleNamespace(stdout="missing value")

        with mock.patch.object(APP.subprocess, "run", side_effect=run):
            APP._default_play_sound().join(5)
        self.assertEqual([c[0] for c in calls], ["osascript", "afplay"])        # no volume writes


class TestBreak(Base):
    def test_full_90_min_session_unloads_once_per_break(self):
        app = self.make()
        app._start_flow(90)
        suspend_at_break, checks_in_break, seen = None, [], set()
        for _ in range(3000):
            self.tick(5, step=5)
            st = app.mgr.state
            seen.add(st)
            if st is State.FREE_ROAM_BREAK:
                checks_in_break.append(len(self.engines[0].check_times))
                if suspend_at_break is None:
                    suspend_at_break = self.engines[0].suspend_calls
                self.assertEqual(self.engines[0].suspend_calls, 1)   # never again during the break
                self.assertTrue(app.title.startswith("☕"))
                self.assertIsNotNone(app._break_item.callback)
            if st is State.IDLE:
                break
        self.assertEqual(suspend_at_break, 1)
        self.assertEqual(len(set(checks_in_break)), 1)               # no capture/inference during break
        self.assertTrue({State.FOCUS, State.FREE_ROAM_BREAK, State.GRACE_PERIOD} <= seen)
        self.assertEqual(self.engines[0].suspend_calls, 2)           # 1 for break + 1 at session end
        for expected in ("Break time", "Break ends in 2 minutes", "Back to focus", "Session complete"):
            self.assertIn(expected, self.titles())
        self.assertIsNone(app._break_item.callback)

    def test_unload_is_serialized_after_inflight_check_and_stale_verdict_dropped(self):
        app = self.make(infer=ManualWorker(), script=[V(False, "late")])
        app._start_flow(90)
        self.tick(2700, step=5)                                      # reach break; check job still pending
        self.assertIs(app.mgr.state, State.FREE_ROAM_BREAK)
        self.assertEqual(len(self.infer.pending), 2)                 # [check, unload]
        self.infer.run_pending()
        self.assertEqual(self.log, ["check", "suspend"])             # unload runs AFTER the check
        self.tick(1)
        self.assertEqual(app.mgr.strikes, 0)                         # stale off-task verdict ignored
        self.assertEqual(app._check_item.title, "Last check: –")
        self.assertFalse(app._check_inflight)

    def test_end_break_early_goes_to_grace(self):
        app = self.make()
        app._start_flow(90)
        self.tick(2700, step=5)
        self.assertIs(app.mgr.state, State.FREE_ROAM_BREAK)
        app._on_end_break()
        self.assertIs(app.mgr.state, State.GRACE_PERIOD)
        self.assertIn("Back to focus", self.titles())
        self.assertIsNone(app._break_item.callback)
        self.assertEqual(self.engines[0].suspend_calls, 1)


class TestModelSetupFlow(Base):
    def test_download_progress_then_success(self):
        app = self.make(setup=FakeSetup(installed=False), setup_worker=ManualWorker())
        self.setup_worker.run_pending()                              # startup preflight
        self.tick()
        self.assertIs(app._model_ready, False)
        pulls_before = self.setup.pulls
        app._on_setup()
        self.assertTrue(app._setup_running)
        self.assertEqual(self.setup.pulls, pulls_before)             # queued, not run on UI thread
        self.assertIn("Preparing", app._setup_item.title)
        app._on_progress(model_setup.PullProgress("pulling 1a2b", 420, 1000, 42.0))
        app._refresh_ui()
        self.assertEqual(app.title, "⬇ 42%")
        self.assertEqual(app._setup_item.title, "Downloading model… 42% (click to cancel)")
        self.setup_worker.run_pending()
        self.assertEqual(self.setup.pulls, 1)
        self.assertEqual(self.setup.progress_cb, app._on_progress)
        self.tick()
        self.assertFalse(app._setup_running)
        self.assertTrue(app._model_ready)
        self.assertIn("Model ready", self.titles())
        self.assertEqual((app.title, app._setup_item.title), ("◎", "Set Up / Download Model…"))

    def test_confirm_declined_does_nothing(self):
        app = self.make(setup=FakeSetup(installed=False), confirm=False)
        app._on_setup()
        self.assertFalse(app._setup_running)
        self.assertEqual(self.setup.pulls, 0)

    def test_cancel_during_download(self):
        app = self.make(setup=FakeSetup(installed=False), setup_worker=ManualWorker())
        self.setup_worker.run_pending()
        app._on_setup()
        app._on_setup()                                              # second click = cancel
        self.assertTrue(app._setup_cancel.is_set())
        self.setup_worker.run_pending()
        self.tick()
        self.assertIn("Download cancelled", self.titles())
        self.assertFalse(app._setup_running)
        self.assertIs(app._model_ready, False)

    def test_failure_is_reported_without_crashing(self):
        bad = SetupResult(SetupCode.INSUFFICIENT_DISK, "Not enough disk space.", "qwen3.5:2b-q4_K_M")
        app = self.make(setup=FakeSetup(installed=False, result=bad))
        self.tick()
        app._on_setup()
        self.tick()
        self.assertIn(("Model setup failed", "Not enough disk space.", False), self.notes)
        self.assertIs(app._model_ready, False)

    def test_worker_exception_is_contained(self):
        s = FakeSetup(installed=False)
        s.raise_on_pull = RuntimeError("boom")
        app = self.make(setup=s)
        self.tick()
        app._on_setup()
        self.tick()
        self.assertFalse(app._setup_running)
        self.assertTrue(any(n[0] == "Model setup failed" and "boom" in n[1] for n in self.notes))


class TestShutdown(Base):
    def test_quit_stops_session_unloads_and_stops_workers(self):
        app = self.make()
        app._start_flow(30)
        with mock.patch.object(APP.rumps, "quit_application") as quit_app:
            app._on_quit()
            quit_app.assert_called_once()
        self.assertIs(app.mgr.state, State.IDLE)
        self.assertEqual(self.engines[0].suspend_calls, 1)
        self.assertEqual(self.infer.shutdowns, 1)
        self.assertFalse(app._tick_timer.running)


class TestZeroSetupRuntime(Base):
    def onboard(self, runtime, confirm=True, **kw):
        self.prompts = []
        app = self.make(runtime=runtime, run_onboarding=True, screen_access=lambda: True,
                        prompt_screen_access=lambda: None, probe_automation=lambda: None, **kw)
        app._confirm = lambda title, msg: self.prompts.append((title, msg)) or confirm
        return app

    def test_existing_server_on_11434_is_reused(self):
        rt = FakeRuntime()
        app = self.make(runtime=rt)
        self.tick()
        self.assertEqual((rt.resolves, rt.installs), (1, 0))
        self.assertEqual(vision_engine.OLLAMA_URL, "http://127.0.0.1:11434")
        self.assertTrue(app._model_ready)
        self.assertEqual(self.notes, [])

    def test_managed_server_url_reaches_vision_engine(self):
        self.make(runtime=FakeRuntime(resolve=rt_result("READY_MANAGED", "", MANAGED_URL)))
        self.tick()
        self.assertEqual(vision_engine.OLLAMA_URL, MANAGED_URL)
        self.assertEqual(self.setup.preflights, 1)

    def test_missing_runtime_install_chains_into_model_download(self):
        rt = FakeRuntime(resolve=rt_result("MISSING"))
        app = self.onboard(rt, setup=FakeSetup(installed=False))
        seen = []
        app._setup_factory = lambda m: seen.append(rt.installs) or self.setup
        self.tick()
        self.assertEqual(len(self.prompts), 1)                       # one prompt covers runtime + model
        self.assertIn("50–80 MB", self.prompts[0][1])
        self.assertEqual((rt.installs, self.setup.pulls), (1, 1))
        self.assertEqual(seen, [1])                                  # setup built after the install
        self.assertEqual(vision_engine.OLLAMA_URL, MANAGED_URL)
        self.assertTrue(app._model_ready)
        self.assertFalse(app._runtime_missing)

    def test_declined_install_falls_back_without_installing(self):
        rt = FakeRuntime(resolve=rt_result("MISSING"))
        app = self.onboard(rt, confirm=False, setup=FakeSetup(installed=False))
        self.tick(3)
        self.assertEqual((rt.installs, self.setup.pulls), (0, 0))
        self.assertIs(app._model_ready, False)
        self.assertTrue(app._runtime_missing)
        self.assertTrue(app._setup_item.title.startswith("⚠"))
        app._start_flow(25)
        self.assertIs(app.mgr.state, State.IDLE)
        self.assertIn("local AI runtime", self.notes[-1][1])
        self.assertEqual(len(self.prompts), 1)                       # never re-asked on its own

    def test_missing_runtime_without_onboarding_only_notifies(self):
        rt = FakeRuntime(resolve=rt_result("MISSING"))
        self.make(runtime=rt)
        self.tick()
        self.assertEqual(self.titles(), ["Focus needs a vision model"])
        self.assertEqual(rt.installs, 0)

    def test_failed_or_cancelled_install_stops_before_model_pull(self):
        for code, title in (("DOWNLOAD_FAILED", "Model setup failed"), ("CANCELLED", "Download cancelled")):
            rt = FakeRuntime(resolve=rt_result("MISSING"), install=rt_result(code, "nope"))
            app = self.onboard(rt, setup=FakeSetup(installed=False))
            self.tick()
            self.assertEqual(self.setup.pulls, 0)
            self.assertIn(title, self.titles())
            self.assertTrue(app._runtime_missing)
            self.assertFalse(app._setup_running)

    def test_runtime_that_cannot_start_notifies_once(self):
        app = self.make(runtime=FakeRuntime(resolve=rt_result("START_FAILED", "boom")))
        self.tick(3)
        self.assertEqual(self.titles(), ["Focus can't start its AI runtime"])
        self.assertIsNone(app._model_ready)
        self.assertEqual(self.setup.preflights, 0)

    def test_quit_stops_managed_runtime_after_workers(self):
        app = self.make()
        with mock.patch.object(APP.rumps, "quit_application"):
            app._on_quit()
        self.assertEqual(self.runtime.stops, 1)

    def test_menu_label_names_the_runtime_while_it_downloads(self):
        app = self.make()
        app._setup_running = True
        app._on_progress(model_setup.PullProgress(model_setup.RUNTIME_STATUS, 10, 100, 10.0))
        app._refresh_ui()
        self.assertEqual(app._setup_item.title, "Downloading AI runtime… 10% (click to cancel)")


if __name__ == "__main__":
    unittest.main()
