"""app.py - Focus: rumps menu-bar shell.

Thin glue only: session_manager owns the timers/state machine, vision_engine owns
capture + inference, model_setup owns Ollama preflight/pull. This file wires them to
the menu bar and to native notifications.

Threading rules (so the menu bar never freezes):
  * Every rumps / UI call happens on the main thread, inside the 1 s tick.
  * Screen capture + VLM calls run on ONE inference worker thread (serial), so a
    model unload queued at break-start always runs *after* any in-flight check and
    the model can't be silently reloaded behind it.
  * Model preflight/download runs on a separate setup worker thread.
  * Workers talk back only through a thread-safe queue that the tick drains
    (download progress uses a lock-protected latest-value slot).

Model unload: SessionManager is built WITHOUT unload_model_fn; the app reacts to
the UNLOAD_MODEL event only. So a break unloads exactly once (via engine.suspend()).
Session end/stop also unloads once to free RAM.

Files: config/logs live in ~/Library/Application Support/FocusGuard (never inside
the .app bundle). Screenshots are never written to disk (see vision_engine).
"""
from __future__ import annotations

import ctypes
import logging
import os
import queue
import subprocess
import sys
import threading
import time
from logging.handlers import RotatingFileHandler
from typing import Callable, Optional

import rumps

import model_setup
import vision_engine
from session_manager import EventKind as K
from session_manager import SessionManager, State

log = logging.getLogger("focus.app")

PRESET_MINUTES = (25, 45, 60, 90, 120)
CHECK_ERROR_HOLD_S = 30.0          # pause between retries after a failed check
ERRORS_BEFORE_NOTICE = 3           # consecutive failures before telling the user
TITLE_IDLE = "◎"
GOAL_MAX_CHARS = 40
BELL_RING_S = 3.0                  # length of the ring animation
RING_STEP_S = 0.1                  # one animation frame
BELL_SWINGS = (0, 12, -12, 9, -9, 5, -5, 2, -2, 0)      # degrees; one ring cycle
BELL_ICON_PX = 44                  # drawn @2x for a 22 pt menu-bar icon
NUDGE_SOUND = "/System/Library/Sounds/Glass.aiff"


# ------------------------------------------------------------------ helpers
def fmt_clock(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return "%d:%02d:%02d" % (h, m, sec) if h else "%d:%02d" % (m, sec)


def _short(text: str, limit: int = GOAL_MAX_CHARS) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def notify_user(title: str, message: str, subtitle: str = "", sound: bool = False) -> None:
    """Native notification. rumps needs an Info.plist (i.e. a built .app); when running
    from a plain venv it raises, so fall back to osascript."""
    try:
        rumps.notification(title, subtitle, message, sound=sound)
        return
    except Exception:  # noqa: BLE001
        log.debug("rumps.notification unavailable; using osascript", exc_info=True)

    def esc(s: str) -> str:
        return " ".join(s.split()).replace("\\", "\\\\").replace('"', '\\"')

    script = 'display notification "%s" with title "%s"' % (esc(message), esc(title))
    if subtitle:
        script += ' subtitle "%s"' % esc(subtitle)
    try:
        subprocess.run(["osascript", "-e", script], check=False, timeout=5,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:  # noqa: BLE001
        log.exception("notification failed")


def _default_ask_goal(default: str) -> Optional[str]:
    resp = rumps.Window(message="What are you focusing on?", title=model_setup.APP_NAME,
                        default_text=default, ok="Start", cancel="Cancel", dimensions=(320, 24)).run()
    text = (resp.text or "").strip()
    return text if resp.clicked and text else None


def _default_ask_minutes() -> Optional[float]:
    resp = rumps.Window(message="Session length in minutes (1-600):", title=model_setup.APP_NAME,
                        default_text="45", ok="Next", cancel="Cancel", dimensions=(120, 24)).run()
    if not resp.clicked:
        return None
    try:
        minutes = float((resp.text or "").strip())
    except ValueError:
        return None
    return minutes if 1 <= minutes <= 600 else None


def _default_confirm(title: str, message: str) -> bool:
    return bool(rumps.alert(title=title, message=message, ok="Download", cancel="Cancel"))


def make_bell_frames(size: int = BELL_ICON_PX, swings=BELL_SWINGS) -> list:
    """Draw a plain red bell (top knob, bottom clapper) with Pillow, no border, and return one PNG
    (bytes) per swing angle. Everything stays in memory; nothing is written to disk."""
    import io
    from PIL import Image, ImageDraw
    big = size * 4                                   # supersample for smooth edges
    u = big / 44.0
    red = (235, 48, 48, 255)
    base = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    d = ImageDraw.Draw(base)
    d.pieslice([13 * u, 6 * u, 31 * u, 30 * u], 180, 360, fill=red)                           # dome
    d.polygon([(13 * u, 18 * u), (31 * u, 18 * u), (35 * u, 32 * u), (9 * u, 32 * u)], fill=red)
    d.rounded_rectangle([9 * u, 31 * u, 35 * u, 35 * u], radius=2 * u, fill=red)             # rim
    d.ellipse([19 * u, 2 * u, 25 * u, 8 * u], fill=red)                                       # knob
    d.ellipse([18 * u, 35 * u, 26 * u, 41 * u], fill=red)                                     # clapper
    frames = []
    for angle in swings:
        img = base.rotate(angle, resample=Image.Resampling.BICUBIC, center=(22 * u, 3 * u))
        buf = io.BytesIO()
        img.resize((size, size), Image.Resampling.BOX).save(buf, "PNG")
        frames.append(buf.getvalue())
    return frames


DUCK_FACTOR = 0.5                  # system volume while the chime plays, as a fraction of the current one
DUCK_MIN_VOLUME = 20               # at or below this the system is already quiet: don't duck (chime would vanish)
CHIME_GAIN = "3"                   # afplay -v: keeps the chime audible over the ducked system volume


def _osascript(script: str) -> str:
    return subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=5).stdout.strip()


SCREEN_SETTINGS_URL = "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture"


def check_screen_access() -> bool:
    """True if Screen Recording is granted. If not, ask macOS to register the app / show its own prompt
    (CGRequestScreenCaptureAccess) and re-check. If the API is unavailable, assume granted (don't nag)."""
    try:
        cg = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
        cg.CGPreflightScreenCaptureAccess.restype = ctypes.c_bool
        cg.CGRequestScreenCaptureAccess.restype = ctypes.c_bool
        return bool(cg.CGPreflightScreenCaptureAccess() or cg.CGRequestScreenCaptureAccess())
    except Exception:  # noqa: BLE001
        log.debug("screen recording check unavailable", exc_info=True)
        return True


def _default_prompt_screen_access() -> None:
    if rumps.alert(title="Focus needs Screen Recording",
                   message="Focus checks your screen (in memory only, fully offline) against your goal. Turn on "
                           "Focus under Privacy & Security \u2192 Screen Recording, then restart Focus.",
                   ok="Open System Settings", cancel="Later"):
        subprocess.run(["open", SCREEN_SETTINGS_URL], check=False, timeout=5)


def _default_probe_automation() -> None:
    """Harmless osascript call so macOS raises any Automation prompt now, not mid-session."""
    try:
        _osascript("output volume of (get volume settings)")
    except Exception:  # noqa: BLE001
        log.debug("automation probe failed", exc_info=True)


def _default_play_sound() -> threading.Thread:
    """Duck the macOS output volume, play the chime, then restore the original volume.
    Runs on a background thread so the UI never blocks; returns it."""
    def run() -> None:
        orig: Optional[int] = None                # set only when the volume was actually lowered
        try:
            vol = int(_osascript("output volume of (get volume settings)"))
            if vol > DUCK_MIN_VOLUME:
                _osascript(f"set volume output volume {int(vol * DUCK_FACTOR)}")
                orig = vol
        except Exception:  # noqa: BLE001 - e.g. "missing value" on fixed-volume outputs
            log.debug("could not read/duck output volume", exc_info=True)
        try:
            subprocess.run(["afplay", "-v", CHIME_GAIN, NUDGE_SOUND], check=False, timeout=15,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:  # noqa: BLE001
            log.debug("could not play nudge sound", exc_info=True)
        finally:
            if orig is not None:
                try:
                    _osascript(f"set volume output volume {orig}")
                except Exception:  # noqa: BLE001
                    log.warning("could not restore output volume to %s", orig, exc_info=True)

    t = threading.Thread(target=run, name="focus-chime", daemon=True)
    t.start()
    return t


_overlay_state: dict = {"cls": None, "win": None}


def _overlay_window_cls():
    if _overlay_state["cls"] is None:
        import objc
        from AppKit import NSWindow

        class FocusOverlayWindow(NSWindow):
            def canBecomeKeyWindow(self):
                return True

            def canBecomeMainWindow(self):
                return True

            def keyDown_(self, event):
                if event.keyCode() in (53, 36, 76):    # Esc, Return, keypad Enter
                    self.close()
                else:
                    objc.super(FocusOverlayWindow, self).keyDown_(event)

            def cancelOperation_(self, _sender):
                self.close()

            def dismiss_(self, _sender):
                self.close()

            def close(self):
                cb, self._on_dismiss = getattr(self, "_on_dismiss", None), None
                objc.super(FocusOverlayWindow, self).close()
                if cb:
                    cb()

        _overlay_state["cls"] = FocusOverlayWindow
    return _overlay_state["cls"]


def _default_hide_overlay() -> None:
    win, _overlay_state["win"] = _overlay_state["win"], None
    if win is not None:
        win.close()


def _default_show_overlay(goal: str, reason: str, on_dismiss: Optional[Callable[[], None]] = None) -> None:
    """Full-screen dismissible overlay (main thread only). Button, Return or Esc closes it
    and calls on_dismiss."""
    from AppKit import (NSApplication, NSBackingStoreBuffered, NSButton, NSColor, NSFont, NSMakeRect, NSScreen,
                        NSScreenSaverWindowLevel, NSTextAlignmentCenter, NSTextField,
                        NSWindowCollectionBehaviorCanJoinAllSpaces, NSWindowCollectionBehaviorFullScreenAuxiliary)
    _default_hide_overlay()
    frame = NSScreen.mainScreen().frame()
    win = _overlay_window_cls().alloc().initWithContentRect_styleMask_backing_defer_(
        frame, 0, NSBackingStoreBuffered, False)
    win.setReleasedWhenClosed_(False)
    win._on_dismiss = on_dismiss
    win.setHidesOnDeactivate_(False)
    win.setCanHide_(False)
    win.setSharingType_(0)                    # NSWindowSharingNone: keep it out of screen captures
    win.setLevel_(NSScreenSaverWindowLevel)
    win.setOpaque_(False)
    win.setBackgroundColor_(NSColor.colorWithCalibratedWhite_alpha_(0.0, 0.9))
    win.setCollectionBehavior_(NSWindowCollectionBehaviorCanJoinAllSpaces
                               | NSWindowCollectionBehaviorFullScreenAuxiliary)
    w, h = frame.size.width, frame.size.height
    view = win.contentView()

    def label(text, y, height, size, bold=False, alpha=1.0):
        f = NSTextField.wrappingLabelWithString_(text)
        f.setFrame_(NSMakeRect(w * 0.15, y, w * 0.7, height))
        f.setAlignment_(NSTextAlignmentCenter)
        f.setTextColor_(NSColor.colorWithCalibratedWhite_alpha_(1.0, alpha))
        f.setFont_(NSFont.boldSystemFontOfSize_(size) if bold else NSFont.systemFontOfSize_(size))
        view.addSubview_(f)

    label("Your goal", h * 0.62, 36, 22, alpha=0.7)
    label(goal, h * 0.50, 110, 44, bold=True)
    label(reason, h * 0.40, 70, 22, alpha=0.85)
    btn = NSButton.alloc().initWithFrame_(NSMakeRect(w / 2 - 110, h * 0.28, 220, 48))
    btn.setTitle_("Back to Task")
    btn.setBezelStyle_(1)
    btn.setKeyEquivalent_("\r")
    btn.setTarget_(win)
    btn.setAction_("dismiss:")
    view.addSubview_(btn)
    win.setDefaultButtonCell_(btn.cell())
    _overlay_state["win"] = win
    nsapp = NSApplication.sharedApplication()
    nsapp.activateIgnoringOtherApps_(True)    # bring the (accessory) app forward over full-screen apps
    win.makeKeyAndOrderFront_(None)
    win.orderFrontRegardless()                # show even if the app could not become active
    nsapp.activateIgnoringOtherApps_(True)    # re-assert after ordering: the Space switch can steal focus


class _Worker:
    """One daemon thread that runs submitted callables in order."""

    def __init__(self, name: str) -> None:
        self._q: "queue.Queue[Optional[Callable[[], None]]]" = queue.Queue()
        self._thread = threading.Thread(target=self._loop, name=name, daemon=True)
        self._started = False

    def submit(self, fn: Callable[[], None]) -> None:       # main thread only
        if not self._started:
            self._thread.start()
            self._started = True
        self._q.put(fn)

    def _loop(self) -> None:
        while True:
            fn = self._q.get()
            if fn is None:
                return
            try:
                fn()
            except Exception:  # noqa: BLE001
                log.exception("worker job failed")

    def shutdown(self, timeout: float = 3.0) -> None:
        if self._started:
            self._q.put(None)
            self._thread.join(timeout)


# ---------------------------------------------------------------------- app
class FocusApp(rumps.App):
    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
        engine_factory: Optional[Callable[[str], object]] = None,
        setup_factory: Optional[Callable[[str], object]] = None,
        runtime=None,
        notify: Optional[Callable[..., None]] = None,
        ask_goal: Optional[Callable[[str], Optional[str]]] = None,
        ask_minutes: Optional[Callable[[], Optional[float]]] = None,
        confirm: Optional[Callable[[str, str], bool]] = None,
        play_sound: Optional[Callable[[], None]] = None,
        show_overlay: Optional[Callable[..., None]] = None,
        hide_overlay: Optional[Callable[[], None]] = None,
        set_icon: Optional[Callable[[Optional[bytes]], None]] = None,
        screen_access: Optional[Callable[[], bool]] = None,
        prompt_screen_access: Optional[Callable[[], None]] = None,
        probe_automation: Optional[Callable[[], None]] = None,
        run_onboarding: bool = False,
        infer_worker=None,
        setup_worker=None,
        config_path: Optional[str] = None,
        auto_start_timer: bool = True,
    ) -> None:
        super().__init__(model_setup.APP_NAME, title=TITLE_IDLE, quit_button=None)
        self._clock = clock
        self._cfg_path = config_path
        cfg = model_setup.load_config(config_path)
        self.model = model_setup.normalize_model(model_setup.configured_model(config_path))
        self._last_goal = str(cfg.get("last_goal", ""))
        self._engine_factory = engine_factory or (lambda m: vision_engine.VisionEngine(model=m))
        self._setup_factory = setup_factory or (lambda m: model_setup.ModelSetup(model=m))
        self._runtime = runtime or model_setup.OllamaRuntime()
        self._notify = notify or notify_user
        self._ask_goal = ask_goal or _default_ask_goal
        self._ask_minutes = ask_minutes or _default_ask_minutes
        self._confirm = confirm or _default_confirm
        self._play_sound = play_sound or _default_play_sound
        self._show_overlay = show_overlay or _default_show_overlay
        self._hide_overlay = hide_overlay or _default_hide_overlay
        self._set_icon = set_icon or self._set_status_icon
        self._screen_access = screen_access or check_screen_access
        self._prompt_screen_access = prompt_screen_access or _default_prompt_screen_access
        self._probe_automation = probe_automation or _default_probe_automation
        self._onboard_pending = run_onboarding     # permission checks run once, on the first tick
        self._offer_on_launch = run_onboarding     # offer the model download once, on the first preflight
        self._infer = infer_worker or _Worker("focus-infer")
        self._setup_exec = setup_worker or _Worker("focus-setup")

        # NOTE: no unload_model_fn -> unload is driven solely by the UNLOAD_MODEL event.
        self.mgr = SessionManager(clock=clock)
        self.engine = None
        self._epoch = 0                       # bumps on start/stop/break to drop stale verdicts
        self._q: "queue.Queue[tuple]" = queue.Queue()
        self._lock = threading.Lock()
        self._progress: Optional[model_setup.PullProgress] = None
        self._check_inflight = False
        self._hold_until = 0.0
        self._errors = 0
        self._model_ready: Optional[bool] = None   # None = unknown (e.g. Ollama not running)
        self._runtime_missing = False              # no Ollama server or binary anywhere: offer to install it
        self._prompted = False
        self._setup_running = False
        self._setup_cancel = threading.Event()
        self._last_check_text = "Last check: –"
        self._enabled: dict = {}
        self._nudges = 0                      # nudges since last reset: 1 = bell, 2+ = overlay
        self._bell_at: Optional[float] = None
        self._bell_frames: list = []          # PNG bytes, built on the first nudge
        self._icon_png: Optional[bytes] = None
        self._ns_icons: dict = {}
        self._overlay_open = False            # checks are paused while the overlay is up
        self._auto_timer = auto_start_timer

        self._build_menu()
        self._submit_preflight()
        self._tick_timer = rumps.Timer(self._tick, 1)
        self._ring_timer = rumps.Timer(self._ring, RING_STEP_S)
        if auto_start_timer:
            self._tick_timer.start()

    # -------------------------------------------------------------- menu
    def _build_menu(self) -> None:
        self._status_item = rumps.MenuItem("Status: Idle")
        self._check_item = rumps.MenuItem(self._last_check_text)
        start_menu = rumps.MenuItem("Start Session")
        for minutes in PRESET_MINUTES:
            start_menu.add(rumps.MenuItem("%d min" % minutes, callback=self._make_start_cb(minutes)))
        start_menu.add(rumps.MenuItem("Custom…", callback=self._on_start_custom))
        self._pause_item = rumps.MenuItem("Pause")
        self._break_item = rumps.MenuItem("End Break Early")
        self._stop_item = rumps.MenuItem("Stop Session")
        self._setup_item = rumps.MenuItem("Set Up / Download Model…", callback=self._on_setup)
        self._enabled = {"pause": False, "break": False, "stop": False}
        self.menu = [
            self._status_item, self._check_item, rumps.separator,
            start_menu, self._pause_item, self._break_item, self._stop_item, rumps.separator,
            self._setup_item, rumps.separator,
            rumps.MenuItem("Quit Focus", callback=self._on_quit),
        ]

    def _make_start_cb(self, minutes: float) -> Callable:
        return lambda _sender: self._start_flow(minutes)

    def _on_start_custom(self, _sender=None) -> None:
        if self.mgr.state is not State.IDLE:
            self._notify("Focus", "A session is already running.")
            return
        minutes = self._ask_minutes()
        if minutes:
            self._start_flow(minutes)

    def _on_pause_toggle(self, _sender=None) -> None:
        events = self.mgr.resume() if self.mgr.state is State.PAUSED else self.mgr.pause()
        self._handle(events)
        self._refresh_ui()

    def _on_end_break(self, _sender=None) -> None:
        self._handle(self.mgr.end_break_early())
        self._refresh_ui()

    def _on_stop(self, _sender=None) -> None:
        self._handle(self.mgr.stop())
        self._refresh_ui()

    def _on_quit(self, _sender=None) -> None:
        self._shutdown()
        rumps.quit_application()

    def _shutdown(self) -> None:
        self._setup_cancel.set()
        if self.mgr.state is not State.IDLE:
            self._handle(self.mgr.stop())          # queues one unload
        try:
            self._tick_timer.stop()
        except Exception:  # noqa: BLE001
            pass
        self._infer.shutdown(3.0)                   # let a queued unload finish
        self._runtime.stop()                        # then stop the managed Ollama (no-op if we didn't start one)

    # ----------------------------------------------------------- session
    def _start_flow(self, minutes: float) -> None:
        if self.mgr.state is not State.IDLE:
            self._notify("Focus", "A session is already running.")
            return
        if self._model_ready is False:
            self._prompt_model_missing(force=True)
            return
        goal = self._ask_goal(self._last_goal)
        if not goal:
            return
        try:
            events = self.mgr.start(goal, minutes)
        except ValueError as exc:
            self._notify("Focus", str(exc))
            return
        self.engine = self._engine_factory(self.model)      # fresh frame-differ per session
        self._epoch += 1
        self._errors = 0
        self._hold_until = 0.0
        self._reset_nudges()
        self._last_goal = goal
        self._save_prefs(goal, minutes)
        self._last_check_text = "Last check: –"
        if self._model_ready is None:
            self._submit_preflight()                        # maybe Ollama came up since launch
        self._handle(events)
        self._refresh_ui()

    def _save_prefs(self, goal: str, minutes: float) -> None:
        cfg = model_setup.load_config(self._cfg_path)
        cfg.update({"last_goal": goal, "last_minutes": minutes})
        if not model_setup.save_config(cfg, self._cfg_path):
            log.warning("could not save config")

    # ------------------------------------------------------------- events
    def _handle(self, events) -> None:
        cfg = self.mgr.cfg
        for ev in events:
            kind = ev.kind
            if kind is K.BREAK_STARTED:
                self._reset_nudges()
                self._notify("Break time", "Monitoring is off for %d minutes. Step away!" % cfg.break_len_min)
            elif kind is K.UNLOAD_MODEL:
                self._epoch += 1
                self._submit_unload()
            elif kind is K.PAUSED:
                self._reset_nudges()
                self._epoch += 1                  # drop any in-flight verdict
                self._submit_unload()             # pause frees model RAM too
            elif kind is K.BREAK_WARNING:
                self._notify("Break ends in 2 minutes", "Wrap up - focus resumes soon.")
            elif kind is K.BREAK_ENDED:
                self._notify("Back to focus", "Monitoring resumes in %d s: %s"
                             % (cfg.grace_s, _short(self.mgr.goal)))
            elif kind is K.GRACE_ENDED:
                self._last_check_text = "Last check: –"
            elif kind is K.NUDGE:
                log.info("nudge fired: goal=%r reason=%r strikes=%d total_nudges=%d",
                         self.mgr.goal, ev.message, self.mgr.strikes, self.mgr.nudge_count)
                self._on_nudge(ev.message or "That doesn't look like your goal.")
            elif kind is K.SESSION_COMPLETE:
                self._reset_nudges()
                self._epoch += 1
                self._notify("Session complete", "Nice work: " + _short(self.mgr.goal))
                self._submit_unload()
            elif kind is K.SESSION_STOPPED:
                self._reset_nudges()
                self._epoch += 1
                self._submit_unload()

    def _on_nudge(self, reason: str) -> None:
        """1st nudge: red ringing-bell icon + sound. Later nudges: full-screen overlay."""
        self._nudges += 1
        try:
            if self._nudges == 1:
                self._bell_at = self._clock()
                self._play_sound()
                if not self._bell_frames:
                    self._bell_frames = make_bell_frames()
                if self._auto_timer:
                    self._ring_timer.start()
            else:
                self._show_overlay(self.mgr.goal, reason, self._on_overlay_closed)
                self._overlay_open = True
        except Exception:  # noqa: BLE001 - a UI failure must not break event handling
            log.exception("nudge UI failed")
            if self._nudges > 1:                  # an escalated nudge must never be silent
                self._notify("Back to: " + _short(self.mgr.goal), reason, sound=True)

    def _on_overlay_closed(self) -> None:
        self._overlay_open = False

    def _reset_nudges(self) -> None:
        self._nudges = 0
        self._bell_at = None
        self._overlay_open = False
        self._stop_ring()
        self._apply_icon(None)
        try:
            self._hide_overlay()
        except Exception:  # noqa: BLE001
            log.exception("hiding overlay failed")

    def _stop_ring(self) -> None:
        try:
            self._ring_timer.stop()
        except Exception:  # noqa: BLE001
            pass

    def _ring(self, _sender=None) -> None:
        if self._bell_at is None or self._clock() - self._bell_at >= BELL_RING_S:
            self._stop_ring()
        self._refresh_ui()

    def _bell_frame(self) -> Optional[bytes]:
        if not self._bell_frames:
            return None
        if self._bell_at is None:
            return self._bell_frames[0]
        dt = self._clock() - self._bell_at
        if dt >= BELL_RING_S:
            return self._bell_frames[0]           # settled: upright red bell
        return self._bell_frames[int(dt / RING_STEP_S) % len(self._bell_frames)]

    def _apply_icon(self, png: Optional[bytes]) -> None:
        if png is self._icon_png:
            return
        self._icon_png = png
        try:
            self._set_icon(png)
        except Exception:  # noqa: BLE001
            log.exception("setting menu icon failed")

    def _set_status_icon(self, png: Optional[bytes]) -> None:
        """Default set_icon: put an in-memory PNG on the status item (None clears it)."""
        try:
            from AppKit import NSImage
            from Foundation import NSData
            img = None
            if png is not None:
                img = self._ns_icons.get(png)
                if img is None:
                    img = NSImage.alloc().initWithData_(NSData.dataWithBytes_length_(png, len(png)))
                    img.setSize_((BELL_ICON_PX / 2, BELL_ICON_PX / 2))
                    img.setTemplate_(False)         # keep it red
                    self._ns_icons[png] = img
            self._nsapp.nsstatusitem.setImage_(img)
        except Exception:  # noqa: BLE001
            log.debug("could not set status icon", exc_info=True)

    def _submit_unload(self) -> None:
        engine = self.engine
        if engine is None:
            return

        def job() -> None:
            try:
                engine.suspend()                  # resets differ + keep_alive:0
            except Exception:  # noqa: BLE001
                log.exception("model unload failed")

        self._infer.submit(job)

    # --------------------------------------------------------------- tick
    def _tick(self, _sender=None) -> None:
        try:
            if self._onboard_pending:
                self._onboard_pending = False
                self._onboard()
            self._drain()
            self._handle(self.mgr.tick())
            self._maybe_poll()
            self._refresh_ui()
        except Exception:  # noqa: BLE001 - never let the timer die
            log.exception("tick failed")

    def _maybe_poll(self) -> None:
        if not (self.mgr.poll_due() and not self._check_inflight and self.engine is not None
                and not self._overlay_open and self._clock() >= self._hold_until):
            return
        engine, goal, epoch = self.engine, self.mgr.goal, self._epoch
        self._check_inflight = True

        def job() -> None:
            try:
                self._q.put(("verdict", epoch, engine.check(goal)))
            except Exception as exc:  # noqa: BLE001 - Ollama down, permission, etc.
                self._q.put(("check_error", epoch, exc))

        self._infer.submit(job)

    def _drain(self) -> None:
        while True:
            try:
                kind, epoch, payload = self._q.get_nowait()
            except queue.Empty:
                return
            if kind == "verdict":
                self._on_verdict(epoch, payload)
            elif kind == "check_error":
                self._on_check_error(epoch, payload)
            elif kind == "runtime":
                self._on_runtime(payload)
            elif kind == "preflight":
                self._on_preflight(payload)
            elif kind == "setup_done":
                self._on_setup_done(payload)

    def _on_verdict(self, epoch: int, verdict) -> None:
        self._check_inflight = False
        if epoch != self._epoch:
            return                                   # stale: session/break changed meanwhile
        self._errors = 0
        events = self.mgr.record_verdict(verdict.on_task, verdict.reason)
        log.info("verdict: on_task=%s skipped=%s strikes=%d reason=%r",
                 verdict.on_task, getattr(verdict, "skipped", False), self.mgr.strikes, verdict.reason)
        if verdict.on_task:
            self._reset_nudges()
            self._last_check_text = "Last check: on task"
        else:
            strikes = self.mgr.strikes
            self._last_check_text = "Last check: off task%s" % (" (strike %d)" % strikes if strikes else "")
        self._handle(events)

    def _on_check_error(self, epoch: int, exc: Exception) -> None:
        self._check_inflight = False
        if epoch != self._epoch:
            return
        self._errors += 1
        self._hold_until = self._clock() + CHECK_ERROR_HOLD_S
        self._last_check_text = "Last check: failed (retrying)"
        msg = str(exc)
        log.warning("check failed (%d): %s", self._errors, msg)
        if "not found" in msg.lower():
            self._model_ready = False
            if self._errors == 1:
                self._prompt_model_missing()
        elif self._errors == ERRORS_BEFORE_NOTICE:
            self._notify("Focus can't check your screen", _short(msg, 120))

    # ---------------------------------------------------------- onboarding
    def _onboard(self) -> None:
        """First tick after launch (main thread): Screen Recording permission, then an Automation probe on
        the setup worker. The missing-model offer follows from the launch preflight (_on_preflight)."""
        try:
            if not self._screen_access():
                self._prompt_screen_access()
        except Exception:  # noqa: BLE001
            log.exception("screen recording onboarding failed")
        self._setup_exec.submit(self._probe_automation)

    # -------------------------------------------------------- model setup
    def _size_hint(self) -> str:
        size = model_setup.ESTIMATED_MODEL_BYTES.get(self.model)
        return " (about %s)" % model_setup.format_bytes(size) if size else ""

    def _prompt_model_missing(self, force: bool = False) -> None:
        if self._prompted and not force:
            return
        self._prompted = True
        what = "a local AI runtime and " if self._runtime_missing else ""
        self._notify("Focus needs a vision model",
                     "Focus needs %s%s%s. Open the Focus menu → Set Up / Download Model…"
                     % (what, self.model, self._size_hint()))

    def _submit_preflight(self) -> None:
        def job() -> None:
            try:
                rt = self._runtime.resolve()            # reuse :11434, start a managed server, or report missing
                if rt.ok:
                    vision_engine.set_base_url(rt.base_url)
                self._q.put(("runtime", None, rt))
                if rt.ok:
                    self._q.put(("preflight", None, self._setup_factory(self.model).preflight()))
            except Exception as exc:  # noqa: BLE001
                self._q.put(("preflight", None, exc))

        self._setup_exec.submit(job)

    def _on_runtime(self, rt) -> None:
        self._runtime_missing = rt.code is model_setup.RuntimeCode.MISSING
        if rt.ok:
            return
        self._model_ready = False if self._runtime_missing else None
        if not self._runtime_missing:
            if not self._prompted:
                self._prompted = True
                self._notify("Focus can't start its AI runtime", _short(rt.message, 120))
        elif self._offer_on_launch and not self._prompted:
            self._offer_on_launch = False
            self._prompted = True
            self._on_setup()                      # first run, no Ollama anywhere: offer runtime + model in one prompt
        else:
            self._prompt_model_missing()

    def _on_preflight(self, pre) -> None:
        if isinstance(pre, Exception):
            log.warning("preflight failed: %s", pre)
            self._model_ready = None
        elif not pre.reachable:
            self._model_ready = None
            if not self._prompted:
                self._prompted = True
                self._notify("Ollama isn't running", "Start Ollama, then use Focus → Set Up / Download Model…")
        elif pre.installed:
            self._model_ready = True
        else:
            self._model_ready = False
            if self._offer_on_launch and not self._prompted:
                self._offer_on_launch = False
                self._prompted = True
                self._on_setup()                  # first run: offer the download now; progress shows in the menu bar
            else:
                self._prompt_model_missing()

    def _on_setup(self, _sender=None) -> None:
        if self._setup_running:
            self._setup_cancel.set()
            self._notify("Focus", "Cancelling download… it will resume where it stopped next time.")
            return
        install = self._runtime_missing
        if install:
            ok = self._confirm("Set up local AI?",
                               "Focus needs a small local AI runtime (Ollama, about 50–80 MB) and the vision "
                               "model%s. They download once, run only on this Mac, and can be cancelled from "
                               "this menu." % self._size_hint())
        else:
            ok = self._confirm("Download vision model?",
                               "Focus will download %s%s through Ollama. It runs in the background "
                               "and can be cancelled from this menu." % (self.model, self._size_hint()))
        if not ok:
            return
        self._setup_running = True
        self._setup_cancel.clear()
        with self._lock:
            self._progress = None
        cancel = self._setup_cancel
        code = model_setup.SetupCode

        def job() -> None:
            try:
                if install:
                    rt = self._runtime.install(progress_cb=self._on_progress, cancel_fn=cancel.is_set)
                    if not rt.ok:
                        failed = code.CANCELLED if rt.code is model_setup.RuntimeCode.CANCELLED else code.RUNTIME_FAILED
                        self._q.put(("setup_done", None, model_setup.SetupResult(failed, rt.message, self.model)))
                        return
                    vision_engine.set_base_url(rt.base_url)
                    self._q.put(("runtime", None, rt))
                # built after the install so it picks up the active base URL (11434 or 11435)
                res = self._setup_factory(self.model).ensure_model(progress_cb=self._on_progress,
                                                                   cancel_fn=cancel.is_set)
            except Exception as exc:  # noqa: BLE001
                res = model_setup.SetupResult(model_setup.SetupCode.UNEXPECTED_ERROR, str(exc), self.model)
            self._q.put(("setup_done", None, res))

        self._setup_exec.submit(job)
        self._refresh_ui()

    def _on_progress(self, p) -> None:             # runs on the setup worker thread
        with self._lock:
            self._progress = p

    def _on_setup_done(self, res) -> None:
        self._setup_running = False
        with self._lock:
            self._progress = None
        code = model_setup.SetupCode
        if res.ok:
            self._model_ready = True
            self._notify("Model ready", res.message)
        elif res.code is code.CANCELLED:
            self._notify("Download cancelled", res.message)
        else:
            if res.code is code.OLLAMA_UNREACHABLE:
                self._model_ready = None
            self._notify("Model setup failed", res.message)

    # ----------------------------------------------------------------- UI
    def _enable(self, key: str, item, callback: Optional[Callable]) -> None:
        want = callback is not None
        if self._enabled.get(key) != want:
            item.set_callback(callback)
            self._enabled[key] = want

    @staticmethod
    def _set(obj, attr: str, value) -> None:
        if getattr(obj, attr, None) != value:
            setattr(obj, attr, value)

    def _refresh_ui(self) -> None:
        m = self.mgr
        st = m.state
        with self._lock:
            prog = self._progress
        if st is State.IDLE:
            title, status = TITLE_IDLE, "Status: Idle"
            if self._setup_running:
                title = "⬇ %d%%" % prog.percent if prog and prog.percent is not None else "⬇"
        elif st is State.FOCUS:
            mark = "●" if not self._nudges else ("" if self._bell_frames else "!")   # bell icon replaces the dot
            title = (mark + " " + fmt_clock(m.focus_remaining_s)).strip()
            status = "Focus · %s left · %s" % (fmt_clock(m.focus_remaining_s), _short(m.goal))
        elif st is State.FREE_ROAM_BREAK:
            title = "☕ " + fmt_clock(m.break_remaining_s)
            status = "Break · %s left · monitoring off" % fmt_clock(m.break_remaining_s)
        elif st is State.GRACE_PERIOD:
            title = "◌ " + fmt_clock(m.grace_remaining_s)
            status = "Resuming · monitoring starts in %s" % fmt_clock(m.grace_remaining_s)
        else:
            title, status = "⏸", "Paused"
        self._apply_icon(self._bell_frame() if self._nudges and st is State.FOCUS else None)
        self._set(self, "title", title)
        self._set(self._status_item, "title", status)
        self._set(self._check_item, "title", self._last_check_text)

        self._set(self._pause_item, "title", "Resume" if st is State.PAUSED else "Pause")
        self._enable("pause", self._pause_item,
                     self._on_pause_toggle if st in (State.FOCUS, State.GRACE_PERIOD, State.FREE_ROAM_BREAK,
                                                     State.PAUSED) else None)
        self._enable("break", self._break_item, self._on_end_break if st is State.FREE_ROAM_BREAK else None)
        self._enable("stop", self._stop_item, self._on_stop if st is not State.IDLE else None)

        if self._setup_running:
            pct = "Preparing…" if prog is None or prog.percent is None else "%.0f%%" % prog.percent
            what = "AI runtime" if prog and prog.status.startswith(model_setup.RUNTIME_STATUS) else "model"
            setup_title = "Downloading %s… %s (click to cancel)" % (what, pct)
        elif self._model_ready is False:
            setup_title = "⚠︎ Download Model%s…" % self._size_hint()
        else:
            setup_title = "Set Up / Download Model…"
        self._set(self._setup_item, "title", setup_title)


# --------------------------------------------------------------------- main
def configure_logging() -> None:
    folder = model_setup.app_support_dir()
    try:
        os.makedirs(folder, exist_ok=True)
        handler = RotatingFileHandler(os.path.join(folder, "focus.log"), maxBytes=500_000, backupCount=2,
                                      encoding="utf-8")
    except OSError:
        handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(handler)


def _hide_dock_icon() -> None:
    """Menu-bar only when run from a venv; a built .app should set LSUIElement instead."""
    try:
        from AppKit import NSApplication, NSApplicationActivationPolicyAccessory
        NSApplication.sharedApplication().setActivationPolicy_(NSApplicationActivationPolicyAccessory)
    except Exception:  # noqa: BLE001
        log.debug("could not set accessory activation policy", exc_info=True)


def main(argv: Optional[list] = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    configure_logging()
    smoke = "--smoke" in argv
    app = FocusApp(auto_start_timer=not smoke, run_onboarding=not smoke,
                   notify=(lambda t, m, subtitle="", sound=False: print("notify       :", t, "-", m))
                   if smoke else None)
    if smoke:                           # headless wiring check: real rumps, no run loop, no GUI
        time.sleep(0.5)
        app._tick()
        print("title        :", app.title)
        print("status       :", app._status_item.title)
        print("model        :", app.model, "| ready:", app._model_ready)
        print("setup item   :", app._setup_item.title)
        app._shutdown()
        return 0
    _hide_dock_icon()
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
