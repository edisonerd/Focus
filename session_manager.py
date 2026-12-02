"""session_manager.py - Focus: pure-Python session timer + state machine.

No macOS (or third-party) imports, so it ports to Windows unchanged. Time comes
from an injectable `clock`, which keeps everything deterministic under test.

Driving loop (owned by app.py, e.g. a 1 s rumps.Timer):

    for ev in mgr.tick(): handle(ev)
    if mgr.poll_due():
        v = engine.check(mgr.goal)                      # slow; real time passes
        for ev in mgr.record_verdict(v.on_task, v.reason): handle(ev)

Focus time counts FOCUS + GRACE_PERIOD only; breaks and pauses do not count.
Each state transition yields exactly one Event. Illegal calls on an inactive
session (pause/resume/stop when not applicable) are harmless no-ops; start()
raises ValueError when a session is already running.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from typing import Callable, List, Optional

_EPS = 1e-6
_INF = float("inf")


class State(str, Enum):
    IDLE = "IDLE"
    FOCUS = "FOCUS"
    FREE_ROAM_BREAK = "FREE_ROAM_BREAK"
    GRACE_PERIOD = "GRACE_PERIOD"
    PAUSED = "PAUSED"


class EventKind(str, Enum):
    SESSION_STARTED = "SESSION_STARTED"
    SESSION_COMPLETE = "SESSION_COMPLETE"
    SESSION_STOPPED = "SESSION_STOPPED"
    PAUSED = "PAUSED"
    RESUMED = "RESUMED"
    BREAK_STARTED = "BREAK_STARTED"
    UNLOAD_MODEL = "UNLOAD_MODEL"      # emitted on break entry; wire EITHER this OR unload_model_fn
    BREAK_WARNING = "BREAK_WARNING"    # break ends soon
    BREAK_ENDED = "BREAK_ENDED"        # -> GRACE_PERIOD
    GRACE_ENDED = "GRACE_ENDED"        # -> FOCUS, monitoring restarts
    NUDGE = "NUDGE"                    # off-task nudge: show a notification


@dataclass(frozen=True)
class Event:
    kind: EventKind
    state: State          # state the manager is in *after* the event
    message: str = ""


@dataclass(frozen=True)
class SessionConfig:
    # adaptive polling (seconds)
    base_poll_s: float = 25.0
    backoff_after_s: float = 300.0        # continuous on-task time before 1st backoff
    backoff_poll_s: float = 45.0
    deep_backoff_after_s: float = 600.0
    deep_backoff_poll_s: float = 60.0
    warning_poll_s: float = 15.0          # tightened while off-task verdicts are pending
    # nudging
    strikes_to_nudge: int = 2
    nudge_cooldown_s: float = 0.0         # optional min focus-time between nudges (0 = none); strikes reset to 0
                                          # after every nudge, so each nudge needs 2 fresh consecutive off-task checks
    # mid-session break
    break_min_session_min: float = 60.0   # sessions >= this get a break
    break_len_min: float = 10.0
    break_at_fraction: float = 0.5        # 90 min block -> break at 45 min
    break_warning_s: float = 120.0
    grace_s: float = 30.0

    def __post_init__(self) -> None:
        if not 0.0 < self.break_at_fraction < 1.0:
            raise ValueError("break_at_fraction must be in (0, 1)")
        if self.strikes_to_nudge < 1:
            raise ValueError("strikes_to_nudge must be >= 1")
        if self.grace_s <= 0 or self.break_len_min <= 0:
            raise ValueError("grace_s and break_len_min must be > 0")


class SessionManager:
    def __init__(
        self,
        config: Optional[SessionConfig] = None,
        clock: Callable[[], float] = time.monotonic,
        unload_model_fn: Optional[Callable[[], None]] = None,
    ) -> None:
        self.cfg = config or SessionConfig()
        self._clock = clock
        self._unload_fn = unload_model_fn
        self.last_unload_error: Optional[BaseException] = None
        self._state = State.IDLE
        self._paused_from: Optional[State] = None
        self._last_tick = clock()
        self._reset_session()

    # ------------------------------------------------------------------ state
    def _reset_session(self) -> None:
        self._goal = ""
        self._duration_s = 0.0
        self._elapsed_s = 0.0               # focus seconds (FOCUS + GRACE)
        self._break_start_at: Optional[float] = None   # in focus seconds
        self._break_taken = False
        self._break_remaining_s = 0.0
        self._break_warned = False
        self._grace_remaining_s = 0.0
        self._off_task_run = 0              # consecutive off-task verdicts
        self._armed_run = 0                 # consecutive off-task verdicts that count toward a nudge
        self._streak_s = 0.0                # continuous on-task focus seconds
        self._poll_countdown_s = 0.0
        self._nudge_cooldown_s = 0.0
        self.nudge_count = 0

    @property
    def state(self) -> State:
        return self._state

    @property
    def goal(self) -> str:
        return self._goal

    @property
    def focus_elapsed_s(self) -> float:
        return self._elapsed_s

    @property
    def focus_remaining_s(self) -> float:
        return max(0.0, self._duration_s - self._elapsed_s)

    @property
    def break_remaining_s(self) -> float:
        return max(0.0, self._break_remaining_s)

    @property
    def grace_remaining_s(self) -> float:
        return max(0.0, self._grace_remaining_s)

    @property
    def break_planned(self) -> bool:
        return self._break_start_at is not None

    @property
    def break_start_at_s(self) -> Optional[float]:
        """Focus-seconds mark at which the break begins (None if no break)."""
        return self._break_start_at

    @property
    def strikes(self) -> int:
        return self._off_task_run

    @property
    def should_capture(self) -> bool:
        """Screen capture / VLM calls are allowed only in FOCUS."""
        return self._state is State.FOCUS

    @property
    def poll_interval_s(self) -> float:
        c = self.cfg
        if self._off_task_run > 0:
            return c.warning_poll_s
        if self._streak_s >= c.deep_backoff_after_s:
            return c.deep_backoff_poll_s
        if self._streak_s >= c.backoff_after_s:
            return c.backoff_poll_s
        return c.base_poll_s

    def poll_due(self) -> bool:
        """True when a screen check should run now (call after tick())."""
        return self._state is State.FOCUS and self._poll_countdown_s <= _EPS

    def _event(self, kind: EventKind, message: str = "") -> Event:
        return Event(kind, self._state, message)

    # --------------------------------------------------------------- commands
    def start(self, goal: str, minutes: float) -> List[Event]:
        if self._state is not State.IDLE:
            raise ValueError("a session is already active")
        if not goal or not goal.strip():
            raise ValueError("goal must be non-empty")
        if minutes <= 0:
            raise ValueError("minutes must be > 0")
        self._reset_session()
        self._goal = goal.strip()
        self._duration_s = minutes * 60.0
        if minutes >= self.cfg.break_min_session_min:
            self._break_start_at = self._duration_s * self.cfg.break_at_fraction
        self._state = State.FOCUS
        self._last_tick = self._clock()
        self._poll_countdown_s = self.cfg.base_poll_s
        return [self._event(EventKind.SESSION_STARTED, self._goal)]

    def stop(self) -> List[Event]:
        events = self.tick()
        if self._state is not State.IDLE:
            self._state = State.IDLE
            self._paused_from = None
            events.append(self._event(EventKind.SESSION_STOPPED))
        return events

    def pause(self) -> List[Event]:
        events = self.tick()
        if self._state in (State.FOCUS, State.GRACE_PERIOD, State.FREE_ROAM_BREAK):
            self._paused_from = self._state
            self._state = State.PAUSED
            events.append(self._event(EventKind.PAUSED))
        return events

    def resume(self) -> List[Event]:
        if self._state is not State.PAUSED or self._paused_from is None:
            return []
        self._last_tick = self._clock()      # paused time is not counted
        self._state = self._paused_from
        self._paused_from = None
        return [self._event(EventKind.RESUMED)]

    def end_break_early(self) -> List[Event]:
        events = self.tick()
        if self._state is State.FREE_ROAM_BREAK:
            self._end_break(events)
        return events

    def unload_model(self) -> bool:
        """Ask the host to evict the VLM from RAM. Never raises.

        Called automatically on break entry; safe to call any time (idempotent
        at the Ollama level). Returns True if the callback ran without error.
        """
        if self._unload_fn is None:
            return False
        try:
            self._unload_fn()
        except Exception as exc:  # noqa: BLE001 - state machine must not crash
            self.last_unload_error = exc
            return False
        self.last_unload_error = None
        return True

    def record_verdict(self, on_task: bool, reason: str = "") -> List[Event]:
        """Feed one VLM verdict. Ignored unless currently in FOCUS (stale results)."""
        events = self.tick()
        if self._state is not State.FOCUS:
            return events
        if on_task:
            self._off_task_run = self._armed_run = 0
        else:
            self._off_task_run += 1
            self._streak_s = 0.0
            if self._nudge_cooldown_s > _EPS:
                self._armed_run = 0          # cooling down: not counted toward the next nudge
            else:
                self._armed_run += 1
                if self._armed_run >= self.cfg.strikes_to_nudge:
                    self._armed_run = 0      # strict: every nudge needs a fresh run of strikes
                    self._nudge_cooldown_s = self.cfg.nudge_cooldown_s
                    self.nudge_count += 1
                    events.append(self._event(EventKind.NUDGE, reason or "Off task"))
        self._poll_countdown_s = self.poll_interval_s
        return events

    # ------------------------------------------------------------------- time
    def tick(self) -> List[Event]:
        """Advance internal timers to `clock()`; returns events fired meanwhile."""
        now = self._clock()
        dt = max(0.0, now - self._last_tick)
        self._last_tick = now
        events: List[Event] = []
        self._advance(dt, events)
        return events

    def _advance(self, dt: float, events: List[Event]) -> None:
        active = (State.FOCUS, State.GRACE_PERIOD, State.FREE_ROAM_BREAK)
        while dt > _EPS and self._state in active:
            use = min(dt, self._time_to_boundary())
            self._consume(use)
            dt -= use
            self._cross_boundaries(events)

    def _time_to_boundary(self) -> float:
        left_total = self._duration_s - self._elapsed_s
        if self._state is State.FOCUS:
            to_break = _INF
            if self._break_start_at is not None and not self._break_taken:
                to_break = self._break_start_at - self._elapsed_s
            return max(0.0, min(left_total, to_break))
        if self._state is State.GRACE_PERIOD:
            return max(0.0, min(left_total, self._grace_remaining_s))
        to_warn = _INF
        if not self._break_warned:
            to_warn = self._break_remaining_s - self.cfg.break_warning_s
        return max(0.0, min(self._break_remaining_s, to_warn))

    def _consume(self, secs: float) -> None:
        if self._state is State.FOCUS:
            self._elapsed_s += secs
            self._poll_countdown_s -= secs
            self._nudge_cooldown_s = max(0.0, self._nudge_cooldown_s - secs)
            if self._off_task_run == 0:
                self._streak_s += secs
        elif self._state is State.GRACE_PERIOD:
            self._elapsed_s += secs
            self._grace_remaining_s -= secs
        else:
            self._break_remaining_s -= secs

    def _cross_boundaries(self, events: List[Event]) -> None:
        if self._state in (State.FOCUS, State.GRACE_PERIOD) and \
                self._elapsed_s >= self._duration_s - _EPS:
            self._state = State.IDLE
            events.append(self._event(EventKind.SESSION_COMPLETE))
        elif self._state is State.FOCUS:
            if (self._break_start_at is not None and not self._break_taken
                    and self._elapsed_s >= self._break_start_at - _EPS):
                self._enter_break(events)
        elif self._state is State.GRACE_PERIOD:
            if self._grace_remaining_s <= _EPS:
                self._state = State.FOCUS
                self._streak_s = 0.0
                self._poll_countdown_s = 0.0    # monitoring restarts: check now
                events.append(self._event(EventKind.GRACE_ENDED))
        elif self._state is State.FREE_ROAM_BREAK:
            if self._break_remaining_s <= _EPS:
                self._end_break(events)
            elif not self._break_warned and self._break_remaining_s <= self.cfg.break_warning_s + _EPS:
                self._break_warned = True
                events.append(self._event(EventKind.BREAK_WARNING,
                                          "Break ends in %d s" % round(self._break_remaining_s)))

    def _enter_break(self, events: List[Event]) -> None:
        self._state = State.FREE_ROAM_BREAK
        self._break_taken = True
        self._break_remaining_s = self.cfg.break_len_min * 60.0
        self._break_warned = self._break_remaining_s <= self.cfg.break_warning_s
        self._off_task_run = self._armed_run = 0
        self._streak_s = 0.0
        self.unload_model()
        events.append(self._event(EventKind.BREAK_STARTED))
        events.append(self._event(EventKind.UNLOAD_MODEL))

    def _end_break(self, events: List[Event]) -> None:
        self._state = State.GRACE_PERIOD
        self._break_remaining_s = 0.0
        self._grace_remaining_s = self.cfg.grace_s
        events.append(self._event(EventKind.BREAK_ENDED))
