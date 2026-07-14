# health.py
"""
Health Assistant (Phase 1)
Aligned with enhanced AlertSystem.notify() and robust to older alerts.
- Gentle, rate-limited suggestions: eye break, micro-break, posture, lighting, hydration.
- Plug-and-play with existing AlertSystem + Logger.
- Safe call to alerts.notify(...): tries new signature (with kind) then falls back.
- Optional config bridge: HealthAssistantConfig.from_app_config(Config)
"""
from __future__ import annotations
from dataclasses import dataclass, field
from collections import deque
from typing import Deque, Dict, List, Optional, Tuple, Union, Any
import time
from datetime import datetime

# ---- Config -----------------------------------------------------------------

@dataclass
class HealthAssistantConfig:
    # Sampling expectations
    update_rate_hz: float = 1.0              # call update() ~1/sec for stable timers
    window_s_short: int = 20                 # short rolling window for pose/EAR smoothing
    window_s_long: int = 60                  # long rolling window for blink/hydration heuristics

    # EAR / blink thresholds (tune to your model)
    ear_low_threshold: float = 0.19          # EAR below this is eye-closed/drowsy (typical 0.18-0.22)
    blink_rate_high_per_min: int = 24        # high blink rate may indicate strain/fatigue

    # Head pose thresholds (degrees)
    yaw_abs_warn_deg: float = 20.0           # left/right turn beyond this → posture reminder if sustained
    pitch_abs_warn_deg: float = 15.0         # up/down tilt beyond this → posture reminder if sustained
    pose_sustain_s: int = 8                  # must be sustained for N seconds in the short window

    # Lighting (0-255 mean, from your pipeline)
    lighting_low_threshold: float = 55.0     # warn if below for sustained period
    lighting_sustain_s: int = 10

    # Distraction → micro-break suggestion
    distracted_sustain_s: int = 90           # distracted continuously for >= this

    # Cooldowns (seconds) to avoid spamming
    cooldown_eye_break_s: int = 300          # 5 min between eye-break tips
    cooldown_micro_break_s: int = 600        # 10 min between micro-break tips
    cooldown_posture_s: int = 180            # 3 min
    cooldown_lighting_s: int = 180           # 3 min
    cooldown_hydration_s: int = 2700         # 45 min hydration interval

    # Messages (can be localized)
    msg_eye_break: str = "Eyes tired? Try 20-20-20: look 20ft away for 20s."
    msg_micro_break: str = "Quick 1–2 min break—stand, stretch, or breathe."
    msg_posture: str = "Posture check: relax shoulders; bring screen to eye level."
    msg_lighting: str = "Lighting is low. Increase ambient light to ease eye strain."
    msg_hydration: str = "Hydration reminder: sip some water."

    @classmethod
    def from_app_config(cls, C: Any) -> "HealthAssistantConfig":
        """Create HA config from your app-level Config (if present)."""
        kw: Dict[str, Any] = {}
        # Map only if attributes exist; otherwise keep defaults
        mapping = {
            "ear_low_threshold": "HA_EAR_LOW_THRESHOLD",
            "blink_rate_high_per_min": "HA_BLINK_RATE_HIGH_PER_MIN",
            "yaw_abs_warn_deg": "HA_YAW_ABS_WARN_DEG",
            "pitch_abs_warn_deg": "HA_PITCH_ABS_WARN_DEG",
            "pose_sustain_s": "HA_POSE_SUSTAIN_S",
            "lighting_low_threshold": "HA_LIGHTING_LOW_THRESHOLD",
            "lighting_sustain_s": "HA_LIGHTING_SUSTAIN_S",
            "distracted_sustain_s": "HA_DISTRACTED_SUSTAIN_S",
            "cooldown_eye_break_s": "HA_COOLDOWN_EYE_BREAK_S",
            "cooldown_micro_break_s": "HA_COOLDOWN_MICRO_BREAK_S",
            "cooldown_posture_s": "HA_COOLDOWN_POSTURE_S",
            "cooldown_lighting_s": "HA_COOLDOWN_LIGHTING_S",
            "cooldown_hydration_s": "HA_COOLDOWN_HYDRATION_S",
        }
        for ha_field, app_key in mapping.items():
            if hasattr(C, app_key):
                kw[ha_field] = getattr(C, app_key)
        return cls(**kw)

# ---- Simple interfaces (duck-typed) -----------------------------------------

class _AlertSystemProto:
    def notify(self, message: str, level: str = "info", sound: Optional[Union[bool, str, Tuple[int,int]]] = None, **kwargs) -> None:
        raise NotImplementedError

class _LoggerProto:
    def log_event(self, event_type: str, payload: Dict) -> None:
        raise NotImplementedError

# ---- HealthAssistant ---------------------------------------------------------

@dataclass
class HealthAssistant:
    cfg: HealthAssistantConfig
    alert_system: Optional[_AlertSystemProto] = None
    logger: Optional[_LoggerProto] = None
    session_id: str = field(default_factory=lambda: str(time.time()))

    # internal state
    ear_window: Deque[float] = field(default_factory=deque)
    yaw_window: Deque[float] = field(default_factory=deque)
    pitch_window: Deque[float] = field(default_factory=deque)
    lighting_window: Deque[float] = field(default_factory=deque)
    status_window: Deque[str] = field(default_factory=deque)   # "FOCUSED"/"DISTRACTED"/"NO_FACE"

    # blink counting support
    blink_timestamps: Deque[float] = field(default_factory=deque)

    # cooldown timestamps
    last_eye_break_ts: float = 0.0
    last_micro_break_ts: float = 0.0
    last_posture_ts: float = 0.0
    last_lighting_ts: float = 0.0
    last_hydration_ts: float = 0.0

    # recent suggestions buffer for HUD
    recent_suggestions: Deque[Tuple[float, str]] = field(default_factory=deque)
    recent_suggestions_max: int = 5

    # ---------------- internal utils -----------------
    def _append_window(self, dq: Deque[float], value: float, maxlen_s: int) -> None:
        dq.append(value)
        while len(dq) > max(1, int(maxlen_s * self.cfg.update_rate_hz)):
            dq.popleft()

    def _append_status(self, status: str) -> None:
        self.status_window.append(status)
        while len(self.status_window) > max(1, int(self.cfg.window_s_long * self.cfg.update_rate_hz)):
            self.status_window.popleft()

    def _mean(self, dq: Deque[float]) -> float:
        return sum(dq) / len(dq) if dq else 0.0

    def _sustained_abs(self, dq: Deque[float], threshold: float, duration_s: int) -> bool:
        if not dq:
            return False
        n = int(duration_s * self.cfg.update_rate_hz)
        if n <= 0 or len(dq) < n:
            return False
        recent = list(dq)[-n:]
        return all(abs(v) >= threshold for v in recent)

    def _now(self, now_ts: Optional[float]) -> float:
        return time.time() if now_ts is None else now_ts

    def _cooldown_ok(self, last_ts: float, cooldown_s: int, now_ts: float) -> bool:
        return (now_ts - last_ts) >= cooldown_s

    def _notify(self, message: str, *, level: str, kind: str, now_ts: float, sound: Optional[Union[bool, str, Tuple[int,int]]] = None,
                ear: Optional[float] = None, lighting_mean: Optional[float] = None, 
                yaw_deg: Optional[float] = None, pitch_deg: Optional[float] = None) -> None:
        # Alert (robust to different alert signatures)
        if self.alert_system is not None:
            try:
                # Preferred: supports kind
                self.alert_system.notify(message, level=level, sound=sound, kind=kind)
            except TypeError:
                try:
                    # Older version: no kind parameter
                    self.alert_system.notify(message, level=level, sound=sound)
                except Exception:
                    pass
            except Exception:
                pass
        # Log to MongoDB
        if self.logger is not None:
            try:
                self.logger.log_event("health_assistant", {
                    "ts": datetime.utcnow(),  # Add ISODate UTC as proper datetime object
                    "event_type": kind,
                    "message": message,
                    "payload": {
                        "ear": ear,
                        "lighting_mean": lighting_mean,
                        "yaw_deg": yaw_deg,
                        "pitch_deg": pitch_deg,
                    },
                    "session_id": self.session_id  # Add session_id
                })
            except Exception:
                pass
        # HUD buffer
        self.recent_suggestions.append((now_ts, message))
        while len(self.recent_suggestions) > self.recent_suggestions_max:
            self.recent_suggestions.popleft()

    # --------------- public API ----------------------
    def get_recent_suggestions(self) -> List[Tuple[float, str]]:
        return list(self.recent_suggestions)

    def update(
        self,
        *,
        ear: Optional[float],
        lighting_mean: Optional[float],
        yaw_deg: Optional[float],
        pitch_deg: Optional[float],
        status: str,
        blink_count_delta: int = 0,
        now_ts: Optional[float] = None,
    ) -> None:
        """Feed the latest metrics each tick (~1 Hz)."""
        now = self._now(now_ts)

        # Rolling windows
        if ear is not None:
            self._append_window(self.ear_window, float(ear), self.cfg.window_s_short)
        if yaw_deg is not None:
            self._append_window(self.yaw_window, float(yaw_deg), self.cfg.window_s_short)
        if pitch_deg is not None:
            self._append_window(self.pitch_window, float(pitch_deg), self.cfg.window_s_short)
        if lighting_mean is not None:
            self._append_window(self.lighting_window, float(lighting_mean), self.cfg.window_s_short)

        self._append_status(status)

        # Blink timestamps for rate per minute
        if blink_count_delta > 0:
            for _ in range(blink_count_delta):
                self.blink_timestamps.append(now)
        while self.blink_timestamps and (now - self.blink_timestamps[0]) > self.cfg.window_s_long:
            self.blink_timestamps.popleft()

        # --- RULES ------------------------------------------------------------
        # 1) Eye strain / eye-break suggestion
        avg_ear = self._mean(self.ear_window) if self.ear_window else None
        blink_rate_per_min = (len(self.blink_timestamps) * 60.0) / max(1.0, self.cfg.window_s_long)
        if avg_ear is not None:
            if (avg_ear <= self.cfg.ear_low_threshold or blink_rate_per_min >= self.cfg.blink_rate_high_per_min):
                if self._cooldown_ok(self.last_eye_break_ts, self.cfg.cooldown_eye_break_s, now):
                    self.last_eye_break_ts = now
                    self._notify(self.cfg.msg_eye_break, level="info", kind="eye_break", now_ts=now, sound=None,
                                ear=ear, lighting_mean=lighting_mean, yaw_deg=yaw_deg, pitch_deg=pitch_deg)

        # 2) Posture reminder based on sustained yaw/pitch
        posture_bad = (
            self._sustained_abs(self.yaw_window, self.cfg.yaw_abs_warn_deg, self.cfg.pose_sustain_s) or
            self._sustained_abs(self.pitch_window, self.cfg.pitch_abs_warn_deg, self.cfg.pose_sustain_s)
        )
        if posture_bad and self._cooldown_ok(self.last_posture_ts, self.cfg.cooldown_posture_s, now):
            self.last_posture_ts = now
            self._notify(self.cfg.msg_posture, level="info", kind="posture", now_ts=now, sound=None,
                        ear=ear, lighting_mean=lighting_mean, yaw_deg=yaw_deg, pitch_deg=pitch_deg)

        # 3) Lighting reminder if low for sustained period
        if self.lighting_window:
            if (min(self.lighting_window) < self.cfg.lighting_low_threshold and
                self._cooldown_ok(self.last_lighting_ts, self.cfg.cooldown_lighting_s, now)):
                n = int(self.cfg.lighting_sustain_s * self.cfg.update_rate_hz)
                if n > 0 and len(self.lighting_window) >= n:
                    if all(v < self.cfg.lighting_low_threshold for v in list(self.lighting_window)[-n:]):
                        self.last_lighting_ts = now
                        self._notify(self.cfg.msg_lighting, level="warning", kind="lighting", now_ts=now, sound=None,
                                    ear=ear, lighting_mean=lighting_mean, yaw_deg=yaw_deg, pitch_deg=pitch_deg)

        # 4) Micro-break suggestion after sustained distraction
        if self.status_window:
            n = int(self.cfg.distracted_sustain_s * self.cfg.update_rate_hz)
            if n > 0 and len(self.status_window) >= n:
                if all(s == "DISTRACTED" for s in list(self.status_window)[-n:]):
                    if self._cooldown_ok(self.last_micro_break_ts, self.cfg.cooldown_micro_break_s, now):
                        self.last_micro_break_ts = now
                        self._notify(self.cfg.msg_micro_break, level="info", kind="micro_break", now_ts=now, sound=None,
                                    ear=ear, lighting_mean=lighting_mean, yaw_deg=yaw_deg, pitch_deg=pitch_deg)

        # 5) Hydration reminder on interval
        if self.last_hydration_ts == 0.0:
            self.last_hydration_ts = now  # start clock at first update
        elif self._cooldown_ok(self.last_hydration_ts, self.cfg.cooldown_hydration_s, now):
            self.last_hydration_ts = now
            self._notify(self.cfg.msg_hydration, level="info", kind="hydration", now_ts=now, sound=None,
                        ear=ear, lighting_mean=lighting_mean, yaw_deg=yaw_deg, pitch_deg=pitch_deg)

    def reset(self) -> None:
        """Reset rolling windows (keep cooldowns)."""
        self.ear_window.clear()
        self.yaw_window.clear()
        self.pitch_window.clear()
        self.lighting_window.clear()
        self.status_window.clear()
        self.blink_timestamps.clear()
        self.recent_suggestions.clear()


# ---- Minimal self-test -------------------------------------------------------
if __name__ == "__main__":
    class DummyAlerts(_AlertSystemProto):
        def notify(self, message: str, level: str = "info", sound: Optional[Union[bool,str,Tuple[int,int]]] = None, **kwargs) -> None:
            print(f"[{level.upper()}] {kwargs.get('kind','?')}: {message}")

    class DummyLogger(_LoggerProto):
        def log_event(self, event_type: str, payload: Dict) -> None:
            print(f"LOG {event_type}: {payload}")

    cfg = HealthAssistantConfig()
    ha = HealthAssistant(cfg, alert_system=DummyAlerts(), logger=DummyLogger())

    t0 = time.time()
    now = t0

    # Simulate 30 seconds of updates
    for i in range(30):
        ear = 0.18 if (i % 7 == 0) else 0.23
        yaw = 25.0 if (12 <= i % 20 <= 18) else 5.0
        pitch = 10.0
        lighting = 45.0 if (10 <= i % 20 <= 15) else 100.0
        status = "DISTRACTED" if (15 <= i <= 25) else "FOCUSED"
        blinks = 1 if (i % 3 == 0) else 0
        ha.update(ear=ear, lighting_mean=lighting, yaw_deg=yaw, pitch_deg=pitch, status=status, blink_count_delta=blinks, now_ts=now)
        now += 1.0

    print("Recent suggestions:", ha.get_recent_suggestions())
