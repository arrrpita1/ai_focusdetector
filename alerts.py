# alerts.py
# Manages sound and popup alerts for the Focus Tracker (cross-platform, thread-safe)

import os
import sys
import time
import threading
import platform
from typing import Optional, Union, Dict, Tuple

# --- Optional Windows sound backend
try:
    import winsound
    _HAS_WINSOUND = True
except Exception:
    _HAS_WINSOUND = False

# --- Optional Tk for popups (handle headless safely)
try:
    import tkinter as tk
    from tkinter import messagebox
    _HAS_TK = True
except Exception:
    _HAS_TK = False


class AlertSystem:
    """
    Thread-safe alert utility:
      - Non-blocking info/warn popups (with cooldown + once-per-incident logic)
      - Cross-platform sound (winsound on Windows, console bell elsewhere)
      - NEW: `notify(...)` API compatible with HealthAssistant (level + kind + sound override)
    """

    def __init__(
        self,
        sound_enabled: bool = True,
        popup_enabled: bool = True,
        sound_file: str | None = None,
        popup_cooldown_sec: int = 15,
    ):
        self.sound_enabled = bool(sound_enabled)
        self.popup_enabled = bool(popup_enabled)
        self.sound_file = sound_file
        self.popup_cooldown_sec = int(popup_cooldown_sec)

        self._popup_lock = threading.Lock()
        self._last_popup_ts = 0.0

        # Track once-per-incident flags per kind (e.g., "eye_break", "posture")
        self._incident_flags: Dict[str, bool] = {}

    # -----------------------------
    # Factory: build from Config
    # -----------------------------
    @classmethod
    def from_config(cls, cfg):
        # Try to read optional fields from Config; fall back if missing
        sound = getattr(cfg, "SOUND_ENABLED", True)
        popup = getattr(cfg, "POPUP_ENABLED", True)
        sfile = getattr(cfg, "CUSTOM_SOUND_FILE", None)
        cooldown = getattr(cfg, "POPUP_COOLDOWN_SECONDS", 15)
        return cls(sound_enabled=sound, popup_enabled=popup, sound_file=sfile, popup_cooldown_sec=cooldown)

    # -----------------------------
    # Sound Alerts
    # -----------------------------
    def play_sound(self, frequency: int = 1200, duration_ms: int = 500, *, file: Optional[str] = None):
        """Play a sound alert if enabled. Prefer file -> winsound -> console bell.
        Args:
            frequency: Beep frequency for Windows fallback
            duration_ms: Beep duration
            file: explicit WAV path to play (overrides self.sound_file)
        """
        if not self.sound_enabled:
            return

        wav_file = file or self.sound_file
        try:
            if wav_file and os.path.exists(wav_file):
                if platform.system() == "Windows" and _HAS_WINSOUND:
                    winsound.PlaySound(wav_file, winsound.SND_FILENAME | winsound.SND_ASYNC)
                else:
                    # Simple cross-platform fallback (terminal bell)
                    print("\a", end="", flush=True)
            else:
                if platform.system() == "Windows" and _HAS_WINSOUND:
                    winsound.Beep(int(frequency), int(duration_ms))
                else:
                    print("\a", end="", flush=True)
        except Exception as e:
            print(f"[Alert Sound Error] {e}", file=sys.stderr)
            try:
                print("\a", end="", flush=True)
            except Exception:
                pass

    # -----------------------------
    # Popup Alerts (warning)
    # -----------------------------
    def _show_popup_once(self, title: str, message: str, *, kind: Optional[str] = None):
        """
        Show a warning popup at most once per continuous incident (optionally per kind).
        Also rate-limited by popup_cooldown_sec. Non-blocking. Safe in headless environments.
        """
        if not self.popup_enabled:
            return

        # global cooldown
        now = time.time()
        if (now - self._last_popup_ts) < self.popup_cooldown_sec:
            return

        # per-incident once flag
        key = kind or "__global__"
        if self._incident_flags.get(key, False):
            return

        def _show():
            with self._popup_lock:
                # double-check within lock
                if self._incident_flags.get(key, False):
                    return
                self._incident_flags[key] = True
                self._last_popup_ts = time.time()

                if not _HAS_TK:
                    # headless: log to stderr instead of raising
                    print(f"[POPUP] {title}: {message}", file=sys.stderr)
                    return

                try:
                    root = tk.Tk()
                    root.withdraw()
                    messagebox.showwarning(title, message)
                    root.destroy()
                except Exception as e:
                    # If Tk fails (e.g., no DISPLAY), just log
                    print(f"[Popup Error] {e} | {title}: {message}", file=sys.stderr)

        threading.Thread(target=_show, daemon=True).start()

    def reset_popup_flag(self, kind: Optional[str] = None):
        """Allow a new popup for the next incident. If kind is None, reset all kinds."""
        with self._popup_lock:
            if kind is None:
                self._incident_flags.clear()
            else:
                self._incident_flags.pop(kind, None)

    # -----------------------------
    # Info popup (non-blocking)
    # -----------------------------
    @staticmethod
    def show_info_popup(title: str, message: str):
        """Non-blocking info popup (threaded). Falls back to console if Tk unavailable."""
        def _show():
            if not _HAS_TK:
                print(f"[INFO POPUP] {title}: {message}")
                return
            try:
                root = tk.Tk()
                root.withdraw()
                messagebox.showinfo(title, message)
                root.destroy()
            except Exception as e:
                print(f"[Info Popup Error] {e} | {title}: {message}", file=sys.stderr)

        threading.Thread(target=_show, daemon=True).start()

    # -----------------------------
    # Convenience combo (back-compat)
    # -----------------------------
    def alert(self, title: str, message: str, sound: bool = True):
        """Play sound (optional) and show a once-per-incident warning popup (legacy)."""
        if sound:
            self.play_sound()
        self._show_popup_once(title, message)

    # -----------------------------
    # Unified notify API (NEW)
    # -----------------------------
    def notify(
        self,
        message: str,
        level: str = "info",                 # "info" | "warning" | "error"
        sound: Optional[Union[bool, str, Tuple[int, int]]] = None,
        *,
        kind: Optional[str] = None,           # incident key; e.g., "eye_break", "posture"
        title_override: Optional[str] = None,
    ) -> None:
        """
        HealthAssistant-friendly API.
        - `level` controls popup title and (optionally) sound intensity.
        - `sound` can be: True/False, a path to WAV, or (frequency, duration_ms) tuple.
        - `kind` ensures once-per-incident suppression per category.
        - Backoff uses global popup cooldown.
        """
        # Title per level
        titles = {
            "info": "Info",
            "warning": "Warning",
            "error": "Alert",
        }
        title = title_override or titles.get(level.lower(), "Info")

        # Sound behavior
        play = self.sound_enabled if sound is None else bool(sound)
        if isinstance(sound, str):
            # explicit wav path
            if play:
                self.play_sound(file=sound)
        elif isinstance(sound, tuple) and len(sound) == 2:
            if play:
                freq, dur = sound
                self.play_sound(frequency=int(freq), duration_ms=int(dur))
        else:
            if play:
                self.play_sound()

        # Popup
        self._show_popup_once(title, message, kind=kind)

    # -----------------------------
    # Runtime toggles
    # -----------------------------
    def set_sound_enabled(self, enabled: bool):
        self.sound_enabled = bool(enabled)

    def set_popup_enabled(self, enabled: bool):
        self.popup_enabled = bool(enabled)
