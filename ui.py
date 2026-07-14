# ui.py
# Upgraded HUD: clear layout, status badge, gauges, progress bars, helpful hints,
# and HealthAssistant suggestions panel + signal flags.

import cv2
import time
import math
from typing import List, Tuple, Optional

def human_seconds(seconds: int) -> str:
    """Converts seconds to a human-readable string (HH:MM:SS)."""
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"

class HUDRenderer:
    """Renders the Heads-Up Display (HUD) overlay on the video frame."""

    def __init__(self, config):
        self.cfg = config
        self.last_fps_time = time.time()
        self.frame_count = 0
        self.fps = 0.0
        # cached colors
        self.COL_BG = (20, 20, 20)
        self.COL_PANEL = (30, 30, 30)
        self.COL_TEXT = (230, 230, 230)
        self.COL_MUTED = (160, 160, 160)
        self.COL_ACCENT = (0, 200, 255)
        self.COL_OK = (40, 200, 90)
        self.COL_WARN = (0, 170, 255)
        self.COL_BAD = (0, 0, 255)
        self.COL_FOCUS = (0, 200, 0)
        self.COL_DIST = (0, 0, 230)
        self.COL_FACE = (180, 180, 180)

    # -----------------------------
    # Internal helpers
    # -----------------------------
    def _update_fps(self):
        self.frame_count += 1
        elapsed = time.time() - self.last_fps_time
        if elapsed >= 1.0:
            self.fps = self.frame_count / elapsed
            self.frame_count = 0
            self.last_fps_time = time.time()

    def _panel(self, frame, x, y, w, h, alpha=0.45):
        """Draws a rounded, semi-transparent panel."""
        overlay = frame.copy()
        cv2.rectangle(overlay, (x, y), (x + w, y + h), self.COL_PANEL, -1)
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    def _pill(self, frame, text, x, y, bg, fg=(255, 255, 255)):
        """Status badge (rounded rect with text)."""
        pad_x, pad_y = 10, 8
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale, thick = 0.7, 2
        (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
        w, h = tw + pad_x * 2, th + pad_y * 2
        cv2.rectangle(frame, (x, y), (x + w, y + h), bg, -1, lineType=cv2.LINE_AA)
        cv2.putText(frame, text, (x + pad_x, y + h - pad_y),
                    font, scale, fg, thick, cv2.LINE_AA)

    def _label(self, frame, text, x, y, color=None, scale=0.6, thick=2):
        cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, color or self.COL_TEXT, thick, cv2.LINE_AA)

    def _progress_bar(self, frame, x, y, w, h, ratio, color_fill, color_bg=(60, 60, 60)):
        """Horizontal progress bar."""
        ratio = max(0.0, min(1.0, float(ratio)))
        cv2.rectangle(frame, (x, y), (x + w, y + h), color_bg, -1)
        cv2.rectangle(frame, (x, y), (x + int(w * ratio), y + h), color_fill, -1)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (90, 90, 90), 1)

    def _meter(self, frame, x, y, w, h, value, min_v, max_v, threshold=None,
               label="", fmt="{:.2f}", color=(200, 200, 200)):
        """
        Compact meter: numeric label + bar, with optional threshold tick.
        """
        # Header
        self._label(frame, f"{label}: " + (fmt.format(value) if value is not None else "--"),
                    x, y - 6, color=self.COL_TEXT, scale=0.55, thick=1)
        # Bar
        cv2.rectangle(frame, (x, y), (x + w, y + h), (60, 60, 60), -1)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (90, 90, 90), 1)
        # Fill
        if value is None:
            return
        rng = (max_v - min_v) if max_v != min_v else 1.0
        ratio = (value - min_v) / rng
        ratio = max(0.0, min(1.0, ratio))
        cv2.rectangle(frame, (x, y), (x + int(w * ratio), y + h), color, -1)

        # Threshold tick
        if threshold is not None:
            t_ratio = (threshold - min_v) / rng
            t_ratio = max(0.0, min(1.0, t_ratio))
            tx = x + int(w * t_ratio)
            cv2.line(frame, (tx, y - 1), (tx, y + h + 1), (180, 180, 180), 1)

    def _state_color(self, state):
        if state == "Focused":
            return self.COL_FOCUS
        if state == "Distracted":
            return self.COL_BAD
        return self.COL_FACE  # "No Face"

    def _chip(self, frame, text, x, y, bg_color, fg_color=(255,255,255)):
        """Small rounded chip with text."""
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale, thick = 0.5, 1
        (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
        pad_x, pad_y = 8, 6
        w, h = tw + 2*pad_x, th + 2*pad_y
        cv2.rectangle(frame, (x, y), (x + w, y + h), bg_color, -1, lineType=cv2.LINE_AA)
        cv2.putText(frame, text, (x + pad_x, y + h - pad_y), font, scale, fg_color, thick, cv2.LINE_AA)
        return w, h

    # -----------------------------
    # Public API
    # -----------------------------
    def render(
        self, frame,
        current_state: str,
        distracted_duration: int,
        session_start_time: float,
        sound_enabled: bool,
        popup_enabled: bool,
        ear: Optional[float],
        yaw: Optional[float],
        pitch: Optional[float],
        lighting_mean: Optional[float],
        total_focused: int,
        total_distracted: int,
        current_streak: int = 0,
        longest_streak: int = 0,
        *,
        # NEW: diagnostics from detector (optional)
        eyes_closed_flag: Optional[bool] = None,
        head_away_flag: Optional[bool] = None,
        center_flag: Optional[bool] = None,
        # NEW: suggestions from HealthAssistant
        recent_suggestions: Optional[List[Tuple[float, str]]] = None,
    ):
        """Draw all HUD elements on the frame."""
        self._update_fps()
        h, w = frame.shape[:2]

        # Main top panel
        panel_h = 260
        self._panel(frame, 8, 8, w - 16, panel_h)

        # --- Left: Status & timers ---
        status_x, status_y = 22, 36
        self._pill(frame, f"Status: {current_state}", status_x, status_y - 26,
                   self._state_color(current_state))

        # Distraction timer + Session timer
        self._label(frame, f"Distraction: {int(distracted_duration)}s", status_x, status_y + 18, self.COL_WARN, 0.7, 2)
        total_elapsed = max(0, int(time.time() - session_start_time))
        self._label(frame, f"Session: {human_seconds(total_elapsed)}",
                    status_x, status_y + 46, self.COL_TEXT, 0.7, 2)

        # Streaks
        self._label(frame, f"Current Streak: {current_streak}s", status_x, status_y + 74, self.COL_ACCENT, 0.6, 2)
        self._label(frame, f"Longest Streak: {longest_streak}s", status_x, status_y + 98, self.COL_ACCENT, 0.6, 2)

        # Totals
        self._label(frame, f"Focused: {total_focused}s", status_x, status_y + 126, self.COL_FOCUS, 0.6, 2)
        self._label(frame, f"Distracted: {total_distracted}s", status_x + 180, status_y + 126, self.COL_DIST, 0.6, 2)

        # Sound / Popups / FPS
        sound_txt = "ON" if sound_enabled else "OFF"
        popup_txt = "ON" if popup_enabled else "OFF"
        self._label(frame, f"Sound [S]: {sound_txt}",
                    w - 270, status_y + 18, self.COL_OK if sound_enabled else self.COL_BAD, 0.6, 2)
        self._label(frame, f"Popups [P]: {popup_txt}",
                    w - 270, status_y + 44, self.COL_OK if popup_enabled else self.COL_BAD, 0.6, 2)
        self._label(frame, f"FPS: {self.fps:.1f}", w - 270, status_y + 70, self.COL_TEXT, 0.7, 2)

        # --- Right: Gauges (EAR / yaw / pitch / lighting) ---
        # Fetch thresholds from config (fallbacks for safety)
        ear_thr = float(getattr(self.cfg, "EAR_THRESHOLD", 0.22))
        yaw_thr = float(getattr(self.cfg, "HEAD_ANGLE_YAW_THRESHOLD", 20.0))
        pitch_thr = float(getattr(self.cfg, "HEAD_ANGLE_PITCH_THRESHOLD", 15.0))
        light_thr = float(getattr(self.cfg, "LIGHTING_BRIGHTNESS_THRESHOLD", 50))

        gauge_x = 22
        gauge_base_y = status_y + 148
        g_w, g_h, g_gap = w - 44, 14, 16

        # Session progress bar (focus ratio)
        denom = (total_focused + total_distracted) or 1
        session_ratio = min(1.0, total_focused / denom)
        self._label(frame, "Focus Ratio", gauge_x, gauge_base_y - 4, self.COL_TEXT, 0.55, 1)
        self._progress_bar(frame, gauge_x, gauge_base_y + 2, g_w, g_h, session_ratio, self.COL_FOCUS)

        # EAR meter (value small ~0.15-0.4)
        ear_color = self.COL_OK if (ear is not None and ear >= ear_thr) else self.COL_BAD
        self._meter(frame, gauge_x, gauge_base_y + g_gap + 2, g_w, g_h,
                    value=ear if ear is not None else 0.0,
                    min_v=0.0, max_v=0.45, threshold=ear_thr,
                    label="EAR", fmt="{:.3f}", color=ear_color)

        # Yaw meter (abs degrees; smaller is better)
        yaw_abs = abs(yaw) if yaw is not None else 0.0
        yaw_color = self.COL_OK if yaw_abs <= yaw_thr else self.COL_BAD
        self._meter(frame, gauge_x, gauge_base_y + 2 * g_gap + 2, g_w, g_h,
                    value=yaw_abs, min_v=0, max_v=60, threshold=yaw_thr,
                    label="Yaw |deg|", fmt="{:.1f}", color=yaw_color)

        # Pitch meter
        pitch_abs = abs(pitch) if pitch is not None else 0.0
        pitch_color = self.COL_OK if pitch_abs <= pitch_thr else self.COL_BAD
        self._meter(frame, gauge_x, gauge_base_y + 3 * g_gap + 2, g_w, g_h,
                    value=pitch_abs, min_v=0, max_v=60, threshold=pitch_thr,
                    label="Pitch |deg|", fmt="{:.1f}", color=pitch_color)

        # Lighting meter
        light_val = float(lighting_mean or 0)
        light_color = self.COL_OK if light_val >= light_thr else self.COL_WARN
        self._meter(frame, gauge_x, gauge_base_y + 4 * g_gap + 2, g_w, g_h,
            value=light_val, min_v=0, max_v=255,
            threshold=light_thr, label="Lighting", fmt="{:.0f}", color=light_color)

        # --- Diagnostics chips (right-top corner)
        chip_x = w - 12
        chip_y = 12
        if eyes_closed_flag is not None:
            txt = "Eyes: CLOSED" if eyes_closed_flag else "Eyes: OK"
            cw, ch = self._chip(frame, txt, chip_x - 140, chip_y, self.COL_BAD if eyes_closed_flag else self.COL_OK)
            chip_y += ch + 6
        if head_away_flag is not None:
            txt = "Head: AWAY" if head_away_flag else "Head: OK"
            cw, ch = self._chip(frame, txt, chip_x - 140, chip_y, self.COL_BAD if head_away_flag else self.COL_OK)
            chip_y += ch + 6
        if center_flag is not None:
            txt = "Center: OFF" if center_flag else "Center: OK"
            cw, ch = self._chip(frame, txt, chip_x - 140, chip_y, self.COL_WARN if center_flag else self.COL_OK)
            chip_y += ch + 6

        # --- HealthAssistant suggestions panel (bottom-left)
        if recent_suggestions:
            panel_h2 = min(100, 22 + 22 * len(recent_suggestions))
            self._panel(frame, 8, h - panel_h2 - 8, min(520, w - 16), panel_h2)
            self._label(frame, "Tips:", 18, h - panel_h2 + 16, self.COL_ACCENT, 0.6, 2)
            ytxt = h - panel_h2 + 38
            shown = 0
            for ts, msg in list(recent_suggestions)[-4:][::-1]:  # show up to last 4, newest first
                self._label(frame, f"• {msg}", 18, ytxt, self.COL_TEXT, 0.55, 1)
                ytxt += 20
                shown += 1
                if shown >= 4:
                    break

        # --- Controls hint (bottom) ---
        hint = "Controls: S sound | P popup | R reset | Space pause | M switch mode | Q quit"
        cv2.putText(frame, hint, (12, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.COL_MUTED, 1, cv2.LINE_AA)

        return frame
