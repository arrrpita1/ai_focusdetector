# main.py (enhanced) - DAiSEE LSTM integration
import os
import cv2
import time
import pickle
import numpy as np
import pandas as pd
from datetime import datetime

from config import Config
from detector import DistractionMonitor
from alerts import AlertSystem
from ui import HUDRenderer
from logger import FocusLogger

# Health Assistant
try:
    from health import HealthAssistant, HealthAssistantConfig
    _HAS_HEALTH = True
except Exception:
    _HAS_HEALTH = False
    HealthAssistant = None
    HealthAssistantConfig = None

# --------------------------------------
# Helper: pretty seconds
# --------------------------------------
def human_seconds(seconds: int) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"

# --------------------------------------
# Focus Tracker App
# --------------------------------------
class FocusApp:
    def __init__(self):
        # Config & modules
        self.cfg = Config
        self.monitor = DistractionMonitor(self.cfg)
        self.alerts = AlertSystem.from_config(self.cfg) if hasattr(AlertSystem, 'from_config') else AlertSystem(self.cfg.SOUND_ENABLED, self.cfg.POPUP_ENABLED)
        self.hud = HUDRenderer(self.cfg)
        if self.cfg.USE_MONGODB:
            self.logger = FocusLogger.from_config(self.cfg)
        else:
            self.logger = FocusLogger(
                self.cfg.LOG_FILENAME,
                self.cfg.SUMMARY_IMAGE_PATH,
                self.cfg.TRENDS_IMAGE_PATH
            )

        # HealthAssistant (optional)
        if _HAS_HEALTH and getattr(self.cfg, 'ENABLE_HEALTH_REMINDERS', True):
            try:
                if hasattr(HealthAssistantConfig, 'from_app_config'):
                    ha_cfg = HealthAssistantConfig.from_app_config(self.cfg)
                else:
                    ha_cfg = HealthAssistantConfig()
                self.health = HealthAssistant(ha_cfg, alert_system=self.alerts, logger=self.logger)
            except Exception:
                self.health = None
        else:
            self.health = None

        # State
        self.running = True
        self.paused = False
        self.session_start = time.time()
        self.last_logged_second = -1
        self.distraction_continuous_start = None
        self.last_lighting_warning = 0
        self.current_streak = 0
        self.longest_streak = 0
        self.streak_start_time = None
        self.last_trend_save = time.time()

        # Blink detection (simple heuristic)
        self._prev_ear = None
        self._ear_below = False
        self._last_blink_ts = 0.0
        self._blink_refractory_s = 0.2  # ignore multiple crossings within 200ms

        # Camera
        self.cap = cv2.VideoCapture(self.cfg.CAMERA_INDEX)
        if not self.cap.isOpened():
            print("[ERR] Could not open camera.")
            self.running = False
            return
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.FRAME_HEIGHT)
        print("[INFO] FocusApp started. Press 'q' to quit, 'space' to pause.")

        # --- Load DAiSEE LSTM model (if present) -----------------
        try:
            model_path = getattr(self.cfg, 'DAISEE_MODEL_PATH', 'daisee_lstm.pkl')
            if os.path.exists(model_path):
                with open(model_path, 'rb') as f:
                    self.daisee_model = pickle.load(f)
                # default labels used in many DAiSEE setups; change if your model uses different mapping
                self.engagement_labels = getattr(self.cfg, 'DAISEE_LABELS', ['Very Low', 'Low', 'High', 'Very High'])
                print(f"[INFO] DAiSEE model loaded from {model_path}")
            else:
                self.daisee_model = None
                self.engagement_labels = []
                print(f"[WARN] DAISEE model not found at {model_path} — continuing without engagement predictions.")
        except Exception as e:
            self.daisee_model = None
            self.engagement_labels = []
            print(f"[WARN] Could not load DAiSEE model: {e}")

    # --------------------------------------
    # Main loop
    # --------------------------------------
    def run(self):
        prev_state = "Focused"
        while self.running:
            if self.paused:
                key = cv2.waitKey(50) & 0xFF
                if key != 255:
                    self._handle_key_event(key)
                continue

            ret, frame = self.cap.read()
            if not ret:
                print("[ERR] Camera read failed. Exiting loop.")
                break
            frame = cv2.flip(frame, 1)

            display_frame, state, ear, yaw, pitch, lighting_mean = self.monitor.process_frame(frame)
            now = time.time()

            # --- Predict engagement using DAiSEE model ---
            engagement_label = self._predict_engagement(frame)

            self._update_focus_streaks(state, now)
            self._update_distraction_timer(state, now)
            self._check_lighting(lighting_mean, now)

            # --- HealthAssistant update (if present) -----------------------
            blink_delta = self._estimate_blink_delta(ear, now)
            if self.health is not None:
                try:
                    self.health.update(
                        ear=ear,
                        lighting_mean=lighting_mean,
                        yaw_deg=yaw,
                        pitch_deg=pitch,
                        status=("FOCUSED" if state == "Focused" else ("NO_FACE" if state == "No Face" else "DISTRACTED")),
                        blink_count_delta=blink_delta,
                        now_ts=now,
                    )
                except Exception as e:
                    # Keep app running even if HA errors
                    print(f"[WARN] HealthAssistant.update failed: {e}")

            # --- Logging ----------------------------------------------------
            self._log_metrics(state, ear, yaw, pitch, lighting_mean, now, engagement=engagement_label)

            total_focused, total_distracted = self._get_cumulative_totals(now)

            # Periodic trend save
            if now - self.last_trend_save > getattr(self.cfg, 'TREND_SAVE_INTERVAL', 60):
                self._auto_save_trends()
                self.last_trend_save = now

            # HUD overlay
            if self.cfg.SHOW_HUD:
                display_frame = self.hud.render(
                    display_frame,
                    state,
                    self._continuous_distraction(now),
                    self.session_start,
                    self.alerts.sound_enabled,
                    self.alerts.popup_enabled,
                    ear, yaw, pitch, lighting_mean,
                    total_focused, total_distracted,
                    self.current_streak, self.longest_streak,
                    # Diagnostics (approximate)
                    eyes_closed_flag=(ear is not None and ear < float(getattr(self.cfg, 'EAR_THRESHOLD', 0.18))),
                    head_away_flag=(abs(yaw or 0.0) > float(getattr(self.cfg, 'HEAD_ANGLE_YAW_THRESHOLD', 25.0)) or \
                                    abs(pitch or 0.0) > float(getattr(self.cfg, 'HEAD_ANGLE_PITCH_THRESHOLD', 20.0))),
                    center_flag=None,  # center flag is internal in detector; expose later if needed
                    # Health tips
                    recent_suggestions=(self.health.get_recent_suggestions() if self.health else None)
                )

            # Overlay engagement label (if available)
            if engagement_label:
                cv2.putText(display_frame, f"Engagement: {engagement_label}",
                            (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

            cv2.imshow("Focus Tracker", display_frame)
            key = cv2.waitKey(1) & 0xFF
            if key != 255:
                self._handle_key_event(key)

            # Reset incident flags when refocusing
            if prev_state != state and state == "Focused":
                try:
                    if hasattr(self.alerts, 'reset_popup_flag'):
                        self.alerts.reset_popup_flag()
                except Exception:
                    pass
            prev_state = state

    # --------------------------------------
    # Internals
    # --------------------------------------
    def _predict_engagement(self, frame):
        """Use the loaded DAiSEE LSTM model to predict engagement level for the given frame.

        NOTE: LSTMs expect temporal sequences. If your model requires sequences of frames or precomputed
        features, replace this simple per-frame wrapper with the correct sequence creation logic.
        """
        if getattr(self, 'daisee_model', None) is None:
            return None

        try:
            # Basic placeholder preprocessing: convert to grayscale, resize and flatten.
            # Replace with your actual feature extractor / temporal sequence builder.
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            resized = cv2.resize(gray, (64, 64))
            features = resized.flatten() / 255.0

            # If your LSTM expects a temporal sequence, create a dummy timestep axis.
            # Typical LSTM shape: (batch, timesteps, features)
            sequence = np.expand_dims(features, axis=0)  # (1, features)

            # Many sklearn wrappers expect 2D; keras LSTM expects 3D. Try flexible predict handling.
            try:
                pred = self.daisee_model.predict(sequence)
            except Exception:
                # try 3D reshape (1, timesteps, 1)
                try:
                    seq3 = sequence.reshape((1, sequence.shape[1], 1))
                    pred = self.daisee_model.predict(seq3)
                except Exception as e:
                    raise e

            # Interpret prediction
            if isinstance(pred, (list, tuple)):
                pred = np.array(pred)
            pred_arr = np.array(pred)

            # If probabilities or logits per class
            if pred_arr.ndim > 0 and pred_arr.size > 1 and pred_arr.shape[-1] > 1:
                idx = int(np.argmax(pred_arr, axis=-1).flatten()[0])
            else:
                # assume single scalar class output
                idx = int(pred_arr.flatten()[0])

            return self.engagement_labels[idx] if 0 <= idx < len(self.engagement_labels) else str(idx)
        except Exception as e:
            # don't spam logs; warn once per error occurrence
            print(f"[WARN] Engagement prediction failed: {e}")
            return None

    def _estimate_blink_delta(self, ear, now_ts) -> int:
        """Very light blink detector based on EAR threshold crossing with refractory period.
        Increment a blink when EAR falls below (threshold-0.015) and then rises above threshold.
        """
        if ear is None:
            return 0
        thr = float(getattr(self.cfg, 'EAR_THRESHOLD', 0.18))
        low_thr = max(0.0, thr - 0.015)
        delta = 0
        if not self._ear_below and ear < low_thr:
            # start of potential blink
            self._ear_below = True
            self._last_blink_ts = now_ts
        elif self._ear_below and ear >= thr:
            # completed blink
            if (now_ts - self._last_blink_ts) >= self._blink_refractory_s:
                delta = 1
            self._ear_below = False
        self._prev_ear = ear
        return delta

    def _update_focus_streaks(self, state, now):
        if state == "Focused":
            if self.streak_start_time is None:
                self.streak_start_time = now
            self.current_streak = int(now - self.streak_start_time)
            if self.current_streak > self.longest_streak:
                self.longest_streak = self.current_streak
        else:
            self.streak_start_time = None
            self.current_streak = 0

    def _update_distraction_timer(self, state, now):
        if state != "Focused" and self.distraction_continuous_start is None:
            self.distraction_continuous_start = now
        elif state == "Focused":
            self.distraction_continuous_start = None
            try:
                if hasattr(self.alerts, 'reset_popup_flag'):
                    self.alerts.reset_popup_flag()
            except Exception:
                pass

        # Popup (soft) alert
        if self._continuous_distraction(now) >= self.cfg.POPUP_ALERT_SECONDS:
            if hasattr(self.alerts, 'show_popup_once'):
                self.alerts.show_popup_once(
                    "Focus Alert",
                    f"You've been distracted for over {self.cfg.POPUP_ALERT_SECONDS} seconds."
                )
        # Sound (hard) alert
        if self._continuous_distraction(now) >= self.cfg.SOUND_ALERT_SECONDS:
            self.alerts.play_sound()

    def _continuous_distraction(self, now):
        return int(now - self.distraction_continuous_start) if self.distraction_continuous_start else 0

    def _check_lighting(self, lighting_mean, now):
        if lighting_mean < self.cfg.LIGHTING_BRIGHTNESS_THRESHOLD and \
           (now - self.last_lighting_warning) > self.cfg.LIGHTING_COOLDOWN_SECONDS:
            self.last_lighting_warning = now
            if hasattr(self.alerts, 'show_info_popup'):
                self.alerts.show_info_popup(
                    "Lighting Warning",
                    "Environment too dark! Increase brightness."
                )

    def _log_metrics(self, state, ear, yaw, pitch, lighting_mean, now, engagement=None):
        # record state transitions for session summary
        self.monitor.record_state_change(state)

        # per-second CSV log
        sec_now = int(now - self.session_start)
        if sec_now != self.last_logged_second:
            duration = int(now - self.monitor.state_start_time)
            # MongoDB logging is handled by the logger class
            try:
                # Try to log with engagement field (many loggers accept extra kwargs)
                self.logger.log_entry(
                    timestamp=now,
                    status=state,
                    duration_s=duration,
                    ear=ear,
                    yaw=yaw,
                    pitch=pitch,
                    lighting_mean=lighting_mean,
                    current_streak=self.current_streak,
                    longest_streak=self.longest_streak,
                    engagement=engagement
                )
            except TypeError:
                # Fallback if logger doesn't accept engagement kwarg
                try:
                    self.logger.log_entry(
                        timestamp=now,
                        status=state,
                        duration_s=duration,
                        ear=ear,
                        yaw=yaw,
                        pitch=pitch,
                        lighting_mean=lighting_mean,
                        current_streak=self.current_streak,
                        longest_streak=self.longest_streak
                    )
                except Exception as e:
                    print(f"[WARN] Logger.log_entry failed: {e}")
            except Exception as e:
                print(f"[WARN] Logger.log_entry failed: {e}")
            self.last_logged_second = sec_now

    def _get_cumulative_totals(self, now):
        temp_records = self.monitor.per_state_records.copy()
        temp_records.append({
            "status": self.monitor.last_state,
            "duration_sec": int(now - self.monitor.state_start_time)
        })
        focused = sum(r["duration_sec"] for r in temp_records if r["status"] == "Focused")
        distracted = sum(r["duration_sec"] for r in temp_records if r["status"] != "Focused")
        return focused, distracted

    def _auto_save_trends(self):
        # Trend saving is now handled by MongoDB logger
        # No CSV file to read from anymore
        pass

    def _handle_key_event(self, key):
        if key == ord('q'):
            self.running = False
        elif key == ord('s'):
            self.alerts.sound_enabled = not self.alerts.sound_enabled
            print(f"[INFO] Sound {'ON' if self.alerts.sound_enabled else 'OFF'}")
        elif key == ord('p'):
            self.alerts.popup_enabled = not self.alerts.popup_enabled
            print(f"[INFO] Popups {'ON' if self.alerts.popup_enabled else 'OFF'}")
        elif key == ord('r'):
            self._reset_session()
        elif key == 32:  # Space
            self.paused = not self.paused
            print(f"[INFO] Session {'Paused' if self.paused else 'Resumed'}")

    def _reset_session(self):
        print("[INFO] Session reset.")
        self.monitor.per_state_records.clear()
        self.monitor.last_state = "Focused"
        self.monitor.state_start_time = time.time()
        self.session_start = time.time()
        self.last_logged_second = -1
        self.distraction_continuous_start = None
        self.current_streak = 0
        self.longest_streak = 0
        self.streak_start_time = None
        if self.health:
            self.health.reset()

    def _ask_user_confirmation(self, prompt: str) -> bool:
        """Ask user for confirmation (y/n) and return True if confirmed."""
        while True:
            try:
                response = input(f"{prompt} (y/n): ").strip().lower()
                if response in ['y', 'yes']:
                    return True
                elif response in ['n', 'no']:
                    return False
                else:
                    print("Please enter 'y' for yes or 'n' for no.")
            except (EOFError, KeyboardInterrupt):
                print("\nOperation cancelled.")
                return False

    def _cleanup_and_exit(self):
        # finalize state block
        self.monitor.record_state_change("Exited")
        self.monitor.finalize_records()

        now = time.time()
        total_session = int(now - self.session_start)
        focused, distracted = self._get_cumulative_totals(now)
        focus_percent = (focused / total_session * 100) if total_session > 0 else 0.0

        # Console summary
        print("\n" + "=" * 60)
        print("🎯 SESSION COMPLETE")
        print("=" * 60)
        print(f"⏱  Total:      {human_seconds(total_session)}")
        print(f"✅ Focused:    {human_seconds(focused)}  ({focus_percent:.1f}%)")
        print(f"❌ Distracted: {human_seconds(distracted)}  ({100 - focus_percent:.1f}%)")
        print(f"🔥 Longest Focus Streak: {self.longest_streak}s")

        rating = (
            "🌟 EXCELLENT" if focus_percent >= 90 else
            "⭐ GOOD" if focus_percent >= 75 else
            "📊 AVERAGE" if focus_percent >= 50 else
            "⚠️  NEEDS IMPROVEMENT"
        )
        print(f"\n🏆 PERFORMANCE RATING: {rating}")

        # Visual summaries (optional)
        try:
            try:
                from visual_summary import VisualSessionSummary  # make sure visual_summary.py exists
                vs = VisualSessionSummary()
                if self._ask_user_confirmation("Save visual session summaries?"):
                    paths = vs.create_from_records(
                        per_state_records=self.monitor.per_state_records,
                        longest_focus_streak=self.longest_streak,
                        save_dir="."
                    )
                    dash = paths.get("dashboard")
                    if dash and os.name == "nt" and os.path.exists(dash):
                        os.startfile(dash)
                    print(f"[INFO] Visual summaries saved: {paths}")
                else:
                    print("[INFO] Visual summaries not saved (user declined).")
            except ImportError:
                print("[WARN] visual_summary.py not found — skipping visual images.")
        except Exception as e:
            print(f"[WARN] Could not create visual summary: {e}")

        # Clean up
        self.cap.release()
        cv2.destroyAllWindows()
        print("=" * 60 + "\n")

# --------------------------------------
# Entry
# --------------------------------------
if __name__ == "__main__":
    app = FocusApp()
    try:
        app.run()
    except KeyboardInterrupt:
        print("\n[INFO] KeyboardInterrupt received.")
    finally:
        app._cleanup_and_exit()
