# final.py
# Focus tracker with manual heuristic emotion detection (no DAISSE model)
import os
import cv2
import time
import pandas as pd
import threading
import queue
from datetime import datetime
import pickle
import numpy as np
import torch
import torch.nn as nn
from collections import deque

from config import Config
from detector import DistractionMonitor
from alerts import AlertSystem
from ui import HUDRenderer
from logger import FocusLogger
from real_time_graphs import RealTimeGraphManager
from graph_display import SideBySideDisplay

# ------------------------------
# Utility helpers for emotions
# ------------------------------
def softmax(x):
    e = np.exp(np.array(x) - np.max(x))
    return e / e.sum()

def clamp01(x):
    return max(0.0, min(1.0, x))

# ------------------------------
# Main App
# ------------------------------
class FocusTrackerWithSideBySide:
    """Enhanced Focus Tracker with heuristic emotion detection (no external model)."""

    def __init__(self):
        # --- Config & modules ---
        self.cfg = Config
        self.monitor = DistractionMonitor(self.cfg)
        self.alerts = AlertSystem(self.cfg.SOUND_ENABLED, self.cfg.POPUP_ENABLED)
        self.hud = HUDRenderer(self.cfg)
        self.logger = FocusLogger.from_config(self.cfg)

        # Real-time graphs
        self.graph_manager = RealTimeGraphManager(max_data_points=300)
        self.side_by_side_display = None

        # --- Heuristic Emotion Detection state ---
        # sliding window parameters
        self.WIN_S = int(getattr(self.cfg, "EMOTION_WINDOW_S", 6))          # seconds of data to aggregate
        self.EST_FPS = int(getattr(self.cfg, "EST_FPS", 10))               # estimated effective FPS for window sizing
        self.WIN_FRAMES = max(6, self.WIN_S * self.EST_FPS)

        # rolling buffers
        self.buf_head_angles = deque(maxlen=self.WIN_FRAMES)   # abs(yaw)+abs(pitch)
        self.buf_blinks = deque(maxlen=self.WIN_FRAMES)       # 0/1 blink events per frame
        self.buf_motion = deque(maxlen=self.WIN_FRAMES)       # frame-diff energy
        self.buf_fix_disp = deque(maxlen=self.WIN_FRAMES)     # approximation to fixation dispersion (head angle diffs)
        self.prev_gray = None
        self.prev_ear = None
        self._ear_below = False
        self._last_blink_ts = 0.0
        self._blink_refractory_s = 0.2

        # emotion outputs
        self.emotion_labels = ['Engagement', 'Confusion', 'Boredom', 'Frustration']
        self.emotion_probs = np.array([0.0, 0.0, 0.0, 0.0])
        self.emotion_label = "N/A"
        self.emotion_confidence = 0.0
        self.emotion_smooth_alpha = float(getattr(self.cfg, "EMOTION_SMOOTH_ALPHA", 0.35))

        # --- State ---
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
        self.display_mode = getattr(self.cfg, "DISPLAY_MODE", "overlay")  # "overlay" or "side_by_side"

        # Thread-safe communication
        self.frame_queue = queue.Queue(maxsize=1)
        self.gui_ready = threading.Event()

        # --- Camera ---
        self.cap = cv2.VideoCapture(self.cfg.CAMERA_INDEX)
        if not self.cap.isOpened():
            print("[ERROR] Could not open camera.")
            self.running = False
            return
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.FRAME_HEIGHT)

        # Side-by-side display (Tk + Matplotlib) if selected
        if self.display_mode == "side_by_side":
            self._init_side_by_side_display()

        print("[INFO] Focus Tracker started.")
        print(f"[INFO] Display mode: {self.display_mode}")
        print("[INFO] Keys: q=quit | m=toggle display | s=toggle sound | p=toggle popups | r=reset | space=pause")

    # ------------------------------
    # Bootstrap display
    # ------------------------------
    def _init_side_by_side_display(self):
        self.side_by_side_display = SideBySideDisplay(self.cfg, self.graph_manager)

    # ------------------------------
    # Heuristic Emotion Detector
    # ------------------------------
    def _detect_blink_event(self, ear, now_ts):
        """Light blink detector using EAR threshold crossing with refractory period."""
        if ear is None:
            return 0
        thr = float(getattr(self.cfg, 'EAR_THRESHOLD', 0.18))
        low_thr = max(0.0, thr - 0.015)
        blink = 0
        if not self._ear_below and ear < low_thr:
            # start of potential blink
            self._ear_below = True
            self._last_blink_ts = now_ts
        elif self._ear_below and ear >= thr:
            # completed blink
            if (now_ts - self._last_blink_ts) >= self._blink_refractory_s:
                blink = 1
            self._ear_below = False
        self.prev_ear = ear
        return blink

    def _compute_frame_diff_energy(self, gray):
        """Simple frame-diff energy measure; normalized later when aggregating."""
        if self.prev_gray is None:
            self.prev_gray = gray
            return 0.0
        diff = cv2.absdiff(self.prev_gray, gray)
        energy = float(np.sum(diff)) / (diff.shape[0] * diff.shape[1])  # average pixel diff
        self.prev_gray = gray
        return energy

    def _aggregate_and_score_emotion(self, state):
        """Aggregate features from buffers and compute 4 emotion scores using heuristics, returning probabilities."""
        if len(self.buf_head_angles) < max(3, int(self.WIN_FRAMES * 0.3)):
            # not enough data yet — return previous probs softly decayed
            return self.emotion_probs * 0.98

        # Aggregated features
        blink_count = float(sum(self.buf_blinks))
        window_seconds = max(1.0, float(self.WIN_S))
        blink_rate = (blink_count / window_seconds) * 60.0  # blinks per minute

        avg_head_angle = float(np.mean(self.buf_head_angles))
        head_angle_var = float(np.var(self.buf_head_angles))
        head_turn_fraction = float(sum(1 for x in self.buf_head_angles if x > float(getattr(self.cfg, 'HEAD_ANGLE_THRESHOLD', 20.0)))) / len(self.buf_head_angles)

        motion_avg = float(np.mean(self.buf_motion))
        # normalize expected motion range: you may tune this clipping value per environment
        motion_norm = clamp01(motion_avg / float(getattr(self.cfg, 'EMOTION_MOTION_CLIP', 30.0)))

        # fixation stability approx: low variance in head angle => stable fixation
        fixation_stability = clamp01(1.0 - (head_angle_var / float(getattr(self.cfg, 'EMOTION_HEAD_VAR_CLIP', 400.0))))

        # blinkness scoring: ideal blink range around 10-20 bpm
        def blinkness_score(rate):
            # triangular triangular membership with peak at 15 bpm, base at [6, 25]
            low, peak, high = 6.0, 15.0, 25.0
            if rate <= low or rate >= high:
                return 0.0
            if rate <= peak:
                return (rate - low) / (peak - low)
            return (high - rate) / (high - peak)

        ideal_blinkness = clamp01(blinkness_score(blink_rate))
        very_low_blink = 1.0 if blink_rate < 6.0 else 0.0
        high_blink = 1.0 if blink_rate > 25.0 else 0.0

        # head spikes: fraction of frames with quick changes (approx using moving diffs)
        diffs = np.diff(np.array(self.buf_head_angles))
        if diffs.size > 0:
            spikes = float(np.sum(np.abs(diffs) > float(getattr(self.cfg, 'EMOTION_HEAD_SPIKE_THR', 12.0)))) / len(diffs)
        else:
            spikes = 0.0

        # Now heuristic scoring (raw)
        # weights are tunable; these are reasonable starting points
        w = {}
        # Engagement weights
        w['e_state'] = 2.0
        w['e_fix'] = 1.5
        w['e_head'] = 1.0
        w['e_blink'] = 0.8
        w['e_motion'] = -0.7

        # Confusion weights
        w['c_var'] = 1.6
        w['c_rapid_fix'] = 1.2
        w['c_blink'] = 0.8
        w['c_fixlow'] = 1.0

        # Boredom weights
        w['b_headaway'] = 1.6
        w['b_verylowblink'] = 1.4
        w['b_lowmotion'] = 1.0
        w['b_fixsub'] = -0.5

        # Frustration weights
        w['f_motion'] = 1.6
        w['f_blinkhigh'] = 1.2
        w['f_instability'] = 1.0
        w['f_spikes'] = 1.0

        # Normalize head angle into 0..1 with assumed max 60 deg
        norm_head_angle = clamp01(avg_head_angle / 60.0)
        norm_head_var = clamp01(head_angle_var / float(getattr(self.cfg, 'EMOTION_HEAD_VAR_CLIP', 400.0)))

        # Raw score computations
        S_eng = 0.0
        S_eng += w['e_state'] * (1.0 if state == "Focused" else 0.0)
        S_eng += w['e_fix'] * fixation_stability
        S_eng += w['e_head'] * (1.0 - norm_head_angle)
        S_eng += w['e_blink'] * ideal_blinkness
        S_eng += w['e_motion'] * motion_norm

        S_conf = 0.0
        S_conf += w['c_var'] * norm_head_var
        S_conf += w['c_rapid_fix'] * (spikes)
        S_conf += w['c_blink'] * (0.5 if blink_rate > 12.0 and blink_rate <= 25.0 else 0.0)
        S_conf += w['c_fixlow'] * (1.0 - fixation_stability)

        S_bor = 0.0
        S_bor += w['b_headaway'] * head_turn_fraction
        S_bor += w['b_verylowblink'] * very_low_blink
        S_bor += w['b_lowmotion'] * (1.0 - motion_norm)
        S_bor += w['b_fixsub'] * (1.0 - fixation_stability)

        S_frs = 0.0
        S_frs += w['f_motion'] * motion_norm
        S_frs += w['f_blinkhigh'] * high_blink
        S_frs += w['f_instability'] * (1.0 - fixation_stability)
        S_frs += w['f_spikes'] * spikes

        raw = np.maximum([S_eng, S_conf, S_bor, S_frs], 0.0)

        # Softmax to probabilities
        probs = softmax(raw)

        # If poor lighting or no face, reduce confidence later (handled outside)
        return probs

    def _update_emotion(self, frame, ear, yaw, pitch, state, now_ts):
        """Main per-frame update for heuristic emotion detection."""
        # preprocess frame: grayscale small for motion
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        except Exception:
            gray = None

        # motion energy
        motion_energy = self._compute_frame_diff_energy(gray) if gray is not None else 0.0

        # blink event
        blink = self._detect_blink_event(ear, now_ts)

        # accumulate buffers
        head_angle_mag = float(abs(yaw or 0.0) + abs(pitch or 0.0))
        self.buf_head_angles.append(head_angle_mag)
        self.buf_blinks.append(blink)
        # motion energy might be small floats; keep the raw
        self.buf_motion.append(motion_energy)
        # fixation dispersion approximation: use local window variance of head_angle
        if len(self.buf_head_angles) >= 2:
            disp = float(np.var(np.array(self.buf_head_angles)))
        else:
            disp = 0.0
        self.buf_fix_disp.append(disp)

        # compute probabilities when buffer sufficiently filled
        probs_new = self._aggregate_and_score_emotion(state)

        # apply lighting and face checks (lower confidence)
        lighting_mean = getattr(self, "_last_lighting_mean", None)
        face_present = (state != "No Face")
        if lighting_mean is not None and lighting_mean < getattr(self.cfg, 'LIGHTING_BRIGHTNESS_THRESHOLD', 30):
            # reduce confidence if too dark
            probs_new = probs_new * 0.6

        if not face_present:
            probs_new = probs_new * 0.4  # strongly lower

        # smoothing
        self.emotion_probs = self.emotion_smooth_alpha * probs_new + (1.0 - self.emotion_smooth_alpha) * self.emotion_probs
        idx = int(np.argmax(self.emotion_probs))
        self.emotion_label = self.emotion_labels[idx]
        self.emotion_confidence = float(self.emotion_probs[idx])

    # ------------------------------
    # Main run
    # ------------------------------
    def run(self):
        if not self.running:
            return
        try:
            if self.display_mode == "side_by_side":
                self._run_side_by_side_mode()
            else:
                self._run_overlay_mode()
        except KeyboardInterrupt:
            print("\n[INFO] Interrupted by user.")
        finally:
            self._cleanup_and_exit()

    # ------------------------------
    # Side-by-side (Tk) mode
    # ------------------------------
    def _run_side_by_side_mode(self):
        if self.side_by_side_display is None:
            self._init_side_by_side_display()

        # Start camera processing in a separate thread
        camera_thread = threading.Thread(target=self._camera_processing_loop, daemon=True)
        camera_thread.start()

        # Run Tkinter mainloop in the main thread
        try:
            self.side_by_side_display.start_display_main_thread(self)
        except Exception as e:
            print(f"[ERROR] Tkinter display failed: {e}")
            self.running = False

    def _camera_processing_loop(self):
        """Camera processing loop that runs in a background thread."""
        while self.running:
            if self.paused:
                time.sleep(0.05)
                continue

            ret, frame = self.cap.read()
            if not ret:
                print("[ERROR] Camera read failed!")
                break

            frame = cv2.flip(frame, 1)

            # Process frame safely
            try:
                display_frame, state, ear, yaw, pitch, lighting = self.monitor.process_frame(frame)
            except Exception as e:
                print(f"[WARN] Frame processing error: {e}")
                continue

            # keep last lighting for emotion confidence adjustments
            self._last_lighting_mean = lighting

            now = time.time()
            # Update heuristic emotion detector
            try:
                self._update_emotion(frame, ear, yaw, pitch, state, now)
            except Exception as e:
                print(f"[WARN] Emotion detection error: {e}")

            # update other parts
            self._update_focus_streaks(state, now)
            self._update_distraction_timer(state, now)
            self._check_lighting(lighting, now)
            self._log_metrics(state, ear, yaw, pitch, lighting, now)

            # Display emotion label
            emotion_label = f"{self.emotion_label} ({self.emotion_confidence:.2f})"
            cv2.putText(display_frame, f"Emotion: {emotion_label}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            # Update graph data
            self.graph_manager.update_data(ear, yaw, pitch, lighting, state)

            # Send frame to GUI via thread-safe queue
            try:
                try:
                    self.frame_queue.get_nowait()
                except queue.Empty:
                    pass
                self.frame_queue.put(display_frame, timeout=0.1)
            except queue.Full:
                pass
            except Exception as e:
                print(f"[WARN] Frame queue error: {e}")

            # Periodic trend save
            if now - self.last_trend_save > self.cfg.TREND_SAVE_INTERVAL:
                self._save_trends_safely()
                self.last_trend_save = now

            # Small sleep to reduce CPU usage
            time.sleep(0.005)

    # ------------------------------
    # Overlay (OpenCV window) mode
    # ------------------------------
    def _run_overlay_mode(self):
        while self.running:
            if self.paused:
                key = cv2.waitKey(50) & 0xFF
                if key != 255:
                    self._handle_key_event(key)
                continue

            ret, frame = self.cap.read()
            if not ret:
                print("[ERROR] Camera read failed!")
                break

            frame = cv2.flip(frame, 1)

            try:
                display_frame, state, ear, yaw, pitch, lighting = self.monitor.process_frame(frame)
            except Exception as e:
                print(f"[WARN] Frame processing error: {e}")
                continue

            # keep last lighting for emotion confidence adjustments
            self._last_lighting_mean = lighting

            now = time.time()
            # Update heuristic emotion detector
            try:
                self._update_emotion(frame, ear, yaw, pitch, state, now)
            except Exception as e:
                print(f"[WARN] Emotion detection error: {e}")

            self._update_focus_streaks(state, now)
            self._update_distraction_timer(state, now)
            self._check_lighting(lighting, now)
            self._log_metrics(state, ear, yaw, pitch, lighting, now)

            total_focused, total_distracted = self._get_cumulative_totals(now)

            # Periodic trend save
            if now - self.last_trend_save > self.cfg.TREND_SAVE_INTERVAL:
                self._save_trends_safely()
                self.last_trend_save = now

            # HUD
            if self.cfg.SHOW_HUD:
                display_frame = self.hud.render(
                    display_frame, state, self._continuous_distraction(now),
                    self.session_start, self.alerts.sound_enabled,
                    self.alerts.popup_enabled, ear, yaw, pitch, lighting,
                    total_focused, total_distracted, self.current_streak, self.longest_streak
                )

            # Display emotion label
            emotion_label = f"{self.emotion_label} ({self.emotion_confidence:.2f})"
            cv2.putText(display_frame, f"Emotion: {emotion_label}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            # Show
            cv2.imshow("Focus Tracker", display_frame)
            key = cv2.waitKey(1) & 0xFF
            if key != 255:
                self._handle_key_event(key)

    # ------------------------------
    # Helpers (unchanged from your version)
    # ------------------------------
    def _poll_hotkeys_fallback(self):
        """When Tk owns focus, cv2.waitKey might not work—poll a tiny hidden cv2 window."""
        cv2.namedWindow("KeyPoll", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("KeyPoll", 1, 1)
        cv2.moveWindow("KeyPoll", -10, -10)  # off-screen
        key = cv2.waitKey(1) & 0xFF
        if key != 255:
            self._handle_key_event(key)
        # Do not destroy to avoid recreate cost; it’s tiny and hidden.

    def _update_focus_streaks(self, state, now):
        if state == "Focused":
            if self.streak_start_time is None:
                self.streak_start_time = now
            self.current_streak = int(now - self.streak_start_time)
            self.longest_streak = max(self.longest_streak, self.current_streak)
        else:
            self.streak_start_time = None
            self.current_streak = 0

    def _update_distraction_timer(self, state, now):
        if state != "Focused" and self.distraction_continuous_start is None:
            self.distraction_continuous_start = now
        elif state == "Focused":
            self.distraction_continuous_start = None
            self.alerts.reset_popup_flag()

        # Popup after configured seconds
        if self._continuous_distraction(now) >= self.cfg.POPUP_ALERT_SECONDS:
            self.alerts.show_popup_once(
                "Focus Alert",
                f"You've been distracted for over {self.cfg.POPUP_ALERT_SECONDS} seconds."
            )

        # Sound after configured seconds
        if self._continuous_distraction(now) >= self.cfg.SOUND_ALERT_SECONDS:
            self.alerts.play_sound()

    def _continuous_distraction(self, now):
        return int(now - self.distraction_continuous_start) if self.distraction_continuous_start else 0

    def _check_lighting(self, lighting_mean, now):
        if lighting_mean < self.cfg.LIGHTING_BRIGHTNESS_THRESHOLD and \
           (now - self.last_lighting_warning) > self.cfg.LIGHTING_COOLDOWN_SECONDS:
            self.last_lighting_warning = now
            self.alerts.show_info_popup(
                "Lighting Warning",
                "Environment too dark! Increase brightness."
            )

    def _log_metrics(self, state, ear, yaw, pitch, lighting, now):
        # Record state transitions
        self.monitor.record_state_change(state)

        # Log once per second
        sec_now = int(now - self.session_start)
        if sec_now != self.last_logged_second:
            duration = int(now - self.monitor.state_start_time)
            try:
                self.logger.log_entry(
                    now, state, duration, ear or 0.0, yaw or 0.0, pitch or 0.0,
                    lighting or 0.0, self.current_streak, self.longest_streak
                )
            except Exception as e:
                print(f"[WARN] Log error: {e}")
            self.last_logged_second = sec_now

    def _save_trends_safely(self):
        try:
            if os.path.exists(self.cfg.LOG_FILENAME):
                df = pd.read_csv(self.cfg.LOG_FILENAME)
                if not df.empty:
                    self.logger.save_trend_charts(df)
        except Exception as e:
            print(f"[WARN] Trend auto-save failed: {e}")

    def _get_cumulative_totals(self, now):
        temp_records = self.monitor.per_state_records.copy()
        temp_records.append({
            "status": self.monitor.last_state,
            "duration_sec": int(now - self.monitor.state_start_time)
        })
        focused = sum(r["duration_sec"] for r in temp_records if r["status"] == "Focused")
        distracted = sum(r["duration_sec"] for r in temp_records if r["status"] != "Focused")
        return focused, distracted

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
        elif key == ord('m'):
            self._toggle_display_mode()
        elif key == 32:  # space
            self.paused = not self.paused
            print(f"[INFO] {'Paused' if self.paused else 'Resumed'}")

    def _toggle_display_mode(self):
        if self.display_mode == "overlay":
            self.display_mode = "side_by_side"
            print("[INFO] Switching to side-by-side display mode")
            cv2.destroyAllWindows()
            self._init_side_by_side_display()
        else:
            self.display_mode = "overlay"
            print("[INFO] Switching to overlay display mode")
            if self.side_by_side_display:
                self.side_by_side_display.close()
                self.side_by_side_display = None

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
        if self.graph_manager:
            self.graph_manager.clear_data()
        # reset emotion buffers
        self.buf_head_angles.clear()
        self.buf_blinks.clear()
        self.buf_motion.clear()
        self.buf_fix_disp.clear()
        self.emotion_probs = np.array([0.0, 0.0, 0.0, 0.0])
        self.emotion_label = "N/A"
        self.emotion_confidence = 0.0

    # ------------------------------
    # Cleanup
    # ------------------------------
    def _cleanup_and_exit(self):
        # Record final boundary
        try:
            self.monitor.record_state_change("Exited")
        except Exception:
            pass

        now = time.time()
        total_session = int(now - self.session_start)
        focused, distracted = self._get_cumulative_totals(now)
        focus_percent = (focused / total_session * 100) if total_session > 0 else 0.0

        # Create & save visual summaries (no interactive prompts)
        try:
            from session_summary import VisualSessionSummary
            summary = VisualSessionSummary(self.cfg.LOG_FILENAME)
            session_data = self.monitor.per_state_records.copy()
            if session_data:
                visual_path = summary.create_comprehensive_summary(session_data)
                if visual_path and os.path.exists(visual_path):
                    try:
                        os.replace(visual_path, self.cfg.SUMMARY_IMAGE_PATH)
                        print(f"[INFO] Visual summary saved: {self.cfg.SUMMARY_IMAGE_PATH}")
                    except Exception as e:
                        print(f"[WARN] Could not move visual summary: {e}")
                self._save_trends_safely()
        except Exception as e:
            print(f"[WARN] Could not create visual summary: {e}")

        # Console summary
        print("\n" + "=" * 60)
        print("🎯 SESSION COMPLETE")
        print("=" * 60)
        print(f"⏱  Total Duration: {total_session}s")
        print(f"✅ Focused Time:  {focused}s ({focus_percent:.1f}%)")
        print(f"❌ Distracted:    {distracted}s ({100 - focus_percent:.1f}%)")
        print(f"🔥 Longest Streak: {self.longest_streak}s")

        if   focus_percent >= 90: rating = "🌟 EXCELLENT"
        elif focus_percent >= 75: rating = "⭐ GOOD"
        elif focus_percent >= 50: rating = "📊 AVERAGE"
        else:                     rating = "⚠️  NEEDS IMPROVEMENT"
        print(f"🏆 PERFORMANCE: {rating}")
        print("=" * 60 + "\n")

        # Tear down UI & camera
        try:
            if self.side_by_side_display:
                self.side_by_side_display.close()
        except Exception:
            pass
        try:
            self.cap.release()
        except Exception:
            pass
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass

# Entry point
if __name__ == "__main__":
    app = FocusTrackerWithSideBySide()
    app.run()
