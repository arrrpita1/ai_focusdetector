# focus_tracker_with_side_by_side.py (patched - full file with debouncing + robust visual summary)
import os
import cv2
import time
import pandas as pd
import threading
import queue
from datetime import datetime
import numpy as np
import torch

from config import Config
from detector import DistractionMonitor
from alerts import AlertSystem
from ui import HUDRenderer
from logger import FocusLogger
from real_time_graphs import RealTimeGraphManager
from graph_display import SideBySideDisplay


class FocusTrackerWithSideBySide:
    """Enhanced Focus Tracker with cooperative mode switching, robust threading,
    non-blocking frame queue, guarded OpenCV calls, and fixes for mode-switch spam
    and flexible visual summary creation.
    """

    def __init__(self):
        # --- Config & modules ---
        self.cfg = Config
        self.cfg.DISPLAY_MODE = "side_by_side"  # Force default to graph display
        self.monitor = DistractionMonitor(self.cfg)
        self.alerts = AlertSystem(getattr(self.cfg, "SOUND_ENABLED", True),
                                  getattr(self.cfg, "POPUP_ENABLED", True))
        self.hud = HUDRenderer(self.cfg)

        # Try to support FocusLogger.from_config, fallback if missing
        try:
            self.logger = FocusLogger.from_config(self.cfg)
        except Exception:
            try:
                self.logger = FocusLogger(getattr(self.cfg, "LOG_FILENAME", "focus_log.csv"))
            except Exception:
                self.logger = None
                print("[WARN] Could not initialize FocusLogger; continuing without persistent logs.")

        # Real-time graphs
        try:
            self.graph_manager = RealTimeGraphManager(max_data_points=300)
        except Exception:
            self.graph_manager = None

        self.side_by_side_display = None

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
        self.display_mode = getattr(self.cfg, "DISPLAY_MODE", "side_by_side")  # "overlay" or "side_by_side"

        # Additional trackers for enhanced stats
        self.emotion_times = {}  # emotion -> total seconds
        self.lighting_sum = 0.0
        self.lighting_count = 0
        self.last_emotion = None
        self.emotion_start_time = None

        # Mode switching flags (cooperative)
        self._mode_switch_requested = False
        self._mode_switch_target = None

        # Mode switch cooldown to avoid rapid repeats (extra safety)
        self._last_mode_switch_time = 0.0
        self._mode_switch_cooldown = getattr(self.cfg, "MODE_SWITCH_COOLDOWN", 0.25)  # seconds

        # Thread-safe communication
        self.frame_queue = queue.Queue(maxsize=1)
        self.gui_ready = threading.Event()

        # Camera & thread
        self.cap = None
        self.camera_thread = None
        self._open_camera_or_fallback()

        if not self.cap or not self.cap.isOpened():
            print("[ERROR] Could not open camera.")
            self.running = False
            return

        # Side-by-side display init only if requested at startup
        if self.display_mode == "side_by_side":
            self._init_side_by_side_display()

        print("[INFO] Focus Tracker started.")
        print(f"[INFO] Display mode: {self.display_mode}")
        print("[INFO] Keys: q=quit | m=toggle display | s=toggle sound | p=toggle popups | r=reset | space=pause")

    # ------------------------------
    # Camera open helper (robust)
    # ------------------------------
    def _open_camera_or_fallback(self):
        """Open camera using Config.CAMERA_INDEX if >=0; otherwise scan common indices/backends and pick first working."""
        desired = int(getattr(self.cfg, "CAMERA_INDEX", -1))
        # Choose preferred backends for Windows, else default
        if os.name == 'nt':
            backends = [("CAP_DSHOW", cv2.CAP_DSHOW), ("CAP_MSMF", cv2.CAP_MSMF), ("CAP_ANY", cv2.CAP_ANY)]
        else:
            backends = [("CAP_ANY", cv2.CAP_ANY)]

        def try_open(idx, backend=None):
            try:
                if backend is not None:
                    cap = cv2.VideoCapture(idx, backend)
                else:
                    cap = cv2.VideoCapture(idx)
            except Exception:
                try:
                    cap = cv2.VideoCapture(idx)
                except Exception:
                    return None
            if cap is not None and cap.isOpened():
                try:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(getattr(self.cfg, "FRAME_WIDTH", 640)))
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(getattr(self.cfg, "FRAME_HEIGHT", 480)))
                except Exception:
                    pass
                return cap
            if cap:
                try:
                    cap.release()
                except Exception:
                    pass
            return None

        # Try configured index first (if valid)
        if desired >= 0:
            for name, backend in backends:
                cap = try_open(desired, backend)
                if cap:
                    self.cap = cap
                    print(f"[INFO] Opened configured camera index {desired} using backend {name}")
                    try:
                        Config.CAMERA_INDEX = desired
                    except Exception:
                        pass
                    return

        # Search indices x backends
        for name, backend in backends:
            for idx in range(0, 7):
                cap = try_open(idx, backend)
                if cap:
                    self.cap = cap
                    print(f"[INFO] Opened camera index {idx} using backend {name}")
                    try:
                        Config.CAMERA_INDEX = idx
                    except Exception:
                        pass
                    return

        # Final attempt: try index 0 with default backend
        cap = try_open(0, None)
        if cap:
            self.cap = cap
            try:
                Config.CAMERA_INDEX = 0
            except Exception:
                pass
            print(f"[INFO] Opened camera index 0 using default backend")
            return

        self.cap = None

    # ------------------------------
    # Side-by-side display bootstrap
    # ------------------------------
    def _init_side_by_side_display(self):
        try:
            self.side_by_side_display = SideBySideDisplay(self.cfg, self.graph_manager)
        except Exception as e:
            print(f"[WARN] Could not initialize side-by-side display: {e}")
            self.side_by_side_display = None
            self.display_mode = "overlay"

    # ------------------------------
    # Controller-style run
    # ------------------------------
    def request_mode_switch(self, target_mode=None):
        """Ask the running loop to switch to target_mode ('overlay'|'side_by_side').
           If target_mode is None, toggles between modes.
           Debounces duplicate requests and ignores requests that match current display mode.
        """
        if target_mode is None:
            target_mode = "side_by_side" if self.display_mode == "overlay" else "overlay"

        if target_mode not in ("overlay", "side_by_side"):
            return

        # Ignore if already in target mode
        if self.display_mode == target_mode:
            return

        # Ignore duplicate pending request
        if self._mode_switch_requested and self._mode_switch_target == target_mode:
            return

        # Cooldown check to handle rapid repeated key events (key hold)
        now = time.time()
        if now - self._last_mode_switch_time < self._mode_switch_cooldown:
            return
        self._last_mode_switch_time = now

        # Update config to persist the mode change
        self.cfg.DISPLAY_MODE = target_mode

        # Record request and print once
        self._mode_switch_requested = True
        self._mode_switch_target = target_mode
        print(f"[INFO] Mode switch requested -> {target_mode}")

    def run(self):
        # Controller main loop: start whichever mode is requested, return to controller on switch.
        try:
            while self.running:
                # update current display mode from config if present, else use existing
                current = getattr(self.cfg, "DISPLAY_MODE", self.display_mode) or self.display_mode
                self.display_mode = current

                if self.display_mode == "side_by_side":
                    # prepare GUI
                    self._mode_switch_requested = False
                    self._mode_switch_target = None

                    if self.side_by_side_display is None:
                        self._init_side_by_side_display()

                    # Start camera thread if not running
                    if not (self.camera_thread and self.camera_thread.is_alive()):
                        # ensure camera exists
                        if not (self.cap and self.cap.isOpened()):
                            self._open_camera_or_fallback()
                            if not (self.cap and self.cap.isOpened()):
                                print("[ERROR] Could not reopen camera for side_by_side mode.")
                                self.running = False
                                break
                        self.running = True
                        self.camera_thread = threading.Thread(target=self._camera_processing_loop, daemon=True)
                        self.camera_thread.start()

                    # Give SideBySideDisplay a callback so UI can request mode switches
                    try:
                        if self.side_by_side_display and hasattr(self.side_by_side_display, "set_mode_switch_callback"):
                            self.side_by_side_display.set_mode_switch_callback(self.request_mode_switch)
                    except Exception:
                        pass

                    # Run the Tk mainloop (should block until closed or programmatically quit)
                    try:
                        if self.side_by_side_display:
                            self.side_by_side_display.start_display_main_thread(self)
                    except Exception as e:
                        print(f"[ERROR] Tkinter display failed: {e}")

                    # GUI finished (user closed window or it returned) — stop camera thread and handle switch
                    self._stop_camera_thread()
                    if self._mode_switch_requested and self._mode_switch_target:
                        self.display_mode = self._mode_switch_target
                        continue
                    else:
                        # GUI closed without a switch request -> exit main loop
                        break

                else:
                    # Overlay mode
                    self._mode_switch_requested = False
                    self._mode_switch_target = None

                    # Stop any running camera thread left from side_by_side
                    if self.camera_thread and self.camera_thread.is_alive():
                        self._stop_camera_thread()

                    # Ensure camera is open
                    if not (self.cap and self.cap.isOpened()):
                        self._open_camera_or_fallback()
                        if not (self.cap and self.cap.isOpened()):
                            print("[ERROR] Could not open camera for overlay mode.")
                            self.running = False
                            break

                    # Enter overlay loop (cooperative)
                    try:
                        switch_happened = self._enter_overlay_mode()
                        if switch_happened and self._mode_switch_target:
                            self.display_mode = self._mode_switch_target
                            continue
                        else:
                            break
                    except KeyboardInterrupt:
                        print("\n[INFO] Interrupted by user.")
                        break
        finally:
            self._cleanup_and_exit()

    # ------------------------------
    # Overlay (OpenCV window) cooperative loop
    # ------------------------------
    def _enter_overlay_mode(self):
        """Run the overlay loop but exit cooperatively if self._mode_switch_requested is set.
           Returns True if returning due to a requested mode switch, False if terminating."""
        self.running = True
        while self.running:
            if self.paused:
                key = cv2.waitKey(50) & 0xFF
                if key != 255:
                    self._handle_key_event(key)
                if self._mode_switch_requested:
                    return True
                continue

            ret, frame = self.cap.read()
            if not ret:
                print("[ERROR] Camera read failed!")
                return False

            frame = cv2.flip(frame, 1)

            # Process frame safely
            try:
                res = self.monitor.process_frame(frame)
                display_frame, state, ear, yaw, pitch, lighting_mean, emotion_label, emotion_confidence = \
                    self._unpack_monitor_result(res, frame)
            except Exception as e:
                print(f"[WARN] Frame processing error: {e}")
                continue

            if emotion_label is None:
                emotion_label = "Detecting..."
                emotion_confidence = 0.0

            now = time.time()
            self._update_focus_streaks(state, now)
            self._update_distraction_timer(state, now)
            self._check_lighting(lighting_mean, now)
            self._update_emotion_times(emotion_label, now)
            self._update_lighting_average(lighting_mean)
            self._log_metrics(state, ear, yaw, pitch, lighting_mean, now)

            total_focused, total_distracted = self._get_cumulative_totals(now)

            # Periodic trend save
            if now - self.last_trend_save > getattr(self.cfg, "TREND_SAVE_INTERVAL", 60):
                self._save_trends_safely()
                self.last_trend_save = now

            # HUD
            if getattr(self.cfg, "SHOW_HUD", True):
                try:
                    display_frame = self.hud.render(
                        display_frame, state, self._continuous_distraction(now),
                        self.session_start, self.alerts.sound_enabled,
                        self.alerts.popup_enabled, ear, yaw, pitch, lighting_mean,
                        total_focused, total_distracted, self.current_streak, self.longest_streak
                    )
                except Exception:
                    pass

            # Draw emotion label safely
            try:
                label = f"Emotion: {emotion_label} ({(emotion_confidence or 0.0):.2f})" if emotion_label else "Emotion: N/A"
                display_frame = self._safe_put_text(display_frame, label,
                                                    org=(10, max(30, (display_frame.shape[0] if isinstance(display_frame, np.ndarray) else 30) - 150)))
            except Exception:
                pass

            # Draw live stats below emotion label
            try:
                avg_lighting = self.lighting_sum / self.lighting_count if self.lighting_count > 0 else 0.0
                emotion_info = ""
                if self.last_emotion:
                    emotion_time = self.emotion_times.get(self.last_emotion, 0)
                    emotion_info = f" | {self.last_emotion}: {emotion_time:.1f}s"
                stats_label = f"Streak: {self.current_streak}s | Longest: {self.longest_streak}s | Focused: {total_focused}s | Distracted: {total_distracted}s | Avg Lighting: {avg_lighting:.2f}{emotion_info}"
                display_frame = self._safe_put_text(display_frame, stats_label,
                                                    org=(10, max(30, (display_frame.shape[0] if isinstance(display_frame, np.ndarray) else 30) - 120)))
            except Exception:
                pass

            # Draw emotion times summary
            try:
                emotion_times_str = "Emotion Times:\n" + "\n".join([f"{emotion}: {time:.1f}s" for emotion, time in self.emotion_times.items()])
                display_frame = self._safe_put_text(display_frame, emotion_times_str,
                                                    org=(10, max(30, (display_frame.shape[0] if isinstance(display_frame, np.ndarray) else 30) - 60)))
            except Exception:
                pass

            # Draw average lighting
            try:
                avg_lighting = self.lighting_sum / self.lighting_count if self.lighting_count > 0 else 0.0
                lighting_str = f"Average Lighting: {avg_lighting:.2f}"
                display_frame = self._safe_put_text(display_frame, lighting_str,
                                                    org=(10, max(30, (display_frame.shape[0] if isinstance(display_frame, np.ndarray) else 30) - 30)))
            except Exception:
                pass

            # Show
            try:
                if display_frame is None:
                    # avoid passing None to imshow
                    black = np.zeros((int(getattr(self.cfg, "FRAME_HEIGHT", 480)),
                                      int(getattr(self.cfg, "FRAME_WIDTH", 640)), 3), dtype=np.uint8)
                    cv2.imshow("Focus Tracker", black)
                else:
                    cv2.imshow("Focus Tracker", display_frame)
                # Bring window to front and focus on Windows
                if os.name == 'nt':
                    try:
                        import ctypes
                        time.sleep(0.5)  # Longer delay to ensure window is fully created and visible
                        hwnd = ctypes.windll.user32.FindWindowW(None, "Focus Tracker")
                        if hwnd:
                            # Restore if minimized and bring to front
                            ctypes.windll.user32.ShowWindow(hwnd, 9)  # SW_RESTORE = 9
                            # Set as topmost and show
                            ctypes.windll.user32.SetWindowPos(hwnd, -1, 0, 0, 0, 0, 0x0040 | 0x0001 | 0x0002)  # SWP_SHOWWINDOW | SWP_NOMOVE | SWP_NOSIZE, HWND_TOPMOST
                            # Set foreground
                            ctypes.windll.user32.SetForegroundWindow(hwnd)
                            # Remove topmost after a short delay to allow focus
                            time.sleep(0.1)
                            ctypes.windll.user32.SetWindowPos(hwnd, -2, 0, 0, 0, 0, 0x0001 | 0x0002)  # HWND_NOTOPMOST, SWP_NOMOVE | SWP_NOSIZE
                            # Additional foreground set to ensure focus
                            ctypes.windll.user32.SetForegroundWindow(hwnd)
                    except Exception:
                        pass
            except Exception:
                pass

            key = cv2.waitKey(30) & 0xFF
            if key != 255:
                print(f"[DEBUG] Key pressed: {key}")
                self._handle_key_event(key)

            # Fallback polling for hotkeys if main window not focused
            self._poll_hotkeys_fallback()

            # If mode toggle requested, return to controller
            if self._mode_switch_requested:
                return True

        return False

    # ------------------------------
    # Side-by-side (background camera thread) loop
    # ------------------------------
    def _camera_processing_loop(self):
        """Camera processing loop that runs in a background thread."""
        while self.running:
            if self.paused:
                time.sleep(0.05)
                continue

            if not (self.cap and self.cap.isOpened()):
                time.sleep(0.1)
                continue

            ret, frame = self.cap.read()
            if not ret:
                print("[ERROR] Camera read failed!")
                break

            frame = cv2.flip(frame, 1)

            # Process frame safely: accept flexible return shapes from monitor.process_frame
            try:
                res = self.monitor.process_frame(frame)
                display_frame, state, ear, yaw, pitch, lighting_mean, emotion_label, emotion_confidence = \
                    self._unpack_monitor_result(res, frame)
            except Exception as e:
                print(f"[WARN] Frame processing error: {e}")
                continue

            if emotion_label is None:
                emotion_label = "Detecting..."
                emotion_confidence = 0.0

            now = time.time()
            self._update_focus_streaks(state, now)
            self._update_distraction_timer(state, now)
            self._check_lighting(lighting_mean, now)
            self._update_emotion_times(emotion_label, now)
            self._update_lighting_average(lighting_mean)
            self._log_metrics(state, ear, yaw, pitch, lighting_mean, now)

            # Draw emotion label on display_frame for side-by-side preview (guarded)
            try:
                label = f"Emotion: {emotion_label} ({(emotion_confidence or 0.0):.2f})" if emotion_label else "Emotion: N/A"
                display_frame = self._safe_put_text(display_frame, label,
                                                    org=(10, (display_frame.shape[0] if isinstance(display_frame, np.ndarray) else 480) - 30))
            except Exception:
                pass

            # Update graph data
            if self.graph_manager:
                try:
                    avg_lighting = self.lighting_sum / self.lighting_count if self.lighting_count > 0 else 0.0
                    self.graph_manager.update_data(ear, yaw, pitch, lighting_mean, state, emotion_times=self.emotion_times, avg_lighting=avg_lighting)
                except Exception:
                    pass

            # Send frame to GUI via thread-safe queue (keep only latest)
            self._publish_frame_to_queue(display_frame)

            # Periodic trend save
            if now - self.last_trend_save > getattr(self.cfg, "TREND_SAVE_INTERVAL", 60):
                self._save_trends_safely()
                self.last_trend_save = now

            # small sleep to avoid tight loop
            time.sleep(0.01)

    # ------------------------------
    # Helpers
    # ------------------------------
    def _unpack_monitor_result(self, res, fallback_frame):
        """Normalize monitor.process_frame return to 8-tuple:
           (display_frame, state, ear, yaw, pitch, lighting_mean, emotion_label, emotion_confidence)
        """
        display_frame = fallback_frame
        state = "Unknown"
        ear = yaw = pitch = None
        lighting_mean = 0.0
        emotion_label = None
        emotion_confidence = 0.0

        if res is None:
            return display_frame, state, ear, yaw, pitch, lighting_mean, emotion_label, emotion_confidence

        if not isinstance(res, (list, tuple)):
            # single return value - treat as display_frame
            display_frame = res if isinstance(res, np.ndarray) else fallback_frame
            return display_frame, state, ear, yaw, pitch, lighting_mean, emotion_label, emotion_confidence

        # safe unpack with defaults
        try:
            display_frame = res[0] if len(res) > 0 and isinstance(res[0], np.ndarray) else fallback_frame
            state = res[1] if len(res) > 1 else "Unknown"
            ear = res[2] if len(res) > 2 else None
            yaw = res[3] if len(res) > 3 else None
            pitch = res[4] if len(res) > 4 else None
            lighting_mean = res[5] if len(res) > 5 else 0.0
            emotion_label = res[6] if len(res) > 6 else None
            emotion_confidence = res[7] if len(res) > 7 else None
        except Exception:
            pass

        return display_frame, state, ear, yaw, pitch, lighting_mean, emotion_label, emotion_confidence

    def _safe_put_text(self, frame, text, org=(10, 30), font_scale=0.7, thickness=2):
        """Draw text only if frame is a valid numpy array and non-empty."""
        try:
            if frame is None:
                return frame
            if not isinstance(frame, np.ndarray) or frame.size == 0:
                return frame
            txt = str(text if text is not None else "")
            cv2.putText(frame, txt, org, cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness)
        except Exception:
            pass
        return frame

    def _publish_frame_to_queue(self, frame):
        """Non-blocking publish: drop oldest if queue full, keep newest."""
        try:
            if self.frame_queue.full():
                try:
                    self.frame_queue.get_nowait()
                except queue.Empty:
                    pass
            self.frame_queue.put_nowait(frame)
        except Exception:
            pass

    def _poll_hotkeys_fallback(self):
        """When Tk owns focus, cv2.waitKey might not work—poll a tiny hidden cv2 window.
           This function creates the hidden window once; calling it repeatedly will reuse it.
        """
        try:
            if not hasattr(self, "_keypoll_created") or not self._keypoll_created:
                cv2.namedWindow("KeyPoll", cv2.WINDOW_NORMAL)
                cv2.resizeWindow("KeyPoll", 1, 1)
                cv2.moveWindow("KeyPoll", -10, -10)
                self._keypoll_created = True
            key = cv2.waitKey(1) & 0xFF
            if key != 255:
                self._handle_key_event(key)
        except Exception:
            pass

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
            try:
                self.alerts.reset_popup_flag()
            except Exception:
                pass

        # Popup after configured seconds
        if self._continuous_distraction(now) >= getattr(self.cfg, "POPUP_ALERT_SECONDS", 10):
            try:
                self.alerts.show_popup_once(
                    "Focus Alert",
                    f"You've been distracted for over {getattr(self.cfg, 'POPUP_ALERT_SECONDS', 10)} seconds."
                )
            except Exception:
                pass

        # Sound after configured seconds
        if self._continuous_distraction(now) >= getattr(self.cfg, "SOUND_ALERT_SECONDS", 20):
            try:
                self.alerts.play_sound()
            except Exception:
                pass

    def _continuous_distraction(self, now):
        return int(now - self.distraction_continuous_start) if self.distraction_continuous_start is not None else 0

    def _check_lighting(self, lighting_mean, now):
        if lighting_mean < getattr(self.cfg, "LIGHTING_BRIGHTNESS_THRESHOLD", 0.2) and \
           (now - self.last_lighting_warning) > getattr(self.cfg, "LIGHTING_COOLDOWN_SECONDS", 60):
            self.last_lighting_warning = now
            try:
                self.alerts.show_info_popup(
                    "Lighting Warning",
                    "Environment too dark! Increase brightness."
                )
            except Exception:
                pass

    def _update_emotion_times(self, emotion_label, now):
        if self.last_emotion and self.emotion_start_time is not None:
            duration = now - self.emotion_start_time
            self.emotion_times[self.last_emotion] = self.emotion_times.get(self.last_emotion, 0) + duration
        self.last_emotion = emotion_label
        self.emotion_start_time = now

    def _update_lighting_average(self, lighting_mean):
        self.lighting_sum += lighting_mean
        self.lighting_count += 1

    def _log_metrics(self, state, ear, yaw, pitch, lighting_mean, now):
        # Record state transitions
        try:
            self.monitor.record_state_change(state)
        except Exception:
            pass

        # Log once per second
        sec_now = int(now - self.session_start)
        if sec_now != self.last_logged_second:
            duration = int(now - getattr(self.monitor, "state_start_time", now))
            try:
                if self.logger:
                    # attempt to call log_entry with either signature (compat)
                    try:
                        # new style
                        self.logger.log_entry(
                            now, state, duration, ear or 0.0, yaw or 0.0, pitch or 0.0,
                            lighting_mean or 0.0, self.current_streak, self.longest_streak
                        )
                    except TypeError:
                        # fallback to keyword-style (main.py style)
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
                print(f"[WARN] Log error: {e}")
            self.last_logged_second = sec_now

    def _save_trends_safely(self):
        try:
            if os.path.exists(getattr(self.cfg, "LOG_FILENAME", "focus_log.csv")):
                df = pd.read_csv(getattr(self.cfg, "LOG_FILENAME", "focus_log.csv"))
                if not df.empty:
                    try:
                        if self.logger:
                            self.logger.save_trend_charts(df)
                    except Exception:
                        pass
        except Exception as e:
            print(f"[WARN] Trend auto-save failed: {e}")

    def _get_cumulative_totals(self, now):
        temp_records = []
        try:
            temp_records = list(self.monitor.per_state_records.copy()) if hasattr(self.monitor, "per_state_records") else []
            temp_records.append({
                "status": getattr(self.monitor, "last_state", "Unknown"),
                "duration_sec": int(now - getattr(self.monitor, "state_start_time", now))
            })
        except Exception:
            pass
        focused = sum(r.get("duration_sec", 0) for r in temp_records if r.get("status") == "Focused") if temp_records else 0
        distracted = sum(r.get("duration_sec", 0) for r in temp_records if r.get("status") != "Focused") if temp_records else 0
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
            # Debounced mode switch triggered via keyboard
            now = time.time()
            if now - self._last_mode_switch_time < self._mode_switch_cooldown:
                return
            self._last_mode_switch_time = now
            target = "side_by_side" if self.display_mode == "overlay" else "overlay"
            print(f"[INFO] Mode toggle key 'm' pressed, switching to {target}")
            self.request_mode_switch(target)
        elif key == 32:  # space
            self.paused = not self.paused
            print(f"[INFO] {'Paused' if self.paused else 'Resumed'}")

    def _toggle_display_mode(self):
        # kept for compatibility (but now uses request_mode_switch)
        target = "side_by_side" if self.display_mode == "overlay" else "overlay"
        self.request_mode_switch(target)

    def _reset_session(self):
        print("[INFO] Session reset.")
        try:
            if hasattr(self.monitor, "per_state_records"):
                self.monitor.per_state_records.clear()
            if hasattr(self.monitor, "last_state"):
                self.monitor.last_state = "Focused"
            if hasattr(self.monitor, "state_start_time"):
                self.monitor.state_start_time = time.time()
        except Exception:
            pass
        self.session_start = time.time()
        self.last_logged_second = -1
        self.distraction_continuous_start = None
        self.current_streak = 0
        self.longest_streak = 0
        self.streak_start_time = None
        if self.graph_manager:
            try:
                self.graph_manager.clear_data()
            except Exception:
                pass

    # ------------------------------
    # Thread & camera helpers
    # ------------------------------
    def _stop_camera_thread(self, timeout=1.0):
        """Polite camera thread stop. Camera release handled in cleanup."""
        # Ask loops to stop
        self.running = False
        # Give camera thread a chance to exit
        if self.camera_thread and self.camera_thread.is_alive():
            try:
                self.camera_thread.join(timeout)
            except Exception:
                pass
        # Reset thread reference (cap remains open for mode switches)
        self.camera_thread = None

    # ------------------------------
    # Cleanup
    # ------------------------------
    def get_current_sessions(self):
        """Get current session data for API access"""
        try:
            now = time.time()
            session_id = f"session_{int(self.session_start)}"
            total_duration = int(now - self.session_start)
            focused, distracted = self._get_cumulative_totals(now)

            return [{
                "session_id": session_id,
                "start_time": datetime.fromtimestamp(self.session_start),
                "end_time": datetime.fromtimestamp(now),
                "total_duration": total_duration,
                "focused_duration": focused,
                "distracted_duration": distracted,
                "longest_streak": self.longest_streak,
                "current_streak": self.current_streak,
                "emotion_times": self.emotion_times.copy(),
                "average_lighting": self.lighting_sum / self.lighting_count if self.lighting_count > 0 else 0.0
            }]
        except Exception as e:
            print(f"[WARN] Error getting current sessions: {e}")
            return []

    def get_current_events(self):
        """Get current events data for API access"""
        try:
            events = []
            now = time.time()

            # Add current state as an event
            current_state = getattr(self.monitor, "last_state", "Unknown") if hasattr(self.monitor, "last_state") else "Unknown"
            events.append({
                "timestamp": datetime.fromtimestamp(now),
                "event_type": "state_change",
                "details": f"Current state: {current_state}"
            })

            # Add distraction events if applicable
            if self._continuous_distraction(now) > 0:
                events.append({
                    "timestamp": datetime.fromtimestamp(now),
                    "event_type": "distraction",
                    "details": f"Continuous distraction for {self._continuous_distraction(now)} seconds"
                })

            return events
        except Exception as e:
            print(f"[WARN] Error getting current events: {e}")
            return []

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

        # Create visual summary and ask user for preview and save confirmation
        try:
            from visual_summary import VisualSessionSummary
            session_data = self.monitor.per_state_records.copy() if hasattr(self.monitor, "per_state_records") else []

            summary = VisualSessionSummary()
            out = summary.create_from_records(session_data, self.longest_streak, ".", None)
            visual_path = out.get("dashboard") if out else None

            if visual_path and os.path.exists(visual_path):
                # Open the preview
                try:
                    os.startfile(visual_path)  # Opens the image in default viewer on Windows
                    print(f"[INFO] Visual summary preview opened: {visual_path}")
                except Exception as e:
                    print(f"[WARN] Could not open preview: {e}")

                # Ask user if they want to save
                try:
                    response = input("Do you want to save the visual summary? (y/n): ").strip().lower()
                    if response == 'y':
                        dest = getattr(self.cfg, "SUMMARY_IMAGE_PATH", "session_summary.png")
                        os.replace(visual_path, dest)
                        print(f"[INFO] Visual summary saved: {dest}")
                    else:
                        print("[INFO] Visual summary not saved.")
                        try:
                            os.remove(visual_path)
                        except Exception:
                            pass
                except Exception as e:
                    print(f"[WARN] Could not get user input: {e}")
            else:
                print("[INFO] No visual summary generated.")

            # Save trends too
            self._save_trends_safely()
        except Exception as e:
            print(f"[WARN] Could not create visual summary: {e}")

        # Console summary
        print("\n" + "=" * 60)
        print("SESSION COMPLETE")
        print("=" * 60)
        print(f"Total Duration: {total_session}s")
        print(f"Focused Time:  {focused}s ({focus_percent:.1f}%)")
        print(f"Distracted:    {distracted}s ({100 - focus_percent:.1f}%)")
        print(f"Longest Streak: {self.longest_streak}s")

        if   focus_percent >= 90: rating = "EXCELLENT"
        elif focus_percent >= 75: rating = "GOOD"
        elif focus_percent >= 50: rating = "AVERAGE"
        else:                     rating = "NEEDS IMPROVEMENT"
        print(f"PERFORMANCE: {rating}")

        # Display emotion times
        if self.emotion_times:
            print("\nEmotion Times:")
            for emotion, time_spent in self.emotion_times.items():
                print(f"  {emotion}: {time_spent:.1f}s")
        else:
            print("\nNo emotion data recorded.")

        # Display average lighting
        avg_lighting = self.lighting_sum / self.lighting_count if self.lighting_count > 0 else 0.0
        print(f"Average Lighting: {avg_lighting:.2f}")

        print("=" * 60 + "\n")

        # Tear down UI & camera
        try:
            if self.side_by_side_display:
                try:
                    self.side_by_side_display.close()
                except Exception:
                    pass
        except Exception:
            pass
        try:
            if self.cap:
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
