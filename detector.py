# detector.py
# -----------------------------
# Core focus/distraction detection using MediaPipe Face Mesh (stricter version)
# -----------------------------

import cv2
import mediapipe as mp
import numpy as np
import math
import time
from collections import deque
from typing import Optional, Tuple, Dict, List

try:
    from emotion_detector import EmotionDetector
except Exception:
    EmotionDetector = None

class DistractionMonitor:
    """
    Detects three states: Focused, Distracted, No Face.
    Uses MediaPipe Face Mesh to track EAR, head pose, and face centering.
    Includes temporal smoothing + stricter thresholds to catch subtle distraction.

    Returns from process_frame:
        (frame, decided_state, ear_avg, yaw, pitch, avg_lighting, emotion_label, emotion_confidence)

    Side-effects:
        sets self.last_emotion_label and self.last_emotion_confidence
    """

    def __init__(self, cfg):
        self.cfg = cfg

        # --- MediaPipe setup
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            refine_landmarks=True,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        self.mp_drawing = mp.solutions.drawing_utils

        # --- State buffers / timers
        self.frame_state_buffer: List[str] = []
        self.last_state = "Focused"
        self.state_start_time = time.time()
        self.per_state_records: List[Dict] = []

        # --- Aux buffers
        self.lighting_samples: List[float] = []

        # Rolling windows for sustained-condition checks
        win_seconds_short = 2.0  # ~2s window for sustained pose/centering
        self.update_rate_hz = 10  # approx processing FPS used for window lengths
        self.win_len_short = max(5, int(win_seconds_short * self.update_rate_hz))
        self.yaw_window: deque[float] = deque(maxlen=self.win_len_short)
        self.pitch_window: deque[float] = deque(maxlen=self.win_len_short)
        self.center_window: deque[bool] = deque(maxlen=self.win_len_short)
        self.eyes_closed_window: deque[bool] = deque(maxlen=self.win_len_short)

        # Blink tracking (timestamps)
        self.blink_times: deque[float] = deque(maxlen=600)  # ~60s at 10fps
        self.last_ear: Optional[float] = None
        self.blink_threshold = 0.14

        # Emotion storage for external use
        self.last_emotion_label: Optional[str] = None
        self.last_emotion_confidence: float = 0.0

        # Crisp emotion detector
        self.crisp = CrispEmotionDetector()

    # -----------------------------
    # Eye Aspect Ratio (EAR)
    # -----------------------------
    def eye_aspect_ratio(self, landmarks, eye_indices, w, h):
        try:
            pts = [(landmarks[i].x * w, landmarks[i].y * h) for i in eye_indices]
            p1, p2, p3, p4, p5, p6 = pts
            A = math.hypot(p2[0] - p6[0], p2[1] - p6[1])  # vertical
            B = math.hypot(p3[0] - p5[0], p3[1] - p5[1])  # vertical
            C = math.hypot(p1[0] - p4[0], p1[1] - p4[1]) + 1e-6  # horizontal
            return (A + B) / (2.0 * C)
        except Exception:
            return 0.0

    # -----------------------------
    # Mouth Aspect Ratio (MAR)
    # -----------------------------
    def mouth_aspect_ratio(self, landmarks, mouth_indices, w, h):
        try:
            pts = [(landmarks[i].x * w, landmarks[i].y * h) for i in mouth_indices]
            # Assume indices: upper_lip, lower_lip, left_corner, right_corner
            upper_lip, lower_lip, left_corner, right_corner = pts
            A = math.hypot(upper_lip[0] - lower_lip[0], upper_lip[1] - lower_lip[1])  # vertical
            B = math.hypot(left_corner[0] - right_corner[0], left_corner[1] - right_corner[1]) + 1e-6  # horizontal
            return A / B
        except Exception:
            return 0.0

    # -----------------------------
    # Gaze Offset
    # -----------------------------
    def gaze_offset(self, landmarks, w, h):
        try:
            # Eye centers
            left_eye_center = ((landmarks[33].x + landmarks[263].x) / 2 * w, (landmarks[33].y + landmarks[263].y) / 2 * h)
            right_eye_center = ((landmarks[362].x + landmarks[133].x) / 2 * w, (landmarks[362].y + landmarks[133].y) / 2 * h)
            eye_center = ((left_eye_center[0] + right_eye_center[0]) / 2, (left_eye_center[1] + right_eye_center[1]) / 2)
            # Face center (nose)
            face_center = (landmarks[1].x * w, landmarks[1].y * h)
            # Normalized distance
            dist = math.hypot(eye_center[0] - face_center[0], eye_center[1] - face_center[1])
            norm_dist = dist / (w / 2)  # Normalize by half width
            return norm_dist
        except Exception:
            return 0.0

    # -----------------------------
    # Head Pose Estimation
    # -----------------------------
    def estimate_head_pose_angles(self, landmarks, w, h):
        """
        Returns yaw, pitch, roll in degrees.
        Also normalizes pitch/yaw to a sane range to avoid ~170° flips.
        """
        try:
            # Landmarks: nose, chin, eye corners, mouth corners
            idxs = [1, 199, 33, 263, 61, 291]
            image_points = np.array([(landmarks[i].x * w, landmarks[i].y * h) for i in idxs], dtype=np.float64)

            model_points = np.array([
                (0.0,    0.0,    0.0),    # Nose tip
                (0.0, -330.0,  -65.0),    # Chin
                (-225.0, 170.0, -135.0),  # Left eye inner
                (225.0,  170.0, -135.0),  # Right eye inner
                (-150.0,-150.0, -125.0),  # Left mouth
                (150.0, -150.0, -125.0),  # Right mouth
            ], dtype=np.float64)

            focal_length = w
            cam_matrix = np.array([
                [focal_length, 0, w/2],
                [0, focal_length, h/2],
                [0, 0, 1]
            ], dtype=np.float64)
            dist_coeffs = np.zeros((4, 1))

            retval, rot_vec, trans_vec = cv2.solvePnP(model_points, image_points, cam_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE)
            if not retval:
                return 0.0, 0.0, 0.0

            rmat, _ = cv2.Rodrigues(rot_vec)

            # Extract Euler angles
            sy = math.sqrt(rmat[0, 0] ** 2 + rmat[1, 0] ** 2)
            if sy < 1e-6:
                pitch = math.atan2(-rmat[1, 2], rmat[1, 1])
                yaw = math.atan2(-rmat[2, 0], sy)
                roll = 0.0
            else:
                pitch = math.atan2(rmat[2, 1], rmat[2, 2])
                yaw = math.atan2(-rmat[2, 0], sy)
                roll = math.atan2(rmat[1, 0], rmat[0, 0])

            yaw = math.degrees(yaw)
            pitch = math.degrees(pitch)
            roll = math.degrees(roll)

            # --- Normalize angles to avoid large flips
            if pitch > 90:
                pitch = 180 - pitch
            elif pitch < -90:
                pitch = -180 - pitch

            if yaw > 180:
                yaw -= 360
            elif yaw < -180:
                yaw += 360

            # Clamp to reasonable range
            yaw = float(np.clip(yaw, -90.0, 90.0))
            pitch = float(np.clip(pitch, -90.0, 90.0))
            roll = float(np.clip(roll, -90.0, 90.0))

            return yaw, pitch, roll

        except Exception:
            return 0.0, 0.0, 0.0

    # -----------------------------
    # Utility
    # -----------------------------
    def _strict_thresholds(self, avg_lighting: float):
        """Compute stricter effective thresholds from cfg + context."""
        ear_thr_base = float(getattr(self.cfg, "EAR_THRESHOLD", 0.18))
        yaw_thr_base = float(getattr(self.cfg, "HEAD_ANGLE_YAW_THRESHOLD", 25.0))
        pitch_thr_base = float(getattr(self.cfg, "HEAD_ANGLE_PITCH_THRESHOLD", 20.0))
        center_ratio_base = float(getattr(self.cfg, "CENTER_TOLERANCE_RATIO", 0.20))

        # Make slightly stricter
        ear_thr = max(ear_thr_base, 0.20)  # increase threshold → more likely eyes considered closed
        yaw_thr = min(yaw_thr_base, 20.0)  # reduce allowed yaw
        pitch_thr = min(pitch_thr_base, 15.0)
        center_ratio = min(center_ratio_base, 0.15)

        # Adaptive EAR bump in low light
        lb_thr = float(getattr(self.cfg, "LIGHTING_BRIGHTNESS_THRESHOLD", 50))
        if avg_lighting < lb_thr:
            ear_thr += 0.03

        return ear_thr, yaw_thr, pitch_thr, center_ratio

    # -----------------------------
    # Process Frame
    # -----------------------------
    def process_frame(self, frame):
        """
        Returns:
          frame, decided_state, ear_avg, yaw, pitch, avg_lighting, emotion_label, emotion_confidence
        """
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)

        ear_avg = None
        yaw = pitch = 0.0
        decided_state = "No Face"

        # --- Lighting
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        lighting_val = float(np.mean(gray))
        self.lighting_samples.append(lighting_val)
        max_samples = max(10, int(30 * float(getattr(self.cfg, "LIGHTING_WINDOW_SECONDS", 1.0))))
        if len(self.lighting_samples) > max_samples:
            self.lighting_samples = self.lighting_samples[-max_samples:]
        avg_lighting = float(np.mean(self.lighting_samples) if self.lighting_samples else lighting_val)

        # Effective thresholds (stricter)
        ear_threshold, yaw_thr, pitch_thr, center_ratio = self._strict_thresholds(avg_lighting)

        # default emotion state
        self.last_emotion_label = None
        self.last_emotion_confidence = 0.0

        if results.multi_face_landmarks:
            face_landmarks = results.multi_face_landmarks[0]

            if getattr(self.cfg, 'SHOW_FACEMESH', False):
                self.mp_drawing.draw_landmarks(frame, face_landmarks, self.mp_face_mesh.FACEMESH_TESSELATION)

            # --- EAR
            left_eye_idxs = [33, 160, 158, 133, 153, 144]
            right_eye_idxs = [362, 385, 387, 263, 373, 380]
            left_ear = self.eye_aspect_ratio(face_landmarks.landmark, left_eye_idxs, w, h)
            right_ear = self.eye_aspect_ratio(face_landmarks.landmark, right_eye_idxs, w, h)
            ear_avg = (left_ear + right_ear) / 2.0
            eyes_closed_flag = ear_avg < ear_threshold
            self.eyes_closed_window.append(eyes_closed_flag)

            # --- MAR
            mouth_idxs = [13, 14, 78, 308]  # upper_lip, lower_lip, left_corner, right_corner
            mar = self.mouth_aspect_ratio(face_landmarks.landmark, mouth_idxs, w, h)

            # --- Gaze Offset
            gaze_offset_val = self.gaze_offset(face_landmarks.landmark, w, h)

            # --- Blink Rate (count in last 60s => blinks per minute)
            now = time.time()
            if self.last_ear is not None and ear_avg < self.blink_threshold and self.last_ear >= self.blink_threshold:
                self.blink_times.append(now)
            self.last_ear = ear_avg
            recent_blinks = [t for t in self.blink_times if now - t <= 60.0]
            blink_rate = float(len(recent_blinks))  # blinks per minute

            # --- Head pose (compute BEFORE emotion detection)
            yaw, pitch, _ = self.estimate_head_pose_angles(face_landmarks.landmark, w, h)
            self.yaw_window.append(yaw)
            self.pitch_window.append(pitch)
            head_away_flag = (abs(yaw) > yaw_thr) or (abs(pitch) > pitch_thr)

            # --- Centering (X only)
            left_eye_x  = int(face_landmarks.landmark[33].x * w)
            right_eye_x = int(face_landmarks.landmark[263].x * w)
            face_center_x = (left_eye_x + right_eye_x) // 2
            center_tol_px = int(w * center_ratio)
            center_flag = abs(face_center_x - (w // 2)) > int(center_tol_px * 1.2)  # slightly stricter
            self.center_window.append(center_flag)

            # --- Sustained conditions over short window (~2s)
            if len(self.yaw_window) >= self.win_len_short:
                yaw_sustained = np.mean([abs(v) > yaw_thr for v in self.yaw_window]) >= 0.6
                pitch_sustained = np.mean([abs(v) > pitch_thr for v in self.pitch_window]) >= 0.6
            else:
                yaw_sustained = pitch_sustained = False

            if len(self.center_window) >= self.win_len_short:
                center_sustained = np.mean(list(self.center_window)) >= 0.6
            else:
                center_sustained = False

            eyes_sustained = False
            if len(self.eyes_closed_window) >= self.win_len_short:
                eyes_sustained = np.mean(list(self.eyes_closed_window)) >= 0.6

            # --- Frame candidate (2 of 3 rule; or any sustained condition)
            frame_candidate = "Focused"
            distraction_count = int(eyes_closed_flag) + int(head_away_flag) + int(center_flag)
            if distraction_count >= 2 or eyes_sustained or yaw_sustained or pitch_sustained or center_sustained:
                frame_candidate = "Distracted"
            elif eyes_closed_flag and ear_avg < 0.17:
                frame_candidate = "Distracted"

            # --- Buffer + decide
            self.frame_state_buffer.append(frame_candidate)
            buf_max = int(getattr(self.cfg, "BUFFER_FRAMES", 10))
            if len(self.frame_state_buffer) > buf_max:
                self.frame_state_buffer.pop(0)

            distracted_count = self.frame_state_buffer.count("Distracted")
            noface_count = self.frame_state_buffer.count("No Face")
            buffer_len = len(self.frame_state_buffer)

            # majority threshold (stricter)
            base_ratio = float(getattr(self.cfg, "DISTRACT_MAJORITY_RATIO", 0.75))
            majority_ratio = min(base_ratio, 0.60)

            # 3-way decision with majority / thresholds
            if noface_count > buffer_len // 2:
                decided_state = "No Face"
            elif distracted_count >= max(1, int(majority_ratio * buffer_len)):
                decided_state = "Distracted"
            else:
                decided_state = "Focused"

            # --- Emotion detection (after yaw/pitch available)
            try:
                label, conf, _, _, _, _ = self.crisp.detect(ear_avg, mar, yaw, pitch, blink_rate, gaze_offset_val, avg_lighting, now)
                self.last_emotion_label = label
                self.last_emotion_confidence = conf
            except Exception:
                self.last_emotion_label = None
                self.last_emotion_confidence = 0.0

            # Optional runtime debug
            if getattr(self.cfg, "DEBUG_PRINTS", False):
                print(
                    f"EAR:{(ear_avg or 0):.3f} thr:{ear_threshold:.3f} EyesClosed:{eyes_closed_flag} "
                    f"Yaw:{yaw:.1f}/{yaw_thr:.1f} Pitch:{pitch:.1f}/{pitch_thr:.1f} HeadAway:{head_away_flag} Center:{center_flag} "
                    f"Buf:{self.frame_state_buffer[-buf_max:]} -> {decided_state} Light:{avg_lighting:.1f} Emo:{self.last_emotion_label}"
                )

        else:
            # No face
            self.frame_state_buffer.append("No Face")
            buf_max = int(getattr(self.cfg, "BUFFER_FRAMES", 10))
            if len(self.frame_state_buffer) > buf_max:
                self.frame_state_buffer.pop(0)
            decided_state = "No Face"
            # clear emotion
            self.last_emotion_label = None
            self.last_emotion_confidence = 0.0

        # Return canonical 8-tuple expected elsewhere
        return frame, decided_state, ear_avg, yaw, pitch, avg_lighting, self.last_emotion_label, self.last_emotion_confidence

    # -----------------------------
    # Record State Change
    # -----------------------------
    def record_state_change(self, new_state):
        now = time.time()
        if new_state != self.last_state:
            duration = int(now - self.state_start_time)
            self.per_state_records.append({"status": self.last_state, "duration_sec": duration})
            self.last_state = new_state
            self.state_start_time = now

    def finalize_records(self):
        """Finalize the state records by adding the current state duration."""
        now = time.time()
        duration = int(now - self.state_start_time)
        if duration > 0:
            self.per_state_records.append({"status": self.last_state, "duration_sec": duration})


class CrispEmotionDetector:
    """
    Crisp algorithm for detecting Engagement, Confusion, Boredom, Frustration.
    Manual, module-friendly implementation.
    """

    def __init__(self):
        # Constants
        self.EAR_OPEN = 0.23
        self.EAR_CLOSED = 0.14
        self.MAR_NEUTRAL = 0.25
        self.MAR_YAWN = 0.6
        self.YAW_HIGH = 25.0
        self.GAZE_HIGH = 0.25
        self.BLINK_HIGH = 25.0  # blinks per minute considered high
        self.LOW_LIGHT = 50.0
        self.SMOOTH_T = 2.5
        self.DEBOUNCE_T = 1.5

        # Assume FPS
        self.fps = 10.0
        self.smooth_window_size = max(1, int(self.SMOOTH_T * self.fps))
        self.debounce_window_size = max(1, int(self.DEBOUNCE_T * self.fps))

        # Smoothing windows
        self.s_eng_window: deque[float] = deque(maxlen=self.smooth_window_size)
        self.s_conf_window: deque[float] = deque(maxlen=self.smooth_window_size)
        self.s_bor_window: deque[float] = deque(maxlen=self.smooth_window_size)
        self.s_frus_window: deque[float] = deque(maxlen=self.smooth_window_size)

        # Debounce
        self.final_label_history: deque[str] = deque(maxlen=self.debounce_window_size)
        self.previous_final_label = "Engagement"

        # Overrides and frustration tracking
        self.last_yawn_start = None
        self.last_rapid_head_start = None
        self.head_movement_history: deque[float] = deque(maxlen=10)  # Track yaw changes for rapid movement
        self.mouth_corner_history: deque[float] = deque(maxlen=10)  # Track mouth corner tension
        self.blink_burst_start = None
        self.extreme_pose_start = None

    def preprocess(self, ear: float, mar: float, yaw: float, pitch: float, blink_rate: float, gaze_offset: float, lighting: float) -> Tuple[float, float, float, float, float, float, int]:
        eye_open_score = np.clip((ear - self.EAR_CLOSED) / (self.EAR_OPEN - self.EAR_CLOSED), 0, 1) if ear is not None else 0.0
        mouth_open_score = np.clip((mar - self.MAR_NEUTRAL) / (self.MAR_YAWN - self.MAR_NEUTRAL), 0, 1) if mar is not None else 0.0
        yaw_norm = np.clip(abs(yaw) / self.YAW_HIGH, 0, 1)
        pitch_norm = np.clip(abs(pitch) / self.YAW_HIGH, 0, 1)  # using same threshold for pitch
        gaze_norm = np.clip(gaze_offset / self.GAZE_HIGH, 0, 1)
        blink_norm = np.clip((blink_rate or 0.0) / self.BLINK_HIGH, 0, 1)  # expects blinks per minute
        light_flag = 1 if lighting < self.LOW_LIGHT else 0
        return eye_open_score, mouth_open_score, yaw_norm, pitch_norm, gaze_norm, blink_norm, light_flag

    def compute_scores(self, eye_open_score: float, mouth_open_score: float, yaw_norm: float, pitch_norm: float, gaze_norm: float, blink_norm: float, light_flag: int) -> Tuple[float, float, float, float]:
        # Enhanced scoring with refined weights and additional features
        # Engagement: High eye openness, stable head pose, neutral mouth, low blink rate
        S_eng = 0.55 * eye_open_score + 0.20 * (1 - max(yaw_norm, pitch_norm)) + 0.15 * (1 - mouth_open_score) + 0.10 * (1 - blink_norm)

        # Confusion: High head deviation or gaze offset, indicating searching or uncertainty
        S_conf = 0.4 * max(yaw_norm, pitch_norm) + 0.4 * gaze_norm + 0.2 * (1 - eye_open_score)  # Add slight eye openness penalty

        # Boredom: Low eye openness, high blink rate, low light (fatigue), slight mouth openness
        S_bor = 0.5 * (1 - eye_open_score) + 0.3 * blink_norm + 0.15 * light_flag + 0.05 * mouth_open_score

        # Frustration: Low eye openness, rapid head movements, mouth tension, high blink bursts
        rapid_head = 0.0
        if len(self.head_movement_history) > 1:
            deltas = [abs(self.head_movement_history[i] - self.head_movement_history[i-1]) for i in range(1, len(self.head_movement_history))]
            rapid_head = min(np.mean(deltas) / 15.0, 1.0)  # Normalize and cap at 1.0 for stability
        mouth_tension = 0.0
        if len(self.mouth_corner_history) > 1:
            mouth_tension = min(np.var(self.mouth_corner_history) / 0.02, 1.0)  # Adjusted variance threshold
        S_frus = 0.35 * (1 - eye_open_score) + 0.35 * rapid_head + 0.25 * mouth_tension + 0.05 * blink_norm

        return S_eng, S_conf, S_bor, S_frus

    def temporal_smoothing(self, S_eng: float, S_conf: float, S_bor: float, S_frus: float) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float]]:
        self.s_eng_window.append(S_eng)
        self.s_conf_window.append(S_conf)
        self.s_bor_window.append(S_bor)
        self.s_frus_window.append(S_frus)
        if len(self.s_eng_window) == self.smooth_window_size:
            Smoothed_eng = float(np.mean(self.s_eng_window))
            Smoothed_conf = float(np.mean(self.s_conf_window))
            Smoothed_bor = float(np.mean(self.s_bor_window))
            Smoothed_frus = float(np.mean(self.s_frus_window))
            return Smoothed_eng, Smoothed_conf, Smoothed_bor, Smoothed_frus
        return None, None, None, None

    def decision_fusion(self, Smoothed: Tuple[float, float, float, float]) -> Tuple[str, float]:
        Smoothed_eng, Smoothed_conf, Smoothed_bor, Smoothed_frus = Smoothed
        scores = [Smoothed_eng, Smoothed_conf, Smoothed_bor, Smoothed_frus]
        labels = ['Engagement', 'Confusion', 'Boredom', 'Frustration']
        top_idx = int(np.argmax(scores))
        sorted_indices = np.argsort(scores)
        second_idx = int(sorted_indices[-2]) if len(sorted_indices) >= 2 else top_idx
        top = labels[top_idx]
        second = labels[second_idx]
        # Confidence as normalized margin
        denom = (scores[top_idx] + scores[second_idx] + 1e-6)
        confidence = float((scores[top_idx] - scores[second_idx]) / denom) if denom != 0 else 0.0
        confidence = max(0.0, min(1.0, confidence))
        return top, confidence

    def debounce(self, top: str) -> str:
        self.final_label_history.append(top)
        if len(self.final_label_history) == self.debounce_window_size:
            if self.final_label_history.count(top) == self.debounce_window_size:
                self.previous_final_label = top
        return self.previous_final_label

    def special_overrides(self, mouth_open_score: float, yaw_norm: float, pitch_norm: float, blink_norm: float, eye_open_score: float, light_flag: int) -> Optional[str]:
        now = time.time()
        # Yawning: high mouth open score
        if mouth_open_score > 0.8:
            if self.last_yawn_start is None:
                self.last_yawn_start = now
            elif now - self.last_yawn_start > 1.0:  # sustained yawn
                return "Boredom"
        else:
            self.last_yawn_start = None

        # Rapid blinking: high blink rate
        if blink_norm > 0.8:
            if self.blink_burst_start is None:
                self.blink_burst_start = now
            elif now - self.blink_burst_start > 0.5:  # burst
                return "Frustration"
        else:
            self.blink_burst_start = None

        # Extreme pose: high yaw or pitch
        if yaw_norm > 0.9 or pitch_norm > 0.9:
            if self.extreme_pose_start is None:
                self.extreme_pose_start = now
            elif now - self.extreme_pose_start > 2.0:  # sustained extreme pose
                return "Confusion"
        else:
            self.extreme_pose_start = None

        return None

    def detect(self, ear: float, mar: float, yaw: float, pitch: float, blink_rate: float, gaze_offset: float, lighting: float, timestamp: float) -> Tuple[str, float, float, float, float, float]:
        """
        Returns:
          (label, confidence, S_eng, S_conf, S_bor, S_frus)
        Expects blink_rate in blinks per minute.
        """
        # Update histories for temporal features
        if yaw is not None:
            self.head_movement_history.append(yaw)
        if mar is not None:
            self.mouth_corner_history.append(mar)

        eye_open_score, mouth_open_score, yaw_norm, pitch_norm, gaze_norm, blink_norm, light_flag = self.preprocess(ear, mar, yaw, pitch, blink_rate, gaze_offset, lighting)
        S_eng, S_conf, S_bor, S_frus = self.compute_scores(eye_open_score, mouth_open_score, yaw_norm, pitch_norm, gaze_norm, blink_norm, light_flag)
        Smoothed = self.temporal_smoothing(S_eng, S_conf, S_bor, S_frus)
        if Smoothed[0] is None:
            # Not enough smoothing samples yet
            return self.previous_final_label, 0.0, S_eng, S_conf, S_bor, S_frus
        top, confidence = self.decision_fusion(Smoothed)
        final_label = self.debounce(top)
        override = self.special_overrides(mouth_open_score, yaw_norm, pitch_norm, blink_norm, eye_open_score, light_flag)
        if override:
            final_label = override
        return final_label, confidence, S_eng, S_conf, S_bor, S_frus
