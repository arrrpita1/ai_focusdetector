import cv2
import numpy as np
import torch
import torch.nn as nn
from collections import deque
import os
import math

class SmallTemporalNet(nn.Module):
    """
    Small Temporal Network for emotion detection using sequences of face images.
    Input: sequence of flattened 64x64 grayscale images (4096 features each).
    Output: 4 emotion classes (Engaged, Confused, Frustrated, Bored).
    """
    def __init__(self, input_size=4096, hidden_size=128, num_layers=2, num_classes=4):
        super(SmallTemporalNet, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])  # Take the last timestep output
        return out

class EmotionDetector:
    """
    Advanced Emotion Detector that can use a trained PyTorch model or fall back to rule-based detection.
    Accumulates sequences of face frames and predicts emotions.
    """
    def __init__(self, cfg, window_s=2.0, stride_s=0.5, frame_rate=15.0, model_path=None):
        self.cfg = cfg
        self.window_s = window_s
        self.stride_s = stride_s
        self.frame_rate = frame_rate
        self.sequence_length = int(window_s * frame_rate)
        self.stride_length = int(stride_s * frame_rate)
        self.model_path = model_path
        self.model = None
        self.emotion_labels = ['Engaged', 'Confused', 'Frustrated', 'Bored']

        # Load PyTorch model if path provided
        if model_path and os.path.exists(model_path):
            try:
                self.model = SmallTemporalNet()
                self.model.load_state_dict(torch.load(model_path))
                self.model.eval()
                print(f"[INFO] Loaded emotion model from {model_path}")
            except Exception as e:
                print(f"[WARN] Failed to load emotion model: {e}")
                self.model = None
        else:
            print("[INFO] No emotion model provided; using rule-based detection.")

        # Sequence buffer for temporal accumulation
        self.emotion_sequence = deque(maxlen=self.sequence_length)

    def update_and_predict(self, frame, landmarks, face_bbox, extra_meta={}):
        """
        Update the sequence with the current frame and predict emotion if sequence is full.
        Args:
            frame: Current video frame (BGR).
            landmarks: Face landmarks (MediaPipe format).
            face_bbox: Face bounding box (x, y, w, h).
            extra_meta: Additional metadata (optional).
        Returns:
            emotion_label: Predicted emotion label or 'N/A'.
            emotion_confidence: Confidence score (0.0 to 1.0).
        """
        # Preprocess frame: convert to grayscale, resize to 64x64, normalize, flatten
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            resized = cv2.resize(gray, (64, 64))
            normalized = resized.astype(np.float32) / 255.0
            flattened = normalized.flatten()
        except Exception as e:
            print(f"[WARN] Frame preprocessing error: {e}")
            return "N/A", 0.0

        # Compute additional features if landmarks available
        ear = None
        yaw = 0.0
        blink_rate = 0.0  # Placeholder, would need history
        gaze_offset = 0.0
        if landmarks:
            h, w = frame.shape[:2]
            # EAR
            left_eye_idxs = [33, 160, 158, 133, 153, 144]
            right_eye_idxs = [362, 385, 387, 263, 373, 380]
            left_ear = self._eye_aspect_ratio(landmarks, left_eye_idxs, w, h)
            right_ear = self._eye_aspect_ratio(landmarks, right_eye_idxs, w, h)
            ear = (left_ear + right_ear) / 2.0
            # Yaw (simplified, full pose estimation would be better)
            yaw = self._estimate_yaw(landmarks, w, h)
            # Gaze offset
            gaze_offset = self._gaze_offset(landmarks, w, h)
            # Blink rate: for simplicity, use a rough estimate or track in class
            # For now, assume extra_meta has blink_rate if available
            blink_rate = extra_meta.get('blink_rate', 0.0)

        # Accumulate sequence (store dict with features for fallback)
        frame_data = {
            'flattened': flattened,
            'ear': ear,
            'yaw': yaw,
            'blink_rate': blink_rate,
            'gaze_offset': gaze_offset
        }
        self.emotion_sequence.append(frame_data)

        if len(self.emotion_sequence) < self.sequence_length:
            # Not enough frames yet
            return "Accumulating", 0.0

        # Sequence is full: predict
        if self.model is not None:
            # Use trained PyTorch model
            try:
                seq = np.array([d['flattened'] for d in self.emotion_sequence])
                seq_tensor = torch.tensor(seq, dtype=torch.float32).unsqueeze(0)  # Add batch dim
                with torch.no_grad():
                    outputs = self.model(seq_tensor)
                    probabilities = torch.softmax(outputs, dim=1)
                    confidence, predicted_idx = torch.max(probabilities, 1)
                    label = self.emotion_labels[predicted_idx.item()]
                    conf = confidence.item()
            except Exception as e:
                print(f"[WARN] Model prediction error: {e}")
                label, conf = "N/A", 0.0
        else:
            # Enhanced rule-based fallback using features
            label, conf = self._enhanced_fallback()

        return label, conf

    def _eye_aspect_ratio(self, landmarks, eye_indices, w, h):
        try:
            pts = [(landmarks[i].x * w, landmarks[i].y * h) for i in eye_indices]
            p1, p2, p3, p4, p5, p6 = pts
            A = math.hypot(p2[0] - p6[0], p2[1] - p6[1])
            B = math.hypot(p3[0] - p5[0], p3[1] - p5[1])
            C = math.hypot(p1[0] - p4[0], p1[1] - p4[1]) + 1e-6
            return (A + B) / (2.0 * C)
        except:
            return 0.0

    def _estimate_yaw(self, landmarks, w, h):
        # Simplified yaw estimation using eye positions
        try:
            left_eye_x = landmarks[33].x * w
            right_eye_x = landmarks[263].x * w
            nose_x = landmarks[1].x * w
            yaw = (nose_x - (left_eye_x + right_eye_x) / 2) / (w / 2) * 45  # Rough estimate
            return yaw
        except:
            return 0.0

    def _gaze_offset(self, landmarks, w, h):
        try:
            left_eye_center = ((landmarks[33].x + landmarks[263].x) / 2 * w, (landmarks[33].y + landmarks[263].y) / 2 * h)
            right_eye_center = ((landmarks[362].x + landmarks[133].x) / 2 * w, (landmarks[362].y + landmarks[133].y) / 2 * h)
            eye_center = ((left_eye_center[0] + right_eye_center[0]) / 2, (left_eye_center[1] + right_eye_center[1]) / 2)
            face_center = (landmarks[1].x * w, landmarks[1].y * h)
            dist = math.hypot(eye_center[0] - face_center[0], eye_center[1] - face_center[1])
            norm_dist = dist / (w / 2)
            return norm_dist
        except:
            return 0.0

    def _enhanced_fallback(self):
        # Compute averages over sequence
        ears = [d['ear'] for d in self.emotion_sequence if d['ear'] is not None]
        yaws = [abs(d['yaw']) for d in self.emotion_sequence]
        blink_rates = [d['blink_rate'] for d in self.emotion_sequence]
        gaze_offsets = [d['gaze_offset'] for d in self.emotion_sequence]
        brightnesses = [np.mean(d['flattened']) for d in self.emotion_sequence]

        avg_ear = np.mean(ears) if ears else 0.2
        avg_yaw = np.mean(yaws) if yaws else 0.0
        avg_blink = np.mean(blink_rates) if blink_rates else 0.0
        avg_gaze = np.mean(gaze_offsets) if gaze_offsets else 0.0
        avg_brightness = np.mean(brightnesses) if brightnesses else 0.5

        # Scoring logic
        eng_score = 0.4 * (avg_ear / 0.25) + 0.3 * (1 - avg_yaw / 30) + 0.3 * (1 - avg_blink / 20)
        conf_score = 0.5 * (avg_yaw / 30) + 0.3 * (avg_gaze / 0.3) + 0.2 * (1 - avg_ear / 0.25)
        bor_score = 0.4 * (1 - avg_ear / 0.25) + 0.3 * (avg_blink / 20) + 0.3 * (1 - avg_brightness / 0.8)
        frus_score = 0.5 * (1 - avg_ear / 0.25) + 0.3 * (avg_yaw / 30) + 0.2 * (avg_gaze / 0.3)

        scores = [eng_score, conf_score, bor_score, frus_score]
        labels = ['Engaged', 'Confused', 'Bored', 'Frustrated']
        max_idx = np.argmax(scores)
        label = labels[max_idx]
        conf = min(1.0, scores[max_idx] / (sum(scores) + 1e-6))  # Normalized confidence

        return label, conf
