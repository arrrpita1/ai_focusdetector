# config.py
"""
Centralized configuration for Focus Tracker (backend-ready).

Place project-wide constants and tunable parameters here.
Supports .env overrides for sensitive settings and deployment.
"""

from dotenv import load_dotenv
import os
import random
import datetime

# Load environment variables from .env if present
load_dotenv()

class Config:
    # -----------------------------
    # Camera
    # -----------------------------
    # If negative, the app will auto-scan camera indices 0..6 and pick the first working one.
    CAMERA_INDEX = int(os.getenv("CAMERA_INDEX", "-1"))
    FRAME_WIDTH = int(os.getenv("FRAME_WIDTH", "640"))
    FRAME_HEIGHT = int(os.getenv("FRAME_HEIGHT", "480"))

    # -----------------------------
    # Detection thresholds (RELAXED defaults)
    # -----------------------------
    EAR_THRESHOLD = float(os.getenv("EAR_THRESHOLD", "0.18"))

    # Head pose thresholds (degrees)
    HEAD_ANGLE_YAW_THRESHOLD = float(os.getenv("HEAD_ANGLE_YAW_THRESHOLD", "25.0"))
    HEAD_ANGLE_PITCH_THRESHOLD = float(os.getenv("HEAD_ANGLE_PITCH_THRESHOLD", "20.0"))

    # Fraction of frame width allowed from center before considered "off-center"
    CENTER_TOLERANCE_RATIO = float(os.getenv("CENTER_TOLERANCE_RATIO", "0.20"))

    # Sliding buffer frames used by detector for smoothing decisions
    BUFFER_FRAMES = int(os.getenv("BUFFER_FRAMES", "10"))

    # Fraction of buffer that needs to indicate "distracted" to trigger state
    DISTRACT_MAJORITY_RATIO = float(os.getenv("DISTRACT_MAJORITY_RATIO", "0.75"))

    # -----------------------------
    # Lighting (brightness is 0..255)
    # -----------------------------
    LIGHTING_WINDOW_SECONDS = float(os.getenv("LIGHTING_WINDOW_SECONDS", "1.0"))
    LIGHTING_BRIGHTNESS_THRESHOLD = float(os.getenv("LIGHTING_BRIGHTNESS_THRESHOLD", "50"))
    LIGHTING_COOLDOWN_SECONDS = int(os.getenv("LIGHTING_COOLDOWN_SECONDS", "30"))

    # -----------------------------
    # Focus / Distraction timers
    # -----------------------------
    DISTRACTION_CONTINUOUS_SECONDS = int(os.getenv("DISTRACTION_CONTINUOUS_SECONDS", "5"))
    POPUP_ALERT_SECONDS = int(os.getenv("POPUP_ALERT_SECONDS", "30"))
    SOUND_ALERT_SECONDS = int(os.getenv("SOUND_ALERT_SECONDS", "120"))

    # -----------------------------
    # HUD & Visualization
    # -----------------------------
    SHOW_HUD = os.getenv("SHOW_HUD", "True").lower() in ("1", "true", "yes")
    SHOW_FACEMESH = os.getenv("SHOW_FACEMESH", "False").lower() in ("1", "true", "yes")
    DISPLAY_MODE = os.getenv("DISPLAY_MODE", "side_by_side")  # "overlay" or "side_by_side"
    ENABLE_SIDE_BY_SIDE = os.getenv("ENABLE_SIDE_BY_SIDE", "True").lower() in ("1", "true", "yes")
    GRAPH_UPDATE_INTERVAL = int(os.getenv("GRAPH_UPDATE_INTERVAL", "100"))  # ms

    # -----------------------------
    # Alerts
    # -----------------------------
    SOUND_ENABLED = os.getenv("SOUND_ENABLED", "False").lower() in ("1", "true", "yes")
    POPUP_ENABLED = os.getenv("POPUP_ENABLED", "True").lower() in ("1", "true", "yes")
    CUSTOM_SOUND_FILE = os.getenv("CUSTOM_SOUND_FILE", None)
    POPUP_COOLDOWN_SECONDS = int(os.getenv("POPUP_COOLDOWN_SECONDS", "15"))

    # -----------------------------
    # Logging & Reports
    # -----------------------------
    LOG_FILENAME = os.getenv("LOG_FILENAME", "focus_log.csv")
    SUMMARY_IMAGE_PATH = os.getenv("SUMMARY_IMAGE_PATH", "summary_chart.png")
    TRENDS_IMAGE_PATH = os.getenv("TRENDS_IMAGE_PATH", "trends_chart.png")
    TIMELINE_IMAGE_PATH = os.getenv("TIMELINE_IMAGE_PATH", "timeline.png")
    SUMMARY_TEXT_IMAGE_PATH = os.getenv("SUMMARY_TEXT_IMAGE_PATH", "session_summary_text.png")
    REPORTS_DIR = os.getenv("REPORTS_DIR", "reports")
    TREND_SAVE_INTERVAL = int(os.getenv("TREND_SAVE_INTERVAL", "60"))

    # -----------------------------
    # Backend/API Configuration
    # -----------------------------
    ENABLE_API = os.getenv("ENABLE_API", "True").lower() in ("1", "true", "yes")
    API_HOST = os.getenv("API_HOST", "127.0.0.1")
    API_PORT = int(os.getenv("API_PORT", "8000"))
    API_ALLOW_CORS = os.getenv("API_ALLOW_CORS", "True").lower() in ("1", "true", "yes")
    API_KEY = os.getenv("API_KEY", "your_api_key_here")
    DASHBOARD_ORIGIN = os.getenv("DASHBOARD_ORIGIN", "http://localhost:3000")

    # -----------------------------
    # Database (MongoDB)
    # -----------------------------
    USE_MONGODB = os.getenv("USE_MONGODB", "True").lower() in ("1", "true", "yes")
    MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
    MONGO_DB_NAME = os.getenv("MONGO_DB_NAME", "focus_tracker")
    MONGO_COLLECTION_LOGS = os.getenv("MONGO_COLLECTION_LOGS", "logs")
    MONGO_COLLECTION_SESSIONS = os.getenv("MONGO_COLLECTION_SESSIONS", "sessions")
    MONGO_COLLECTION_EVENTS = os.getenv("MONGO_COLLECTION_EVENTS", "events")

    # -----------------------------
    # Health & Study assistant
    # -----------------------------
    ENABLE_HEALTH_REMINDERS = os.getenv("ENABLE_HEALTH_REMINDERS", "True").lower() in ("1", "true", "yes")
    HEALTH_REMINDER_INTERVAL_MIN = int(os.getenv("HEALTH_REMINDER_INTERVAL_MIN", "30"))
    ENABLE_CHATBOT = os.getenv("ENABLE_CHATBOT", "False").lower() in ("1", "true", "yes")
    CHATBOT_SYSTEM_PROMPT = os.getenv("CHATBOT_SYSTEM_PROMPT", (
        "You are a helpful AI study assistant. Encourage focus, explain concepts, "
        "and suggest breaks when the user is distracted for long."
    ))

    # HealthAssistant thresholds (used if HealthAssistant exists)
    HA_EAR_LOW_THRESHOLD = float(os.getenv("HA_EAR_LOW_THRESHOLD", "0.19"))
    HA_BLINK_RATE_HIGH_PER_MIN = float(os.getenv("HA_BLINK_RATE_HIGH_PER_MIN", "24"))
    HA_YAW_ABS_WARN_DEG = float(os.getenv("HA_YAW_ABS_WARN_DEG", "20.0"))
    HA_PITCH_ABS_WARN_DEG = float(os.getenv("HA_PITCH_ABS_WARN_DEG", "15.0"))
    HA_POSE_SUSTAIN_S = int(os.getenv("HA_POSE_SUSTAIN_S", "8"))
    HA_LIGHTING_LOW_THRESHOLD = float(os.getenv("HA_LIGHTING_LOW_THRESHOLD", "55.0"))
    HA_LIGHTING_SUSTAIN_S = int(os.getenv("HA_LIGHTING_SUSTAIN_S", "10"))
    HA_DISTRACTED_SUSTAIN_S = int(os.getenv("HA_DISTRACTED_SUSTAIN_S", "90"))
    HA_COOLDOWN_EYE_BREAK_S = int(os.getenv("HA_COOLDOWN_EYE_BREAK_S", "300"))
    HA_COOLDOWN_MICRO_BREAK_S = int(os.getenv("HA_COOLDOWN_MICRO_BREAK_S", "600"))
    HA_COOLDOWN_POSTURE_S = int(os.getenv("HA_COOLDOWN_POSTURE_S", "180"))
    HA_COOLDOWN_LIGHTING_S = int(os.getenv("HA_COOLDOWN_LIGHTING_S", "180"))
    HA_COOLDOWN_HYDRATION_S = int(os.getenv("HA_COOLDOWN_HYDRATION_S", "2700"))

    # -----------------------------
    # Heuristic Emotion detection tuning (used by final.py heuristic)
    # -----------------------------
    EMOTION_WINDOW_S = int(os.getenv("EMOTION_WINDOW_S", "6"))          # seconds of sliding window
    EST_FPS = int(os.getenv("EST_FPS", "10"))                          # effective FPS used for window size
    EMOTION_SMOOTH_ALPHA = float(os.getenv("EMOTION_SMOOTH_ALPHA", "0.35"))  # smoothing between frames
    EMOTION_MOTION_CLIP = float(os.getenv("EMOTION_MOTION_CLIP", "30.0"))     # clip value for motion normalization
    EMOTION_HEAD_VAR_CLIP = float(os.getenv("EMOTION_HEAD_VAR_CLIP", "400.0"))# clip value for head-angle variance normalization
    EMOTION_HEAD_SPIKE_THR = float(os.getenv("EMOTION_HEAD_SPIKE_THR", "12.0"))# delta deg considered a spike

    # -----------------------------
    # Debug / Dev switches
    # -----------------------------
    DEBUG_OVERLAY = os.getenv("DEBUG_OVERLAY", "False").lower() in ("1", "true", "yes")
    DEBUG_PRINTS = os.getenv("DEBUG_PRINTS", "False").lower() in ("1", "true", "yes")

    # -----------------------------
    # Misc utilities
    # -----------------------------
    @staticmethod
    def generate_session_id() -> str:
        """Generate a short session id using UTC timestamp + small random hex."""
        now = datetime.datetime.utcnow()
        timestamp = now.strftime("%Y%m%d-%H%M%S")
        random_hex = ''.join(random.choices('0123456789abcdef', k=4))
        return f"S-{timestamp}-{random_hex}"
