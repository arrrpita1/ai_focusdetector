# logger.py
# Handles data logging and session reporting with enhanced visuals.
# - Thread-safe writes
# - MongoDB storage integration
# - Compatible with HealthAssistant.log_event(...)
# - Optional extra columns (eyes_closed, head_away, off_center)

from mongodb_handler import MongoDBHandler
from config import Config
import json
import threading
from datetime import datetime
from typing import Union, Optional, Dict, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Initialize MongoDB handler
mongo_handler = MongoDBHandler(Config.MONGO_URI, Config.MONGO_DB_NAME)

class FocusLogger:
    def __init__(self, session_id: Optional[str] = None):
        """Initialize the FocusLogger with MongoDB integration."""
        self._lock = threading.Lock()
        self.session_id = session_id or "unknown"

    @classmethod
    def from_config(cls, config):
        """Initialize FocusLogger with configuration settings."""
        session_id = config.generate_session_id()
        logger_instance = cls(session_id=session_id)
        # Additional setup based on config can be added here if needed
        return logger_instance

    # -----------------------------
    # Append a row
    # -----------------------------
    def log_entry(
        self,
        timestamp: float,
        status: str,
        duration_s: int,
        ear: Optional[float],
        yaw: Optional[float],
        pitch: Optional[float],
        lighting_mean: Optional[float],
        current_streak: int = 0,
        longest_streak: int = 0,
        *,
        eyes_closed: Optional[bool] = None,
        head_away: Optional[bool] = None,
        off_center: Optional[bool] = None,
    ) -> None:
        """Append a single log entry to MongoDB (thread-safe)."""
        # Convert timestamp to ISO format
        iso_timestamp = datetime.fromtimestamp(timestamp).isoformat()
        
        record: Dict[str, Any] = {
            "ts": iso_timestamp,  # Set to ISO format timestamp
            "session_id": self.session_id,  # Use dynamic session ID
            "status": status,
            "duration_s": int(duration_s),
            "ear": round(ear, 4) if ear is not None else None,
            "yaw": round(yaw, 2) if yaw is not None else None,
            "pitch": round(pitch, 2) if pitch is not None else None,
            "lighting_mean": round(lighting_mean, 2) if lighting_mean is not None else None,
            "current_streak": int(current_streak),
            "longest_streak": int(longest_streak),
            "eyes_closed": int(bool(eyes_closed)) if eyes_closed is not None else None,
            "head_away": int(bool(head_away)) if head_away is not None else None,
            "off_center": int(bool(off_center)) if off_center is not None else None,
        }
        try:
            with self._lock:
                success = mongo_handler.insert_log_entry(Config.MONGO_COLLECTION_LOGS, record)
                if not success:
                    print(f"[Logger Error] Failed to insert log entry to MongoDB")
        except Exception as e:
            print(f"[Logger Error] Could not write to MongoDB: {e}")

    # -----------------------------
    # Discrete events (for HealthAssistant / Alerts / Errors)
    # -----------------------------
    def log_event(self, event_type: str, payload: Dict[str, Any]) -> None:
        """Append a discrete event to MongoDB (thread-safe).
        
        Args:
            event_type (str): The type of the event being logged.
            payload (Dict[str, Any]): The payload containing event details, stored as an object.
        """
        # Get current timestamp in ISO format
        iso_timestamp = datetime.now().isoformat()
        
        try:
            event_doc = {
                "ts": iso_timestamp,  # Set to ISO format timestamp
                "session_id": self.session_id,  # Use dynamic session ID
                "event_type": event_type,
                "payload": payload,  # Store payload as an object
            }
            with self._lock:
                success = mongo_handler.insert_log_entry(Config.MONGO_COLLECTION_EVENTS, event_doc)
                if not success:
                    print(f"[Logger Error] Failed to insert event to MongoDB")
        except Exception as e:
            print(f"[Logger Error] Could not write event to MongoDB: {e}")

    # -----------------------------
    # Add TTL index for events collection
    # -----------------------------
    def create_ttl_index(self):
        """Create a TTL index on the events collection."""
        try:
            # Create TTL index on 'ts' field with 1 hour expiration
            mongo_handler.db[Config.MONGO_COLLECTION_EVENTS].create_index(
                [("ts", 1)], expireAfterSeconds=3600
            )
            print("[Logger] TTL index created on events collection.")
        except Exception as e:
            print(f"[Logger Error] Could not create TTL index: {e}")

    # -----------------------------
    # Load logs from MongoDB for charts
    # -----------------------------
    def _load_logs(self) -> pd.DataFrame:
        """
        Load logs from MongoDB collection for chart generation.
        Returns an empty DataFrame if load fails.
        """
        try:
            # Get all log entries from MongoDB
            logs = mongo_handler.find_log_entries(Config.MONGO_COLLECTION_LOGS)
            
            if not logs:
                return pd.DataFrame()
            
            # Convert to DataFrame
            df = pd.DataFrame(logs)
            
            
            return df
        except Exception as e:
            print(f"[Logger Error] Could not read from MongoDB: {e}")
            return pd.DataFrame()

    # -----------------------------
    # Session Summary Chart
    # -----------------------------
    def save_summary_chart(self, per_state_records) -> None:
        """Generates a summary bar chart for focused, distracted, and no face durations."""
        try:
            focused_total = sum(r["duration_sec"] for r in per_state_records if r["status"] == "Focused")
            distracted_total = sum(r["duration_sec"] for r in per_state_records if r["status"] == "Distracted")
            no_face_total = sum(r["duration_sec"] for r in per_state_records if r["status"] == "No Face")

            plt.style.use("dark_background")
            fig, ax = plt.subplots(figsize=(10, 6))

            bars = ax.bar(
                ["Focused", "Distracted", "No Face"],
                [focused_total, distracted_total, no_face_total],
                color=["#2ecc71", "#e74c3c", "#95a5a6"],
                edgecolor="white",
            )
            ax.set_title("Session Focus Summary (seconds)", color="white", fontsize=14)
            ax.set_ylabel("Seconds", color="white", fontsize=12)
            ax.tick_params(axis="x", colors="white", labelsize=12)
            ax.tick_params(axis="y", colors="white", labelsize=12)

            for bar in bars:
                height = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    height + 3,
                    f"{int(height)}s",
                    ha="center",
                    va="bottom",
                    color="white",
                    fontsize=12,
                )

            fig.patch.set_facecolor("#121212")
            ax.set_facecolor("#121212")
            plt.tight_layout()
            plt.savefig("session_summary.png", dpi=150)
            plt.close()
            print(f"[Logger] Session summary chart saved to: session_summary.png")
        except Exception as e:
            print(f"[Logger Error] Could not create summary chart: {e}")

    # -----------------------------
    # Session Trend Charts
    # -----------------------------
    def save_trend_charts(self, log_df: Union[str, pd.DataFrame, None] = None) -> None:
        """
        Generates line charts for EAR, lighting, yaw, and pitch trends over the session.
        """
        try:
            if log_df is None:
                df = self._load_logs()
            elif isinstance(log_df, str):
                # For backward compatibility, but MongoDB is now the source
                df = self._load_logs()
            else:
                df = log_df.copy()

            if df.empty:
                print("[Logger] No data available to plot trends.")
                return

            # Ensure all expected columns exist
            for col in ["ear", "lighting_mean", "yaw", "pitch"]:
                if col not in df.columns:
                    df[col] = np.nan

            # Smooth out gaps a bit
            df = df.sort_index()
            df[["ear", "lighting_mean", "yaw", "pitch"]] = (
                df[["ear", "lighting_mean", "yaw", "pitch"]].astype(float).interpolate(limit_direction="both")
            )

            plt.style.use("dark_background")
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

            # --- EAR & Lighting Trend
            ax1.plot(df.index, df["ear"], label="EAR", linewidth=2)
            ax1.set_ylabel("EAR", color="white", fontsize=12)
            ax1.tick_params(axis="y", colors="white")
            ax1.set_title("EAR & Lighting Trend", color="white", fontsize=14)
            ax1.grid(alpha=0.3)

            ax1b = ax1.twinx()
            ax1b.plot(df.index, df["lighting_mean"], label="Lighting", linestyle="--", linewidth=2)
            ax1b.set_ylabel("Lighting Mean", color="white", fontsize=12)
            ax1b.tick_params(axis="y", colors="white")

            # Combined legend
            lines, labels = ax1.get_legend_handles_labels()
            lines2, labels2 = ax1b.get_legend_handles_labels()
            ax1.legend(lines + lines2, labels + labels2, loc="upper right")

            # --- Head Pose Trend
            ax2.plot(df.index, df["yaw"], label="Yaw", linewidth=2)
            ax2.plot(df.index, df["pitch"], label="Pitch", linewidth=2)
            ax2.set_ylabel("Angle (°)", color="white", fontsize=12)
            ax2.set_xlabel("Time", color="white", fontsize=12)
            ax2.tick_params(axis="x", colors="white", rotation=45)
            ax2.tick_params(axis="y", colors="white")
            ax2.set_title("Head Pose Trend", color="white", fontsize=14)
            ax2.grid(alpha=0.3)
            ax2.legend()

            for ax in (ax1, ax2):
                ax.set_facecolor("#121212")
                for spine in ax.spines.values():
                    spine.set_color("white")

            fig.patch.set_facecolor("#121212")
            plt.tight_layout()
            plt.savefig("session_trends.png", dpi=150)
            plt.close()
            print(f"[Logger] Session trend charts saved to: session_trends.png")

        except Exception as e:
            print(f"[Logger Error] Could not create trend charts: {e}")
