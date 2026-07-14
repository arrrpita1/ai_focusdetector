# real_time_graphs.py
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from collections import deque
import numpy as np
import threading
import time

class RealTimeGraphManager:
    """
    Real-time graphs for EAR, head pose (yaw/pitch), lighting and focus-state timeline.

    Key features:
      - Thread-safe updates via deque + lock
      - Optional threshold lines if a Config-like object is provided (attach via set_config)
      - Optional event markers (e.g., 'ALERT', 'STATE:Focused') on the focus timeline
      - Gentle auto-scaling + margins to avoid clipping
      - Snapshot/export helpers
    """

    def __init__(self, max_data_points: int = 240):
        # buffers
        self.max_data_points = max_data_points
        self.timestamps = deque(maxlen=max_data_points)
        self.ear_data = deque(maxlen=max_data_points)
        self.yaw_data = deque(maxlen=max_data_points)
        self.pitch_data = deque(maxlen=max_data_points)
        self.lighting_data = deque(maxlen=max_data_points)
        self.focus_data = deque(maxlen=max_data_points)   # numeric 0/1/2

        # event marker storage aligned with timestamps
        self.event_labels = deque(maxlen=max_data_points)  # strings or None

        # additional data for emotion times and average lighting
        self.emotion_times = {}  # latest emotion_times dict
        self.avg_lighting = 0.0  # latest average lighting

        # current snapshot (not required but handy)
        self.current = dict(ear=0.0, yaw=0.0, pitch=0.0, lighting=0.0, focus="No Face")

        # mpl handles
        self.fig = None
        self.axes = None
        self._anim = None

        # plot lines
        self._ear_line = None
        self._yaw_line = None
        self._pitch_line = None
        self._lighting_line = None
        self._focus_line = None

        # threshold lines (if config is provided)
        self._ear_thr_line = None
        self._light_thr_line = None

        # event scatter handle
        self._event_scatter = None

        # threading
        self._lock = threading.Lock()
        self.running = False

        # optional external config
        self._cfg = None

    # -------------------- public API --------------------
    def set_config(self, cfg):
        """
        Attach a Config-like object to draw threshold guides if present:
            cfg.EAR_THRESHOLD, cfg.LIGHTING_BRIGHTNESS_THRESHOLD
        """
        self._cfg = cfg

    def setup_graphs(self):
        """Create the 2x2 dashboard figure and lines."""
        plt.style.use("dark_background")
        self.fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8))
        self.fig.patch.set_facecolor("#1e1e1e")

        # EAR
        ax1.set_title("Eye Aspect Ratio (EAR)", color="white", fontsize=12)
        ax1.set_ylim(0, 0.5)
        ax1.set_xlabel("Frames", color="white")
        ax1.set_ylabel("EAR", color="white")
        ax1.grid(True, alpha=0.25)
        ax1.tick_params(colors="white")

        # Head pose
        ax2.set_title("Head Pose Angles", color="white", fontsize=12)
        ax2.set_ylim(-60, 60)
        ax2.set_xlabel("Frames", color="white")
        ax2.set_ylabel("Angle (°)", color="white")
        ax2.grid(True, alpha=0.25)
        ax2.tick_params(colors="white")

        # Lighting
        ax3.set_title("Lighting Level", color="white", fontsize=12)
        ax3.set_ylim(0, 255)
        ax3.set_xlabel("Frames", color="white")
        ax3.set_ylabel("Brightness", color="white")
        ax3.grid(True, alpha=0.25)
        ax3.tick_params(colors="white")

        # Focus timeline
        ax4.set_title("Focus State Timeline", color="white", fontsize=12)
        ax4.set_ylim(-0.5, 2.5)
        ax4.set_yticks([0, 1, 2])
        ax4.set_yticklabels(["No Face", "Distracted", "Focused"])
        ax4.set_xlabel("Frames", color="white")
        ax4.set_ylabel("State", color="white")
        ax4.grid(True, alpha=0.25)
        ax4.tick_params(colors="white")

        # keep refs
        self.axes = [ax1, ax2, ax3, ax4]

        # lines
        self._ear_line, = ax1.plot([], [], linewidth=2, color="cyan", label="EAR")
        self._yaw_line, = ax2.plot([], [], linewidth=2, color="lime", label="Yaw")
        self._pitch_line, = ax2.plot([], [], linewidth=2, color="magenta", label="Pitch")
        self._lighting_line, = ax3.plot([], [], linewidth=2, color="yellow", label="Lighting")
        self._focus_line, = ax4.plot([], [], linewidth=2, color="white", label="State")

        # threshold guides (optional)
        if self._cfg and hasattr(self._cfg, "EAR_THRESHOLD"):
            y = self._cfg.EAR_THRESHOLD
            self._ear_thr_line = ax1.axhline(y, color="#00bcd4", linestyle="--", linewidth=1, alpha=0.8)
        if self._cfg and hasattr(self._cfg, "LIGHTING_BRIGHTNESS_THRESHOLD"):
            y = self._cfg.LIGHTING_BRIGHTNESS_THRESHOLD
            self._light_thr_line = ax3.axhline(y, color="#f7b500", linestyle="--", linewidth=1, alpha=0.8)

        ax2.legend(loc="upper right", facecolor="#1e1e1e")

        # event markers scatter on focus axis
        self._event_scatter = self.axes[3].scatter([], [], s=30, c="#ff5722")

        plt.tight_layout()
        return self.fig

    def update_data(self, ear, yaw, pitch, lighting, focus_state, event: str | None = None, emotion_times: dict = None, avg_lighting: float = None):
        """
        Push a new row of data. Thread-safe.

        focus_state in {"No Face", "Distracted", "Focused"}.
        event: optional short label (e.g., "ALERT", "STATE:Focused").
        emotion_times: dict of emotion -> total seconds
        avg_lighting: current average lighting value
        """
        with self._lock:
            # collapse very fast producers (backpressure) by dropping if we’re too far ahead
            # (deque handles maxlen, but we avoid excessive redraw churn)
            ts = time.time()
            f_map = {"No Face": 0, "Distracted": 1, "Focused": 2}

            self.current["ear"] = 0.0 if ear is None else float(ear)
            self.current["yaw"] = 0.0 if yaw is None else float(yaw)
            self.current["pitch"] = 0.0 if pitch is None else float(pitch)
            self.current["lighting"] = 0.0 if lighting is None else float(lighting)
            self.current["focus"] = focus_state or "No Face"

            self.timestamps.append(ts)
            self.ear_data.append(self.current["ear"])
            self.yaw_data.append(self.current["yaw"])
            self.pitch_data.append(self.current["pitch"])
            self.lighting_data.append(self.current["lighting"])
            self.focus_data.append(f_map.get(self.current["focus"], 0))
            self.event_labels.append(event)

            # update additional data
            if emotion_times is not None:
                self.emotion_times = emotion_times.copy()
            if avg_lighting is not None:
                self.avg_lighting = avg_lighting

    def start_animation(self, interval_ms: int = 100):
        """Start the matplotlib animation loop (call after setup_graphs)."""
        if self.fig is None:
            self.setup_graphs()
        self._anim = animation.FuncAnimation(
            self.fig,
            self._animate_once,
            interval=interval_ms,
            blit=True,
            cache_frame_data=False,
        )
        self.running = True

    def stop_animation(self):
        if self._anim is not None:
            self._anim.event_source.stop()
        self.running = False

    def clear_data(self):
        with self._lock:
            self.timestamps.clear()
            self.ear_data.clear()
            self.yaw_data.clear()
            self.pitch_data.clear()
            self.lighting_data.clear()
            self.focus_data.clear()
            self.event_labels.clear()

    def get_figure(self):
        return self.fig

    def save_snapshot(self, path="realtime_panel.png", dpi=150):
        """Save a snapshot of the current figure."""
        if self.fig is not None:
            self.fig.savefig(path, dpi=dpi, facecolor=self.fig.get_facecolor(), bbox_inches="tight")

    # -------------------- internal / animation --------------------
    def _animate_once(self, _frame_idx):
        with self._lock:
            n = len(self.timestamps)
            x = list(range(n))
            if n == 0:
                # nothing to draw yet
                return self._blit_artists()

            # set data
            self._ear_line.set_data(x, list(self.ear_data))
            self._yaw_line.set_data(x, list(self.yaw_data))
            self._pitch_line.set_data(x, list(self.pitch_data))
            self._lighting_line.set_data(x, list(self.lighting_data))
            self._focus_line.set_data(x, list(self.focus_data))

            # dynamic x-lims (show last max_data_points)
            x0 = max(0, n - self.max_data_points)
            x1 = max(self.max_data_points, n)
            for ax in self.axes:
                ax.set_xlim(x0, x1)

            # gentle auto y-lims for pose & lighting & EAR
            def _auto_ylim(ax, series, default_low, default_high, pad_ratio=0.1):
                if len(series) == 0:
                    ax.set_ylim(default_low, default_high)
                    return
                v = np.array(series, dtype=float)
                vmin, vmax = np.nanmin(v), np.nanmax(v)
                if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
                    ax.set_ylim(default_low, default_high)
                    return
                pad = (vmax - vmin) * pad_ratio or 1.0
                ax.set_ylim(vmin - pad, vmax + pad)

            _auto_ylim(self.axes[0], self.ear_data, 0.0, 0.5)
            _auto_ylim(self.axes[1], list(self.yaw_data) + list(self.pitch_data), -60, 60)
            _auto_ylim(self.axes[2], self.lighting_data, 0, 255)
            # focus axis is fixed (-0.5, 2.5)

            # update threshold lines if present
            if self._ear_thr_line is not None and self._cfg:
                self._ear_thr_line.set_ydata([self._cfg.EAR_THRESHOLD, self._cfg.EAR_THRESHOLD])
            if self._light_thr_line is not None and self._cfg:
                y = getattr(self._cfg, "LIGHTING_BRIGHTNESS_THRESHOLD", None)
                if y is not None:
                    self._light_thr_line.set_ydata([y, y])

            # update event markers on focus axis
            ex, ey = [], []
            for i, label in enumerate(self.event_labels):
                if label:  # not None / not empty
                    ex.append(i)
                    # plot slightly above state value so it pops
                    ey.append(self.focus_data[i] + 0.15)
            offsets = np.c_[ex, ey] if len(ex) else np.empty((0, 2))
            self._event_scatter.set_offsets(offsets)

            # update titles with real-time emotion times and avg lighting
            if self.emotion_times:
                top_emotion = max(self.emotion_times, key=self.emotion_times.get, default=None)
                if top_emotion:
                    self.axes[0].set_title(f"Eye Aspect Ratio (EAR) | {top_emotion}: {self.emotion_times[top_emotion]:.1f}s", color="white", fontsize=10)
                else:
                    self.axes[0].set_title("Eye Aspect Ratio (EAR)", color="white", fontsize=12)
            else:
                self.axes[0].set_title("Eye Aspect Ratio (EAR)", color="white", fontsize=12)

            self.axes[2].set_title(f"Lighting Level: Avg {self.avg_lighting:.2f}", color="white", fontsize=12)

        return self._blit_artists()

    def _blit_artists(self):
        artists = [
            self._ear_line,
            self._yaw_line,
            self._pitch_line,
            self._lighting_line,
            self._focus_line,
            self._event_scatter,
        ]
        # include threshold lines if they exist
        if self._ear_thr_line is not None:
            artists.append(self._ear_thr_line)
        if self._light_thr_line is not None:
            artists.append(self._light_thr_line)
        return artists
