# side_by_side_display.py
import cv2
import numpy as np
import threading
import time
import tkinter as tk
from tkinter import ttk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

try:
    # Pillow only when converting frames to Tk images
    from PIL import Image, ImageTk
    _HAS_PIL = True
except Exception:
    _HAS_PIL = False


class SideBySideDisplay:
    """
    Tkinter window that shows a live video frame (left) and real-time graphs (right).

    Usage:
      sbs = SideBySideDisplay(config, graph_manager, on_toggle_hud=callback)
      sbs.start()                      # creates window & starts periodic updates
      ...
      sbs.set_frame(bgr_frame)         # call this from your main camera loop whenever you have a new frame
      ...
      sbs.close()                      # shuts down window from code

    Notes:
      - Tkinter must run on the main thread. This class uses `root.after(...)`
        (no Tk calls from background threads).
      - `graph_manager` is assumed to implement:
           setup_graphs() -> matplotlib Figure
           start_animation()  (optional; no-op is fine)
           clear_data()       (optional)
           fig                (matplotlib Figure) after setup_graphs()
    """

    def __init__(self, config, graph_manager, on_toggle_hud=None):
        self.config = config
        self.graph_manager = graph_manager
        self.on_toggle_hud = on_toggle_hud  # optional callback

        # Tk bits
        self.root: tk.Tk | None = None
        self.video_label: ttk.Label | None = None
        self.canvas_widget = None
        self.canvas: FigureCanvasTkAgg | None = None

        # Display size (can be overridden via config)
        self.display_width = getattr(config, "FRAME_WIDTH", 640)
        self.display_height = getattr(config, "FRAME_HEIGHT", 480)

        # Frame buffer (last frame) + lock
        self._frame_lock = threading.Lock()
        self._last_bgr_frame = None

        # Control flags & timing
        self._running = False
        self._update_period_ms = max(16, int(getattr(config, "GRAPH_UPDATE_INTERVAL", 100)))  # ~10fps default

    # -------------- Public API --------------
    def start(self):
        """Create the window and start the Tk event loop. Call this from the main thread."""
        if self.root is not None:
            return  # already started

        self._setup_window()
        # prepare graphs
        fig = self.graph_manager.setup_graphs()
        self.canvas = FigureCanvasTkAgg(fig, master=self._graphs_frame)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

        # optional kick-off (if implemented)
        if hasattr(self.graph_manager, "start_animation"):
            try:
                self.graph_manager.start_animation()
            except Exception:
                pass

        self._running = True
        self._schedule_update()
        self.root.mainloop()

    def set_frame(self, bgr_frame):
        """Provide the latest BGR OpenCV frame (thread-safe)."""
        with self._frame_lock:
            self._last_bgr_frame = bgr_frame

    def reset_graphs(self):
        """Reset graph data (if supported by manager)."""
        if hasattr(self.graph_manager, "clear_data"):
            self.graph_manager.clear_data()

    def toggle_hud(self):
        """Invoke external toggle callback if provided."""
        if callable(self.on_toggle_hud):
            try:
                self.on_toggle_hud()
            except Exception as e:
                print(f"[SideBySideDisplay] toggle_hud callback error: {e}")

    def is_running(self):
        return self._running

    def close(self):
        """Close window programmatically."""
        self._on_close()

    # -------------- Internal: Tk setup & updates --------------
    def _setup_window(self):
        self.root = tk.Tk()
        self.root.title("Focus Tracker — Side-by-Side View")
        self.root.configure(bg="#1e1e1e")

        # scale on hi-DPI
        try:
            self.root.tk.call("tk", "scaling", 1.25)
        except Exception:
            pass

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Dark.TFrame", background="#1e1e1e")
        style.configure("Dark.TLabelframe", background="#1e1e1e", foreground="white")
        style.configure("Dark.TLabelframe.Label", background="#1e1e1e", foreground="white")
        style.configure("Dark.TButton", background="#2c2c2c", foreground="white")
        style.map("Dark.TButton", background=[("active", "#404040")])

        # Main container
        main_frame = ttk.Frame(self.root, style="Dark.TFrame")
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Left: video
        video_frame = ttk.LabelFrame(main_frame, text="Live Video Feed", style="Dark.TLabelframe")
        video_frame.pack(side=tk.LEFT, padx=6, fill=tk.BOTH, expand=True)
        self.video_label = ttk.Label(video_frame)
        self.video_label.pack(padx=6, pady=6, fill=tk.BOTH, expand=True)

        # Right: graphs
        self._graphs_frame = ttk.LabelFrame(main_frame, text="Real-time Analytics", style="Dark.TLabelframe")
        self._graphs_frame.pack(side=tk.RIGHT, padx=6, fill=tk.BOTH, expand=True)

        # Controls
        control_frame = ttk.Frame(self.root, style="Dark.TFrame")
        control_frame.pack(fill=tk.X, padx=10, pady=6)

        ttk.Button(control_frame, text="Reset Graphs", command=self.reset_graphs, style="Dark.TButton").pack(
            side=tk.LEFT, padx=6
        )
        ttk.Button(control_frame, text="Toggle HUD", command=self.toggle_hud, style="Dark.TButton").pack(
            side=tk.LEFT, padx=6
        )
        ttk.Button(control_frame, text="Exit", command=self._on_close, style="Dark.TButton").pack(
            side=tk.RIGHT, padx=6
        )

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _schedule_update(self):
        if not self._running or self.root is None:
            return
        self._update_once()
        # schedule next update
        self.root.after(self._update_period_ms, self._schedule_update)

    def _update_once(self):
        """One GUI update tick: draw latest frame and redraw graphs."""
        # Draw latest frame
        bgr = None
        with self._frame_lock:
            if self._last_bgr_frame is not None:
                bgr = self._last_bgr_frame.copy()

        if bgr is not None and self.video_label is not None:
            # BGR -> RGB
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            # Keep aspect ratio; fit height
            target_h = self.display_height
            scale = target_h / rgb.shape[0]
            target_w = int(rgb.shape[1] * scale)
            rgb = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_AREA)

            if _HAS_PIL:
                image = Image.fromarray(rgb)
                photo = ImageTk.PhotoImage(image=image)
                self.video_label.configure(image=photo)
                self.video_label.image = photo  # prevent GC
            else:
                # Soft fallback (less efficient): show shape text
                self.video_label.configure(text=f"Frame: {rgb.shape[1]}x{rgb.shape[0]} (Pillow not installed)")

        # Redraw matplotlib canvas if present
        if self.canvas is not None:
            try:
                # If your RealTimeGraphManager animates, canvas.draw() may be optional.
                # Call draw to ensure the latest visual is shown.
                self.canvas.draw()
            except Exception as e:
                print(f"[SideBySideDisplay] Canvas draw error: {e}")

    def _on_close(self):
        self._running = False
        # allow one cycle to stop after flags flip
        try:
            if self.root is not None:
                self.root.after_cancel(self._schedule_update)  # harmless if not scheduled
        except Exception:
            pass
        try:
            if self.root is not None:
                self.root.quit()
                self.root.destroy()
        except Exception:
            pass
        self.root = None
        self.video_label = None
        self.canvas = None
        self.canvas_widget = None


class SimpleSideBySide:
    """
    OpenCV-only fallback that composes the live frame with a rendered MPL figure.
    Useful if you don’t want a Tkinter window.

    Usage:
      s = SimpleSideBySide(config, graph_manager)
      fig = graph_manager.setup_graphs()
      while True:
          combined = s.compose(frame_bgr)
          cv2.imshow("Focus Tracker", combined)
          if cv2.waitKey(1) & 0xFF == ord('q'):
              break
    """

    def __init__(self, config, graph_manager):
        self.config = config
        self.graph_manager = graph_manager

    def compose(self, frame_bgr):
        """Return a single BGR image with video (left) + graph (right)."""
        if getattr(self.graph_manager, "fig", None) is None:
            self.graph_manager.setup_graphs()

        try:
            # render MPL figure to RGB array
            self.graph_manager.fig.canvas.draw()
            graph_rgb = np.frombuffer(
                self.graph_manager.fig.canvas.tostring_rgb(), dtype=np.uint8
            )
            graph_rgb = graph_rgb.reshape(
                self.graph_manager.fig.canvas.get_width_height()[::-1] + (3,)
            )
            graph_bgr = cv2.cvtColor(graph_rgb, cv2.COLOR_RGB2BGR)
        except Exception:
            # fallback empty panel
            graph_bgr = np.zeros((480, 640, 3), dtype=np.uint8)

        gh, gw = graph_bgr.shape[:2]
        # Fit video height to graph height while preserving aspect
        vh, vw = frame_bgr.shape[:2]
        scale = gh / vh
        vid_resized = cv2.resize(frame_bgr, (int(vw * scale), gh), interpolation=cv2.INTER_AREA)

        # pad to same height if rounding mismatch
        if vid_resized.shape[0] != gh:
            pad = gh - vid_resized.shape[0]
            vid_resized = cv2.copyMakeBorder(
                vid_resized, 0, pad, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0)
            )

        combined = np.hstack([vid_resized, graph_bgr])
        return combined
