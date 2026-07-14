import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import threading
import time
import queue
from real_time_graphs import RealTimeGraphManager

class SideBySideDisplay:
    """Manages side-by-side display of video feed and real-time graphs."""

    def __init__(self, config, graph_manager):
        self.config = config
        self.graph_manager = graph_manager
        self.root = None
        self.video_label = None
        self.canvas = None
        self.mode_switch_callback = None  # Callback for mode switching

        # Display settings
        self.display_width = 640
        self.display_height = 480

        # Threading
        self.update_thread = None
        self.running = False
        
    def setup_window(self):
        """Set up the main window with side-by-side layout."""
        self.root = tk.Tk()
        self.root.title("Focus Tracker - Side by Side View")
        self.root.configure(bg='#1e1e1e')
        
        # Main container
        main_frame = ttk.Frame(self.root, style='Dark.TFrame')
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Video frame
        video_frame = ttk.LabelFrame(main_frame, text="Live Video Feed", style='Dark.TLabelframe')
        video_frame.pack(side=tk.LEFT, padx=5, fill=tk.BOTH, expand=True)

        self.video_label = ttk.Label(video_frame)
        self.video_label.pack(padx=5, pady=5)

        # Stats label below video feed
        self.stats_label = ttk.Label(video_frame, text="Live Stats: Loading...", style='Dark.TLabel')
        self.stats_label.pack(padx=5, pady=(0,5), anchor='w')
        
        # Graphs frame
        graphs_frame = ttk.LabelFrame(main_frame, text="Real-time Analytics", style='Dark.TLabelframe')
        graphs_frame.pack(side=tk.RIGHT, padx=5, fill=tk.BOTH, expand=True)
        
        # Setup graphs
        fig = self.graph_manager.setup_graphs()
        self.canvas = FigureCanvasTkAgg(fig, master=graphs_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Control buttons
        control_frame = ttk.Frame(self.root, style='Dark.TFrame')
        control_frame.pack(fill=tk.X, padx=10, pady=5)
        
        ttk.Button(control_frame, text="Reset Graphs", 
                  command=self.reset_graphs, style='Dark.TButton').pack(side=tk.LEFT, padx=5)
        ttk.Button(control_frame, text="Toggle Mode", 
                  command=self.toggle_mode, style='Dark.TButton').pack(side=tk.LEFT, padx=5)
        ttk.Button(control_frame, text="Exit", 
                  command=self.on_closing, style='Dark.TButton').pack(side=tk.RIGHT, padx=5)
        
        # Configure styles
        style = ttk.Style()
        style.theme_use('clam')
        
        # Dark theme colors
        style.configure('Dark.TFrame', background='#1e1e1e')
        style.configure('Dark.TLabelframe', background='#1e1e1e', foreground='white')
        style.configure('Dark.TLabelframe.Label', background='#1e1e1e', foreground='white')
        style.configure('Dark.TButton', background='#2c2c2c', foreground='white')
        style.configure('Dark.TLabel', background='#1e1e1e', foreground='white')
        style.map('Dark.TButton', background=[('active', '#404040')])
        
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

        # Bind keys for mode switching and other controls
        self.root.bind('<m>', lambda e: self._handle_key_m())
        self.root.bind('<q>', lambda e: self.on_closing())
        self.root.focus_set()  # Ensure window has focus for key events
        self.root.focus_force()  # Force focus to the window
        self.root.lift()  # Bring window to front
        self.root.attributes('-topmost', True)  # Make temporarily on top
        self.root.after(100, lambda: self.root.attributes('-topmost', False))  # Remove topmost after 100ms

    def _handle_key_m(self):
        """Handle 'm' key press to toggle display mode."""
        if self.mode_switch_callback:
            target = "overlay"  # Switch from side_by_side to overlay
            self.mode_switch_callback(target)

    def set_mode_switch_callback(self, callback):
        """Set the callback for mode switching."""
        self.mode_switch_callback = callback

    def update_video_frame(self, frame):
        """Update the video frame in the GUI."""
        if self.video_label is not None and frame is not None:
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Resize if needed
            if frame_rgb.shape[1] != self.display_width or frame_rgb.shape[0] != self.display_height:
                frame_rgb = cv2.resize(frame_rgb, (self.display_width, self.display_height))
            
            # Convert to PIL Image and then to tkinter PhotoImage
            from PIL import Image, ImageTk
            image = Image.fromarray(frame_rgb)
            photo = ImageTk.PhotoImage(image=image)
            
            self.video_label.configure(image=photo)
            self.video_label.image = photo  # Keep a reference
    
    def start_display(self):
        """Start the display window (for backward compatibility)."""
        self.start_display_main_thread()

    def start_display_main_thread(self, focus_tracker=None):
        """Start the display window in the main thread with proper frame updates."""
        if self.root is None:
            self.setup_window()
        
        self.focus_tracker = focus_tracker
        self.graph_manager.start_animation()
        self.running = True
        
        # Start frame update loop using tkinter's after method
        self.update_frame_from_queue()
        
        # Start the main Tkinter loop
        try:
            self.root.mainloop()
        except Exception as e:
            print(f"[ERROR] Tkinter mainloop failed: {e}")
            self.running = False

    def update_frame_from_queue(self):
        """Update the video frame from the thread-safe queue."""
        if not self.running or self.root is None:
            return

        # Check if mode switch is requested and exit if so
        if self.focus_tracker and hasattr(self.focus_tracker, '_mode_switch_requested') and self.focus_tracker._mode_switch_requested:
            self.on_closing()
            return

        try:
            # Try to get the latest frame from the queue
            if self.focus_tracker and hasattr(self.focus_tracker, 'frame_queue'):
                try:
                    frame = self.focus_tracker.frame_queue.get_nowait()
                    self.update_video_frame(frame)
                except queue.Empty:
                    pass  # No frame available, continue with current frame

            # Update stats label
            if self.focus_tracker and hasattr(self.focus_tracker, '_get_cumulative_totals'):
                now = time.time()
                focused, distracted = self.focus_tracker._get_cumulative_totals(now)
                stats_text = f"Streak: {self.focus_tracker.current_streak}s | Longest: {self.focus_tracker.longest_streak}s | Focused: {focused}s | Distracted: {distracted}s"
                if self.stats_label:
                    self.stats_label.configure(text=stats_text)
        except Exception as e:
            print(f"[WARN] Frame update error: {e}")

        # Schedule the next update
        if self.running and self.root:
            self.root.after(33, self.update_frame_from_queue)  # ~30 FPS
    
    def schedule_update(self):
        """Schedule periodic updates using tkinter's after method."""
        if self.running and self.root:
            try:
                self.root.update_idletasks()
                if self.running:  # Check again in case it changed during update_idletasks
                    self.root.after(10, self.schedule_update)  # 10ms update interval
            except tk.TclError:
                # Tkinter is shutting down
                self.running = False
    
    def reset_graphs(self):
        """Reset the graph data."""
        self.graph_manager.clear_data()
    
    def toggle_mode(self):
        """Toggle display mode."""
        if self.mode_switch_callback:
            target = "overlay"  # Switch from side_by_side to overlay
            self.mode_switch_callback(target)
    
    def is_running(self):
        """Check if the display is running."""
        return self.running
    
    def on_closing(self):
        """Handle window closing."""
        self.running = False
        
        # Stop graph animation
        try:
            if hasattr(self.graph_manager, 'stop_animation'):
                self.graph_manager.stop_animation()
        except:
            pass
            
        # Clean up matplotlib
        try:
            import matplotlib.pyplot as plt
            plt.close('all')
        except:
            pass
            
        if self.root:
            try:
                self.root.quit()
                self.root.destroy()
            except:
                pass
    
    def close(self):
        """Close the display."""
        self.on_closing()

class SimpleSideBySide:
    """Simpler side-by-side display using only OpenCV windows."""
    
    def __init__(self, config, graph_manager):
        self.config = config
        self.graph_manager = graph_manager
        
    def display_side_by_side(self, frame):
        """Display video and graphs side by side using OpenCV windows."""
        # Create a combined display
        if self.graph_manager.fig is None:
            self.graph_manager.setup_graphs()
        
        # Convert matplotlib figure to image
        self.graph_manager.fig.canvas.draw()
        graph_img = np.frombuffer(self.graph_manager.fig.canvas.tostring_rgb(), dtype=np.uint8)
        graph_img = graph_img.reshape(self.graph_manager.fig.canvas.get_width_height()[::-1] + (3,))
        graph_img = cv2.cvtColor(graph_img, cv2.COLOR_RGB2BGR)
        
        # Resize video frame to match graph height
        h, w = graph_img.shape[:2]
        frame_resized = cv2.resize(frame, (int(w * 0.75), h))
        
        # Combine side by side
        combined = np.hstack([frame_resized, graph_img])
        
        return combined
