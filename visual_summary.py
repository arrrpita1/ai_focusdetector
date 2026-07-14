# visual_summary.py
import os
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------
# Utilities
# -----------------------------
def fmt_seconds(total: int) -> str:
    total = int(max(0, total))
    m, s = divmod(total, 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h}h {m}m {s}s"
    if m:
        return f"{m}m {s}s"
    return f"{s}s"

def safe_pct(n: float, d: float) -> float:
    return 0.0 if d <= 0 else (n / d) * 100.0

# -----------------------------
# Theme
# -----------------------------
DARK_BG = "#1e1e1e"
COLORS = {
    "focused": "#2ecc71",
    "distracted": "#e74c3c",
    "no_face":  "#95a5a6",
    "text":     "#ffffff",
    "grid":     "#34495e",
    "accent":   "#3498db",
    "cyan":     "#00e5ff",
    "yellow":   "#ffd54f",
    "magenta":  "#ff6ee7",
    "lime":     "#aaff66",
}

plt.rcParams.update({
    "figure.facecolor": DARK_BG,
    "axes.facecolor": DARK_BG,
    "axes.edgecolor": COLORS["text"],
    "axes.labelcolor": COLORS["text"],
    "xtick.color": COLORS["text"],
    "ytick.color": COLORS["text"],
    "text.color": COLORS["text"],
})

# -----------------------------
# Data container (optional)
# -----------------------------
@dataclass
class SessionKPIs:
    total: int
    focused: int
    distracted: int
    no_face: int
    focus_pct: float
    switches: int
    longest_focus_streak: int
    avg_ear: Optional[float]
    avg_yaw: Optional[float]
    avg_pitch: Optional[float]
    avg_lighting: Optional[float]

# -----------------------------
# Main summary class
# -----------------------------
class VisualSessionSummary:
    """
    Creates comprehensive visual summaries from per_state_records
    (list of dicts: {'status': str, 'duration_sec': int}).
    """

    def __init__(self):
        self.paths = {
            "dashboard": "session_comprehensive_summary.png",
            "timeline": "session_focus_timeline.png",
            "card": "session_metrics_card.png",
        }

    # -------------------------
    # Public entry points
    # -------------------------
    def create_from_records(
        self,
        per_state_records: List[Dict],
        longest_focus_streak: int = 0,
        save_dir: str = ".",
        metrics_data: Optional[Dict] = None,
    ) -> Dict[str, str]:
        """Build visuals using in-memory per_state_records (and optional metrics data)."""
        if not per_state_records:
            print("[Visual] No records provided; skipping visuals.")
            return {}

        # Aggregate state durations
        kpis = self._compute_kpis_from_records(per_state_records, longest_focus_streak, metrics_data)
        # Build timeline scaffolding from records
        timeline = self._build_timeline(per_state_records)

        out = {}
        out["dashboard"] = self._plot_dashboard(kpis, timeline, save_dir)
        out["timeline"]  = self._plot_timeline(timeline, save_dir)
        out["card"]      = self._plot_summary_card(kpis, save_dir)
        return out

    # -------------------------
    # KPI & timeline helpers
    # -------------------------
    def _compute_kpis_from_records(
        self,
        records: List[Dict],
        longest_focus_streak: int,
        metrics_data: Optional[Dict] = None,
    ) -> SessionKPIs:
        total = sum(int(r.get("duration_sec", 0) or 0) for r in records)
        focused = sum(int(r["duration_sec"]) for r in records if r.get("status") == "Focused")
        distracted = sum(int(r["duration_sec"]) for r in records if r.get("status") == "Distracted")
        no_face = sum(int(r["duration_sec"]) for r in records if r.get("status") == "No Face")
        focus_pct = safe_pct(focused, total)

        switches = 0
        last = None
        for r in records:
            st = r.get("status")
            if last is not None and st != last:
                switches += 1
            last = st

        # Averages from metrics data if provided
        avg_ear = avg_yaw = avg_pitch = avg_lighting = None
        if metrics_data:
            avg_ear = metrics_data.get("avg_ear")
            avg_yaw = metrics_data.get("avg_yaw")
            avg_pitch = metrics_data.get("avg_pitch")
            avg_lighting = metrics_data.get("avg_lighting")

        return SessionKPIs(
            total=total,
            focused=focused,
            distracted=distracted,
            no_face=no_face,
            focus_pct=focus_pct,
            switches=switches,
            longest_focus_streak=int(longest_focus_streak or 0),
            avg_ear=avg_ear,
            avg_yaw=avg_yaw,
            avg_pitch=avg_pitch,
            avg_lighting=avg_lighting,
        )

    def _build_timeline(self, records: List[Dict]) -> List[Dict]:
        t = 0
        timeline = []
        for r in records:
            dur = int(r.get("duration_sec", 0) or 0)
            status = r.get("status", "No Face")
            timeline.append({
                "start": t,
                "end": t + dur,
                "duration": dur,
                "status": status,
            })
            t += dur
        return timeline

    # -------------------------
    # Plotting
    # -------------------------
    def _plot_dashboard(self, k: SessionKPIs, timeline: List[Dict], save_dir: str) -> str:
        path = os.path.join(save_dir, self.paths["dashboard"])
        fig = plt.figure(figsize=(20, 12))
        fig.patch.set_facecolor(DARK_BG)

        # --- 1) Overview Pie ---
        ax1 = fig.add_subplot(2, 3, 1)
        sizes = [k.focused, k.distracted, k.no_face]
        labels = [
            f"Focused\n{fmt_seconds(k.focused)}",
            f"Distracted\n{fmt_seconds(k.distracted)}",
            f"No Face\n{fmt_seconds(k.no_face)}",
        ]
        cols = [COLORS["focused"], COLORS["distracted"], COLORS["no_face"]]
        if sum(sizes) == 0:
            sizes = [1, 0, 0]
        wedges, texts, autots = ax1.pie(
            sizes,
            labels=labels,
            colors=cols,
            autopct="%1.1f%%",
            startangle=90,
            wedgeprops={"linewidth": 0.8, "edgecolor": DARK_BG},
            textprops={"color": COLORS["text"], "fontsize": 10},
        )
        ax1.set_title("Session Overview", fontsize=14, pad=16)

        # --- 2) Timeline ---
        ax2 = fig.add_subplot(2, 3, 2)
        self._draw_timeline_on_ax(ax2, timeline, title="Focus Timeline", show_legend=True)

        # --- 3) KPI Block ---
        ax3 = fig.add_subplot(2, 3, 3)
        ax3.axis("off")
        kpi_lines = [
            f"Total Session:   {fmt_seconds(k.total)}",
            f"Focused:         {fmt_seconds(k.focused)} ({k.focus_pct:.1f}%)",
            f"Distracted:      {fmt_seconds(k.distracted)} ({safe_pct(k.distracted,k.total):.1f}%)",
            f"No Face:         {fmt_seconds(k.no_face)} ({safe_pct(k.no_face,k.total):.1f}%)",
            f"State Switches:  {k.switches}",
            f"Longest Focus:   {fmt_seconds(k.longest_focus_streak)}",
            f"Avg EAR:         {k.avg_ear:.3f}" if k.avg_ear is not None else "Avg EAR:         --",
            f"Avg Yaw:         {k.avg_yaw:.1f}°" if k.avg_yaw is not None else "Avg Yaw:         --",
            f"Avg Pitch:       {k.avg_pitch:.1f}°" if k.avg_pitch is not None else "Avg Pitch:       --",
            f"Avg Lighting:    {k.avg_lighting:.0f}" if k.avg_lighting is not None else "Avg Lighting:    --",
        ]
        ax3.text(0.05, 0.95, "Session Metrics", fontsize=14, weight="bold", va="top")
        y = 0.85
        for line in kpi_lines:
            ax3.text(0.05, y, line, fontsize=12)
            y -= 0.08

        # --- 4) Performance bars (bottom row, full width) ---
        ax4 = fig.add_subplot(2, 1, 2)
        cats = ["Focus Quality", "Distraction Level", "Session Stability"]
        values = [
            min(100.0, k.focus_pct),
            min(100.0, safe_pct(k.distracted, k.total)),
            # “Stability” favors sessions that stay more on one state (~peaks near 100 when focused ~100% or distracted ~100%)
            100.0 - abs(50.0 - k.focus_pct) * 2.0 if k.total > 0 else 0.0,
        ]
        colors = [COLORS["focused"], COLORS["distracted"], COLORS["accent"]]
        bars = ax4.barh(cats, values, color=colors, alpha=0.9)
        for b, v in zip(bars, values):
            ax4.text(v + 1, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center")
        ax4.set_xlim(0, 100)
        ax4.set_title("Performance Indicators", fontsize=14)
        ax4.grid(True, alpha=0.25, color=COLORS["grid"])

        plt.tight_layout()
        fig.savefig(path, dpi=220, bbox_inches="tight", facecolor=DARK_BG)
        plt.close(fig)
        return path

    def _plot_timeline(self, timeline: List[Dict], save_dir: str) -> str:
        path = os.path.join(save_dir, self.paths["timeline"])
        fig, ax = plt.subplots(figsize=(18, 3))
        self._draw_timeline_on_ax(ax, timeline, title="Session Timeline", show_legend=True, compact=True)
        plt.tight_layout()
        fig.savefig(path, dpi=220, bbox_inches="tight", facecolor=DARK_BG)
        plt.close(fig)
        return path

    def _plot_summary_card(self, k: SessionKPIs, save_dir: str) -> str:
        path = os.path.join(save_dir, self.paths["card"])
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.axis("off")
        ax.set_title("Study Session Summary", fontsize=14, pad=12)

        lines = [
            f"Total:       {fmt_seconds(k.total)}",
            f"Focused:     {fmt_seconds(k.focused)} ({k.focus_pct:.1f}%)",
            f"Distracted:  {fmt_seconds(k.distracted)}",
            f"No Face:     {fmt_seconds(k.no_face)}",
            f"Longest Streak: {fmt_seconds(k.longest_focus_streak)}",
        ]
        y = 0.85
        for line in lines:
            ax.text(0.05, y, line, fontsize=12)
            y -= 0.12

        # mini pie
        sizes = [k.focused, k.distracted, k.no_face] if (k.total > 0) else [1, 0, 0]
        cols = [COLORS["focused"], COLORS["distracted"], COLORS["no_face"]]
        inset = fig.add_axes([0.62, 0.2, 0.33, 0.6], facecolor=DARK_BG)
        inset.pie(
            sizes,
            colors=cols,
            startangle=90,
            autopct="%1.0f%%",
            textprops={"color": COLORS["text"], "fontsize": 9},
            wedgeprops={"linewidth": 0.8, "edgecolor": DARK_BG},
        )
        inset.set_aspect("equal")

        fig.savefig(path, dpi=200, bbox_inches="tight", facecolor=DARK_BG)
        plt.close(fig)
        return path

    def _draw_timeline_on_ax(
        self,
        ax: plt.Axes,
        timeline: List[Dict],
        title: str,
        show_legend: bool = False,
        compact: bool = False,
    ):
        ax.set_facecolor(DARK_BG)
        t_end = 0
        for seg in timeline:
            t0, t1, st = seg["start"], seg["end"], seg["status"]
            t_end = max(t_end, t1)
            color = {
                "Focused": COLORS["focused"],
                "Distracted": COLORS["distracted"],
                "No Face": COLORS["no_face"],
            }.get(st, COLORS["no_face"])
            ax.barh(0, width=(t1 - t0), left=t0, color=color, height=0.6, alpha=0.85)
        ax.set_xlim(0, max(1, t_end))
        ax.set_yticks([])
        ax.set_xlabel("Time (s)")
        ax.set_title(title, fontsize=14)
        ax.grid(True, axis="x", alpha=0.25, color=COLORS["grid"])

        if show_legend:
            patches = [
                plt.Rectangle((0, 0), 1, 1, fc=COLORS["focused"], label="Focused"),
                plt.Rectangle((0, 0), 1, 1, fc=COLORS["distracted"], label="Distracted"),
                plt.Rectangle((0, 0), 1, 1, fc=COLORS["no_face"], label="No Face"),
            ]
            ax.legend(handles=patches, loc="upper right", facecolor=DARK_BG)

        if compact:
            ax.set_title("")
            ax.set_xlabel("Seconds")
