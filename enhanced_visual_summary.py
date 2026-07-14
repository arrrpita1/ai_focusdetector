"""
Enhanced Visual Summary System for Focus Tracking
Provides comprehensive real-time and post-session visual analytics
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import seaborn as sns
from typing import Dict, List, Tuple, Optional
import os
from config import VISUAL_SUMMARY_PATH, SESSION_SUMMARY_PATH

class EnhancedVisualSummary:
    """Enhanced visual summary with real-time updates and multiple formats"""
    
    def __init__(self, session_data: Dict = None):
        self.session_data = session_data or {}
        self.colors = {
            'focused': '#2E8B57',
            'distracted': '#FF6B6B',
            'neutral': '#4ECDC4',
            'background': '#F8F9FA',
            'text': '#2C3E50',
            'grid': '#E9ECEF',
            'accent': '#3498db',
            'warning': '#f39c12',
            'success': '#27ae60'
        }
        plt.style.use('seaborn-v0_8')
        
    def create_comprehensive_dashboard(self, per_state_records: List[Dict], 
                                     session_metrics: Dict) -> str:
        """Create comprehensive dashboard with multiple visualizations"""
        
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        fig.suptitle('Focus Session Analytics Dashboard', fontsize=20, 
                    fontweight='bold', y=0.98)
        
        # 1. Focus Timeline
        self._create_focus_timeline(axes[0,0], per_state_records)
        
        # 2. State Distribution Pie Chart
        self._create_state_distribution(axes[0,1], per_state_records)
        
        # 3. Focus Intensity Over Time
        self._create_focus_intensity(axes[0,2], per_state_records)
        
        # 4. Productivity Metrics
        self._create_productivity_metrics(axes[1,0], session_metrics)
        
        # 5. Distraction Pattern Analysis
        self._create_distraction_patterns(axes[1,1], per_state_records)
        
        # 6. Real-time Performance Gauge
        self._create_performance_gauge(axes[1,2], session_metrics)
        
        plt.tight_layout()
        dashboard_path = os.path.join(VISUAL_SUMMARY_PATH, 
                                     'comprehensive_dashboard.png')
        plt.savefig(dashboard_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return dashboard_path
    
    def create_real_time_update(self, current_state: str, 
                              session_data: Dict) -> str:
        """Create real-time visual update during session"""
        
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4))
        fig.suptitle('Real-Time Session Monitor', fontsize=16)
        
        # Current state indicator
        self._create_state_indicator(ax1, current_state, session_data)
        
        # Live metrics
        self._create_live_metrics(ax2, session_data)
        
        # Progress bar
        self._create_progress_bar(ax3, session_data)
        
        plt.tight_layout()
        realtime_path = os.path.join(VISUAL_SUMMARY_PATH, 'realtime_update.png')
        plt.savefig(realtime_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return realtime_path
    
    def create_interactive_summary(self, per_state_records: List[Dict], 
                                 session_metrics: Dict) -> Dict[str, str]:
        """Create interactive HTML-based summary"""
        
        from bokeh.plotting import figure, output_file, save
        from bokeh.models import HoverTool, ColumnDataSource
        from bokeh.layouts import column
        
        # Create interactive timeline
        timeline_path = self._create_interactive_timeline(per_state_records)
        
        # Create interactive metrics
        metrics_path = self._create_interactive_metrics(session_metrics)
        
        return {
            'interactive_timeline': timeline_path,
            'interactive_metrics': metrics_path
        }
    
    def _create_focus_timeline(self, ax, per_state_records: List[Dict]):
        """Create detailed focus timeline visualization"""
        
        if not per_state_records:
            ax.text(0.5, 0.5, 'No data available', ha='center', va='center')
            return
            
        times = []
        states = []
        cumulative_time = 0
        
        for record in per_state_records:
            duration = record.get('duration_sec', 0)
            state = record.get('status', 'Unknown')
            times.append(cumulative_time + duration/2)
            states.append(state)
            cumulative_time += duration
        
        # Create color mapping
        state_colors = {
            'Focused': self.colors['focused'],
            'Distracted': self.colors['distracted'],
            'No Face': self.colors['neutral']
        }
        
        colors = [state_colors.get(state, self.colors['text']) for state in states]
        
        ax.scatter(times, [1]*len(times), c=colors, s=100, alpha=0.7)
        ax.set_title('Focus Timeline')
        ax.set_xlabel('Time (seconds)')
        ax.set_yticks([])
        ax.grid(True, alpha=0.3)
    
    def _create_state_distribution(self, ax, per_state_records: List[Dict]):
        """Create state distribution pie chart"""
        
        if not per_state_records:
            ax.text(0.5, 0.5, 'No data available', ha='center', va='center')
            return
            
        state_counts = {}
        for record in per_state_records:
            state = record.get('status', 'Unknown')
            duration = record.get('duration_sec', 0)
            state_counts[state] = state_counts.get(state, 0) + duration
        
        if not state_counts:
            return
            
        states = list(state_counts.keys())
        durations = list(state_counts.values())
        colors = [self.colors.get(state.lower(), self.colors['text']) for state in states]
        
        ax.pie(durations, labels=states, colors=colors, autopct='%1.1f%%')
        ax.set_title('Time Distribution by State')
    
    def _create_focus_intensity(self, ax, per_state_records: List[Dict]):
        """Create focus intensity over time visualization"""
        
        if not per_state_records:
            ax.text(0.5, 0.5, 'No data available', ha='center', va='center')
            return
            
        times = []
        intensities = []
        cumulative_time = 0
        
        for record in per_state_records:
            duration = record.get('duration_sec', 0)
            state = record.get('status', 'Unknown')
            
            # Assign intensity values
            intensity = 1.0 if state == 'Focused' else 0.3 if state == 'Distracted' else 0.1
            times.append(cumulative_time + duration/2)
            intensities.append(intensity)
            cumulative_time += duration
        
        ax.plot(times, intensities, marker='o', linewidth=2, markersize=4)
        ax.set_title('Focus Intensity Over Time')
        ax.set_xlabel('Time (seconds)')
        ax.set_ylabel('Intensity')
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.2)
    
    def _create_productivity_metrics(self, ax, session_metrics: Dict):
        """Create productivity metrics visualization"""
        
        metrics = [
            'Focus Score',
            'Productivity Index',
            'Distraction Rate',
            'Session Quality'
        ]
        
        values = [
            session_metrics.get('focus_score', 0),
            session_metrics.get('productivity_index', 0),
            session_metrics.get('distraction_rate', 0),
            session_metrics.get('session_quality', 0)
        ]
        
        colors = [self.colors['success'], self.colors['accent'], 
                 self.colors['warning'], self.colors['focused']]
        
        bars = ax.barh(metrics, values, color=colors)
        ax.set_title('Productivity Metrics')
        ax.set_xlim(0, 100)
        
        # Add value labels
        for bar, value in zip(bars, values):
            ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2, 
                   f'{value:.1f}%', va='center')
    
    def _create_distraction_patterns(self, ax, per_state_records: List[Dict]):
        """Create distraction pattern analysis"""
        
        if not per_state_records:
            ax.text(0.5, 0.5, 'No data available', ha='center', va='center')
            return
            
        # Analyze distraction patterns
        distraction_times = []
        for i, record in enumerate(per_state_records):
            if record.get('status') == 'Distracted':
                distraction_times.append(i)
        
        if distraction_times:
            ax.hist(distraction_times, bins=min(10, len(distraction_times)), 
                   color=self.colors['distracted'], alpha=0.7)
            ax.set_title('Distraction Pattern Distribution')
            ax.set_xlabel('Time Segment')
            ax.set_ylabel('Frequency')
        else:
            ax.text(0.5, 0.5, 'No distractions recorded', ha='center', va='center')
    
    def _create_performance_gauge(self, ax, session_metrics: Dict):
        """Create performance gauge visualization"""
        
        focus_score = session_metrics.get('focus_score', 0)
        
        # Create gauge
        theta = np.linspace(0, np.pi, 100)
        r = np.ones(100)
        
        ax.plot(theta, r, color=self.colors['grid'], linewidth=3)
        
        # Performance indicator
        score_angle = (focus_score / 100) * np.pi
        ax.plot([0, score_angle], [0, 0.8], color=self.colors['success'], 
               linewidth=4)
        
        # Add score text
        ax.text(np.pi/2, 0.5, f'{focus_score:.1f}%', ha='center', va='center',
               fontsize=20, fontweight='bold')
        
        ax.set_ylim(0, 1)
        ax.set_title('Focus Performance')
        ax.set_xticks([])
        ax.set_yticks([])
    
    def _create_state_indicator(self, ax, current_state: str, session_data: Dict):
        """Create current state indicator"""
        
        state_colors = {
            'Focused': self.colors['success'],
            'Distracted': self.colors['distracted'],
            'No Face': self.colors['neutral']
        }
        
        color = state_colors.get(current_state, self.colors['text'])
        
        circle = plt.Circle((0.5, 0.5), 0.3, color=color)
        ax.add_patch(circle)
        ax.text(0.5, 0.5, current_state, ha='center', va='center', 
               fontsize=12, fontweight='bold')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title('Current State')
        ax.set_xticks([])
        ax.set_yticks([])
    
    def _create_live_metrics(self, ax, session_data: Dict):
        """Create live metrics display"""
        
        metrics = [
            f'Session Time: {session_data.get("session_time", "0:00")}',
            f'Focus Score: {session_data.get("focus_score", 0):.1f}%',
            f'Distractions: {session_data.get("distraction_count", 0)}',
            f'Current Streak: {session_data.get("current_streak", 0)}s'
        ]
        
        for i, metric in enumerate(metrics):
            ax.text(0.1, 0.8 - i*0.2, metric, fontsize=10)
        
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title('Live Metrics')
        ax.set_xticks([])
        ax.set_yticks([])
    
    def _create_progress_bar(self, ax, session_data: Dict):
        """Create session progress bar"""
        
        progress = session_data.get('progress', 0)
        
        # Background
        ax.barh(0.5, 100, height=0.3, color=self.colors['grid'], alpha=0.3)
        
        # Progress
        ax.barh(0.5, progress, height=0.3, color=self.colors['success'])
        
        # Progress text
        ax.text(50, 0.5, f'{progress:.1f}%', ha='center', va='center')
        
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 1)
        ax.set_title('Session Progress')
        ax.set_xticks([])
        ax.set_yticks([])
    
    def create_comparison_view(self, session_data_list: List[Dict]) -> str:
        """Create comparison view for multiple sessions"""
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        fig.suptitle('Session Comparison Dashboard', fontsize=18)
        
        # Session comparison
        session_names = [f'Session {i+1}' for i in range(len(session_data_list))]
        focus_scores = [s.get('focus_score', 0) for s in session_data_list]
        durations = [s.get('total_duration', 0) for s in session_data_list]
        
        # Focus scores comparison
        axes[0,0].bar(session_names, focus_scores, color=self.colors['accent'])
        axes[0,0].set_title('Focus Scores Comparison')
        axes[0,0].set_ylabel('Focus Score (%)')
        
        # Duration comparison
        axes[0,1].bar(session_names, durations, color=self.colors['success'])
        axes[0,1].set_title('Session Duration Comparison')
        axes[0,1].set_ylabel('Duration (seconds)')
        
        # Productivity trend
        if len(session_data_list) > 1:
            axes[1,0].plot(session_names, focus_scores, marker='o', 
                          linewidth=2, markersize=8)
            axes[1,0].set_title('Focus Score Trend')
            axes[1,0].set_ylabel('Focus Score (%)')
        
        # State distribution heatmap
        state_data = []
        for session in session_data_list:
            states = session.get('state_distribution', {})
            state_data.append([states.get('Focused', 0), 
                             states.get('Distracted', 0), 
                             states.get('No Face', 0)])
        
        if state_data:
            im = axes[1,1].imshow(np.array(state_data).T, cmap='RdYlGn', 
                                aspect='auto')
            axes[1,1].set_title('State Distribution Heatmap')
            axes[1,1].set_xticks(range(len(session_names)))
            axes[1,1].set_xticklabels(session_names)
            axes[1,1].set_yticks([0, 1, 2])
            axes[1,1].set_yticklabels(['Focused', 'Distracted', 'No Face'])
        
        plt.tight_layout()
        comparison_path = os.path.join(VISUAL_SUMMARY_PATH, 
                                     'session_comparison.png')
        plt.savefig(comparison_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return comparison_path
    
    def export_summary_data(self, per_state_records: List[Dict], 
                          session_metrics: Dict) -> Dict:
        """Export summary data for external use"""
        
        return {
            'session_overview': {
                'total_duration': sum(r.get('duration_sec', 0) for r in per_state_records),
                'focus_percentage': session_metrics.get('focus_score', 0),
                'distraction_count': len([r for r in per_state_records 
                                        if r.get('status') == 'Distracted']),
                'state_transitions': len(set(r.get('status') for r in per_state_records))
            },
            'state_distribution': {
                state: sum(r.get('duration_sec', 0) for r in per_state_records 
                          if r.get('status') == state)
                for state in ['Focused', 'Distracted', 'No Face']
            },
            'metrics': session_metrics,
            'timestamp': datetime.now().isoformat()
        }

# Usage example and integration
def integrate_enhanced_visuals(final_instance):
    """Integrate enhanced visuals into final.py"""
    
    from enhanced_visual_summary import EnhancedVisualSummary
    
    # Create enhanced visual summary instance
    visual_summary = EnhancedVisualSummary()
    
    # Use in session cleanup
    def enhanced_cleanup():
        if hasattr(final_instance, 'per_state_records'):
            visual_summary.create_comprehensive_dashboard(
                final_instance.per_state_records,
                final_instance.session_metrics
            )
    
    return visual_summary
