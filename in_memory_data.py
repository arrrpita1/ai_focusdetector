# in_memory_data.py
# Simple in-memory data store for testing API endpoints

from datetime import datetime, timedelta
import random

# Sample data for testing
sessions_data = [
    {
        "session_id": "1",
        "start_time": datetime.utcnow() - timedelta(hours=2),
        "end_time": datetime.utcnow() - timedelta(hours=1),
        "total_duration": 3600
    },
    {
        "session_id": "2",
        "start_time": datetime.utcnow() - timedelta(days=1, hours=3),
        "end_time": datetime.utcnow() - timedelta(days=1, hours=2),
        "total_duration": 3600
    },
    {
        "session_id": "3",
        "start_time": datetime.utcnow() - timedelta(days=2, hours=1),
        "end_time": datetime.utcnow() - timedelta(days=2),
        "total_duration": 3600
    }
]

events_data = [
    {
        "timestamp": datetime.utcnow() - timedelta(minutes=30),
        "event_type": "focus",
        "details": "User entered focus mode"
    },
    {
        "timestamp": datetime.utcnow() - timedelta(minutes=20),
        "event_type": "distraction",
        "details": "User was distracted"
    },
    {
        "timestamp": datetime.utcnow() - timedelta(minutes=10),
        "event_type": "focus",
        "details": "User returned to focus mode"
    }
]

def get_sessions():
    """Get all sessions"""
    return sessions_data

def get_todays_sessions():
    """Get today's sessions"""
    today = datetime.utcnow().date()
    return [session for session in sessions_data if session["start_time"].date() == today]

def get_weekly_summary():
    """Get weekly summary"""
    # Simplified weekly summary
    end_date = datetime.utcnow()
    start_date = end_date - timedelta(days=7)
    
    daily_stats = []
    for i in range(7):
        date = start_date + timedelta(days=i)
        # Find sessions for this date
        sessions_for_date = [s for s in sessions_data if s["start_time"].date() == date.date()]
        
        daily_stats.append({
            "date": date.strftime("%Y-%m-%d"),
            "total_sessions": len(sessions_for_date),
            "total_duration_seconds": sum(s["total_duration"] for s in sessions_for_date),
            "avg_duration_seconds": sum(s["total_duration"] for s in sessions_for_date) / len(sessions_for_date) if sessions_for_date else 0
        })
    
    return daily_stats

def get_trends(minutes=60):
    """Get trends for the last specified minutes"""
    end_time = datetime.utcnow()
    start_time = end_time - timedelta(minutes=minutes)
    return [event for event in events_data if start_time <= event["timestamp"] <= end_time]

def get_recent_events(minutes=90):
    """Get recent events for the last specified minutes"""
    end_time = datetime.utcnow()
    start_time = end_time - timedelta(minutes=minutes)
    return [event for event in events_data if start_time <= event["timestamp"] <= end_time]

def get_events():
    """Get all events"""
    return events_data
