# fastapi_app.py
# FastAPI implementation for Focus Tracker with security features

import logging
from fastapi import FastAPI, Depends, HTTPException, status, Query

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import APIKeyHeader
import pymongo
from pymongo import MongoClient
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta
import os
import threading
from config import Config
from mongodb_handler import MongoDBHandler
from oke import FocusTrackerWithSideBySide

# Initialize FastAPI app with the specified configuration
app = FastAPI(
    title="Focus Tracker API",
    version="0.1.0",
    docs_url="/docs",           # Enable Swagger UI
    redoc_url="/redoc",         # Enable ReDoc
    openapi_url="/openapi.json" # Enable OpenAPI schema
)

# Configure CORS to restrict to dashboard origin
app.add_middleware(
    CORSMiddleware,
    allow_origins=[Config.DASHBOARD_ORIGIN],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# API Key authentication
API_KEY_NAME = "X-API-Key"
api_key_header = APIKeyHeader(name=API_KEY_NAME, auto_error=False)

async def require_api_key(api_key: str = Depends(api_key_header)):
    """Dependency to check API key for protected endpoints"""
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing API key",
        )
    if api_key != Config.API_KEY:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key",
        )
    return api_key

# Initialize MongoDB connection
mongo_handler = MongoDBHandler(Config.MONGO_URI, Config.MONGO_DB_NAME)

# Get MongoDB collections
sessions_collection = mongo_handler.db[Config.MONGO_COLLECTION_SESSIONS] if mongo_handler.db is not None else None
events_collection = mongo_handler.db[Config.MONGO_COLLECTION_EVENTS] if mongo_handler.db is not None else None

logger.info(f"MongoDB connection status: {mongo_handler.is_connected()}")
logger.info(f"Sessions collection available: {sessions_collection is not None}")
logger.info(f"Events collection available: {events_collection is not None}")

# Import in-memory data store for fallback
try:
    from in_memory_data import get_sessions as get_in_memory_sessions, get_todays_sessions, get_weekly_summary, get_trends, get_recent_events, get_events as get_in_memory_events
    USE_IN_MEMORY = True
    logger.info("In-memory data store loaded successfully")
except ImportError as e:
    USE_IN_MEMORY = False
    logger.error(f"Failed to import in-memory data store: {e}")

# Check if MongoDB is available
if sessions_collection is None or events_collection is None:
    logger.warning("MongoDB collections not available, will use in-memory data store")
else:
    logger.info("MongoDB collections available")

# Global variables for tracker management
tracker_instance = None
tracker_thread = None
tracker_lock = threading.Lock()

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat()
    }

@app.get("/sessions")
async def get_sessions(api_key: str = Depends(require_api_key)):
    """Get recent sessions from the last 7 days"""
    sessions = []

    # Check if tracker is running and get current session
    with tracker_lock:
        if tracker_instance is not None and tracker_thread is not None and tracker_thread.is_alive():
            try:
                current_sessions = tracker_instance.get_current_sessions()
                sessions.extend(current_sessions)
                logger.info(f"Added {len(current_sessions)} current session(s) from tracker")
            except Exception as e:
                logger.error(f"Error getting current sessions from tracker: {e}")

    # Use in-memory data if MongoDB is not available
    if USE_IN_MEMORY or sessions_collection is None:
        logger.info("Using in-memory data for sessions")
        in_memory_sessions = get_in_memory_sessions()
        # Add duration_seconds to each session
        for session in in_memory_sessions:
            if 'total_duration' in session:
                session['duration_seconds'] = session['total_duration']
            else:
                start = session.get('start_time')
                end = session.get('end_time', datetime.utcnow())
                if start and end:
                    session['duration_seconds'] = int((end - start).total_seconds())
                else:
                    session['duration_seconds'] = 0
        sessions.extend(in_memory_sessions)
        return {"sessions": sessions}

    try:
        # Get sessions from the last 7 days
        seven_days_ago = datetime.utcnow() - timedelta(days=7)
        stored_sessions = list(sessions_collection.find(
            {"start_time": {"$gte": seven_days_ago}},
            {"_id": 0, "session_id": 1, "start_time": 1, "end_time": 1, "total_duration": 1}
        ).sort("start_time", -1).limit(50))

        # Calculate duration for each session
        for session in stored_sessions:
            if 'total_duration' not in session:
                start = session.get('start_time')
                end = session.get('end_time', datetime.utcnow())
                if start and end:
                    session['duration_seconds'] = int((end - start).total_seconds())
                else:
                    session['duration_seconds'] = 0

        sessions.extend(stored_sessions)
        return {"sessions": sessions}
    except Exception as e:
        logger.error(f"Error retrieving sessions: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/summary/today")
async def today_summary(api_key: str = Depends(require_api_key)):
    """Get today's session summary"""
    # Use in-memory data if MongoDB is not available
    if USE_IN_MEMORY or sessions_collection is None:
        logger.info("Using in-memory data for today's summary")
        sessions = get_todays_sessions()
        return {"today_summary": sessions}

    try:
        today = datetime.utcnow().date()
        sessions = list(sessions_collection.find({
            "start_time": {
                "$gte": datetime.combine(today, datetime.min.time()),
                "$lt": datetime.combine(today, datetime.max.time())
            }
        }))
        return {"today_summary": sessions}
    except Exception as e:
        logger.error(f"Error retrieving today's summary: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/summary/session/{id}")
async def session_summary(id: str, api_key: str = Depends(require_api_key)):
    """Get details for a specific session"""
    # Use in-memory data if MongoDB is not available
    if USE_IN_MEMORY or sessions_collection is None:
        logger.info("Using in-memory data for session summary")
        # Find session by ID in in-memory data
        sessions = get_in_memory_sessions()
        session = next((s for s in sessions if s.get("session_id") == id), None)
        if session:
            return session
        else:
            raise HTTPException(status_code=404, detail="Session not found")

    try:
        session = sessions_collection.find_one({"session_id": id})
        if session:
            return session
        else:
            raise HTTPException(status_code=404, detail="Session not found")
    except Exception as e:
        logger.error(f"Error retrieving session summary: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/summary/week")
async def weekly_summary(api_key: str = Depends(require_api_key)):
    """Get daily rollups for the past week"""
    # Use in-memory data if MongoDB is not available
    if USE_IN_MEMORY or sessions_collection is None:
        logger.info("Using in-memory data for weekly summary")
        weekly_data = get_weekly_summary()
        return {"weekly_summary": weekly_data}

    try:
        end_date = datetime.utcnow()
        start_date = end_date - timedelta(days=7)

        # Aggregate daily statistics
        pipeline = [
            {
                "$match": {
                    "start_time": {"$gte": start_date, "$lte": end_date}
                }
            },
            {
                "$group": {
                    "_id": {
                        "year": {"$year": "$start_time"},
                        "month": {"$month": "$start_time"},
                        "day": {"$dayOfMonth": "$start_time"}
                    },
                    "total_sessions": {"$sum": 1},
                    "total_duration": {"$sum": "$total_duration"},
                    "avg_duration": {"$avg": "$total_duration"}
                }
            },
            {
                "$sort": {"_id.year": 1, "_id.month": 1, "_id.day": 1}
            }
        ]

        daily_stats = list(sessions_collection.aggregate(pipeline))

        # Format the response
        formatted_stats = []
        for stat in daily_stats:
            date_str = f"{stat['_id']['year']}-{stat['_id']['month']:02d}-{stat['_id']['day']:02d}"
            formatted_stats.append({
                "date": date_str,
                "total_sessions": stat["total_sessions"],
                "total_duration_seconds": stat["total_duration"],
                "avg_duration_seconds": stat["avg_duration"]
            })

        return {"weekly_summary": formatted_stats}
    except Exception as e:
        logger.error(f"Error retrieving weekly summary: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/trends")
async def trends(minutes: int = Query(60, description="Number of minutes to look back for trends"),
                 api_key: str = Depends(require_api_key)):
    """Get trends for the last specified minutes"""
    # Use in-memory data if MongoDB is not available
    if USE_IN_MEMORY or events_collection is None:
        logger.info("Using in-memory data for trends")
        trends_data = get_trends(minutes)
        return {"trends": trends_data}

    try:
        end_time = datetime.utcnow()
        start_time = end_time - timedelta(minutes=minutes)
        trends_data = list(events_collection.find({
            "timestamp": {
                "$gte": start_time,
                "$lt": end_time
            }
        }))
        return {"trends": trends_data}
    except Exception as e:
        logger.error(f"Error retrieving trends: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/events/recent")
async def recent_events(minutes: int = Query(90, description="Number of minutes to look back for events"),
                        api_key: str = Depends(require_api_key)):
    """Get recent events for the last specified minutes"""
    # Use in-memory data if MongoDB is not available
    if USE_IN_MEMORY or events_collection is None:
        logger.info("Using in-memory data for recent events")
        recent_events_data = get_recent_events(minutes)
        return {"recent_events": recent_events_data}

    try:
        end_time = datetime.utcnow()
        start_time = end_time - timedelta(minutes=minutes)
        recent_events_data = list(events_collection.find({
            "timestamp": {
                "$gte": start_time,
                "$lt": end_time
            }
        }))
        return {"recent_events": recent_events_data}
    except Exception as e:
        logger.error(f"Error retrieving recent events: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/events")
async def get_events(api_key: str = Depends(require_api_key)):
    """Get recent events (limited to 100)"""
    events = []

    # Check if tracker is running and get current events
    with tracker_lock:
        if tracker_instance is not None and tracker_thread is not None and tracker_thread.is_alive():
            try:
                current_events = tracker_instance.get_current_events()
                events.extend(current_events)
                logger.info(f"Added {len(current_events)} current event(s) from tracker")
            except Exception as e:
                logger.error(f"Error getting current events from tracker: {e}")

    # Use in-memory data if MongoDB is not available
    if USE_IN_MEMORY or events_collection is None:
        logger.info("Using in-memory data for events")
        in_memory_events = get_in_memory_events()
        events.extend(in_memory_events)
        return {"events": events}

    try:
        logger.info("Querying events collection")
        stored_events = list(events_collection.find(
            {},
            {"_id": 0, "timestamp": 1, "event_type": 1, "details": 1}
        ).sort("timestamp", -1).limit(100))

        events.extend(stored_events)
        logger.info(f"Found {len(events)} events")
        return {"events": events}
    except Exception as e:
        logger.error(f"Error retrieving events: {e}")
        raise HTTPException(status_code=500, detail=str(e))

def setup_ttl_index():
    """Setup TTL index for events collection (90 days retention)"""
    try:
        if events_collection is not None:
            # Create TTL index that automatically deletes documents older than 90 days
            events_collection.create_index(
                "timestamp",
                expireAfterSeconds=90 * 24 * 60 * 60  # 90 days in seconds
            )
            logger.info("TTL index created for events collection")
    except Exception as e:
        logger.error(f"Failed to create TTL index: {e}")

# Tracker management functions
def start_tracker():
    """Start the focus tracker in a background thread"""
    global tracker_instance, tracker_thread
    with tracker_lock:
        if tracker_instance is not None and tracker_thread is not None and tracker_thread.is_alive():
            logger.info("Tracker is already running")
            return False
        try:
            tracker_instance = FocusTrackerWithSideBySide()
            tracker_thread = threading.Thread(target=tracker_instance.run, daemon=True)
            tracker_thread.start()
            logger.info("Tracker started successfully")
            return True
        except Exception as e:
            logger.error(f"Failed to start tracker: {e}")
            tracker_instance = None
            tracker_thread = None
            return False

def stop_tracker():
    """Stop the running tracker"""
    global tracker_instance, tracker_thread
    with tracker_lock:
        if tracker_instance is None or tracker_thread is None:
            logger.info("No tracker running")
            return False
        try:
            tracker_instance.running = False
            tracker_thread.join(timeout=5.0)
            if tracker_thread.is_alive():
                logger.warning("Tracker thread did not stop gracefully")
            tracker_instance = None
            tracker_thread = None
            logger.info("Tracker stopped successfully")
            return True
        except Exception as e:
            logger.error(f"Error stopping tracker: {e}")
            return False

def get_tracker_status():
    """Get the status of the tracker"""
    global tracker_instance, tracker_thread
    with tracker_lock:
        if tracker_instance is None or tracker_thread is None:
            return {"running": False, "status": "not_started"}
        if tracker_thread.is_alive():
            return {"running": True, "status": "running"}
        else:
            return {"running": False, "status": "stopped"}

# New API endpoints for tracker control
@app.post("/tracker/start")
async def start_tracker_endpoint(api_key: str = Depends(require_api_key)):
    """Start the focus tracker"""
    success = start_tracker()
    if success:
        return {"message": "Tracker started successfully"}
    else:
        raise HTTPException(status_code=500, detail="Failed to start tracker")

@app.post("/tracker/stop")
async def stop_tracker_endpoint(api_key: str = Depends(require_api_key)):
    """Stop the focus tracker"""
    success = stop_tracker()
    if success:
        return {"message": "Tracker stopped successfully"}
    else:
        raise HTTPException(status_code=500, detail="Failed to stop tracker")

@app.get("/tracker/status")
async def tracker_status_endpoint(api_key: str = Depends(require_api_key)):
    """Get the status of the focus tracker"""
    return get_tracker_status()

# Setup TTL index when API starts
@app.on_event("startup")
async def startup_event():
    setup_ttl_index()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "fastapi_app:app",
        host=Config.API_HOST,
        port=Config.API_PORT,
        reload=False
    )
