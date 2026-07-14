#!/usr/bin/env python3
# start_api.py
# Script to start the FastAPI application

import uvicorn
from config import Config

if __name__ == "__main__":
    uvicorn.run(
        "fastapi_app:app",
        host=Config.API_HOST,
        port=Config.API_PORT,
        reload=False
    )
