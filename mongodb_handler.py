# mongodb_handler.py
# Handles MongoDB connections and operations for Focus Tracker

import pymongo
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure, OperationFailure
import threading
from typing import Dict, Any, List, Optional
import time

# Import Config class
from config import Config

class MongoDBHandler:
    """Handles MongoDB connection and operations with connection pooling and error handling"""
    
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls, mongo_uri: str, db_name: str):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialize(mongo_uri, db_name)
            return cls._instance
    
    def _initialize(self, mongo_uri: str, db_name: str):
        """Initialize MongoDB connection"""
        self.mongo_uri = mongo_uri
        self.db_name = db_name
        self.client = None
        self.db = None
        self._connect()
    
    def _connect(self):
        """Establish MongoDB connection with retry logic"""
        max_retries = 3
        retry_delay = 2
        
        print(f"[MongoDB] Attempting to connect to {self.mongo_uri}")
        for attempt in range(max_retries):
            try:
                self.client = MongoClient(
                    self.mongo_uri,
                    serverSelectionTimeoutMS=5000,
                    connectTimeoutMS=10000,
                    socketTimeoutMS=10000
                )
                # Test connection
                self.client.admin.command('ping')
                self.db = self.client[self.db_name]
                print(f"[MongoDB] Connected successfully to {self.mongo_uri}")
                
                # Check if collections exist and have data
                if self.db is not None:
                    collections = self.db.list_collection_names()
                    print(f"[MongoDB] Available collections: {collections}")
                    
                    # Check sessions collection
                    sessions_collection = self.db[Config.MONGO_COLLECTION_SESSIONS]
                    sessions_count = sessions_collection.count_documents({})
                    print(f"[MongoDB] Sessions collection count: {sessions_count}")
                    
                    # Check events collection
                    events_collection = self.db[Config.MONGO_COLLECTION_EVENTS]
                    events_count = events_collection.count_documents({})
                    print(f"[MongoDB] Events collection count: {events_count}")
                
                return True
            except ConnectionFailure as e:
                print(f"[MongoDB] Connection attempt {attempt + 1} failed: {e}")
                if attempt < max_retries - 1:
                    time.sleep(retry_delay)
                    retry_delay *= 2  # Exponential backoff
                else:
                    print("[MongoDB] Max connection retries reached")
                    self.client = None
                    self.db = None
                    return False
            except Exception as e:
                print(f"[MongoDB] Unexpected connection error: {e}")
                self.client = None
                self.db = None
                return False
    
    def is_connected(self) -> bool:
        """Check if MongoDB connection is active"""
        if self.client is None:
            return False
        try:
            self.client.admin.command('ping')
            return True
        except:
            return False
    
    def reconnect(self) -> bool:
        """Reconnect to MongoDB"""
        if self.client:
            self.client.close()
        return self._connect()
    
    def insert_log_entry(self, collection_name: str, document: Dict[str, Any]) -> bool:
        """Insert a log entry into MongoDB collection"""
        if not self.is_connected():
            if not self.reconnect():
                return False
        
        try:
            collection = self.db[collection_name]
            result = collection.insert_one(document)
            return result.acknowledged
        except OperationFailure as e:
            print(f"[MongoDB] Insert operation failed: {e}")
            return False
        except Exception as e:
            print(f"[MongoDB] Unexpected insert error: {e}")
            return False
    
    def insert_many_log_entries(self, collection_name: str, documents: List[Dict[str, Any]]) -> bool:
        """Insert multiple log entries into MongoDB collection"""
        if not self.is_connected():
            if not self.reconnect():
                return False
        
        try:
            collection = self.db[collection_name]
            result = collection.insert_many(documents)
            return result.acknowledged
        except OperationFailure as e:
            print(f"[MongoDB] Bulk insert operation failed: {e}")
            return False
        except Exception as e:
            print(f"[MongoDB] Unexpected bulk insert error: {e}")
            return False
    
    def find_log_entries(self, collection_name: str, query: Dict[str, Any] = None, 
                        sort: List[tuple] = None, limit: int = None) -> List[Dict[str, Any]]:
        """Find log entries from MongoDB collection"""
        if not self.is_connected():
            if not self.reconnect():
                return []
        
        try:
            collection = self.db[collection_name]
            cursor = collection.find(query or {})
            
            if sort:
                cursor = cursor.sort(sort)
            if limit:
                cursor = cursor.limit(limit)
            
            return list(cursor)
        except OperationFailure as e:
            print(f"[MongoDB] Find operation failed: {e}")
            return []
        except Exception as e:
            print(f"[MongoDB] Unexpected find error: {e}")
            return []
    
    def get_collection_stats(self, collection_name: str) -> Optional[Dict[str, Any]]:
        """Get collection statistics"""
        if not self.is_connected():
            if not self.reconnect():
                return None
        
        try:
            collection = self.db[collection_name]
            return collection.aggregate([{"$collStats": {"storageStats": {}}}]).next()
        except:
            return None
    
    def close(self):
        """Close MongoDB connection"""
        if self.client:
            self.client.close()
            self.client = None
            self.db = None
            print("[MongoDB] Connection closed")
