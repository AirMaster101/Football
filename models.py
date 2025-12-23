"""
SQLAlchemy models for Football Analysis System
Defines the database schema for storing match data, detections, tracking data, and events.
"""

from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, ForeignKey, Text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
from datetime import datetime
from typing import Optional
import json

Base = declarative_base()


class Match(Base):
    """
    Represents a football match with video file and calibration data.
    """
    __tablename__ = 'matches'
    
    id = Column(Integer, primary_key=True)
    video_path = Column(String(500), nullable=False)
    calibration_matrix = Column(Text, nullable=True)  # JSON string for homography matrix
    date = Column(DateTime, default=datetime.utcnow)
    name = Column(String(200), nullable=True)  # Optional match name
    
    # Relationships
    detections = relationship("Detection", back_populates="match")
    tracking_data = relationship("TrackingData", back_populates="match")
    events = relationship("Event", back_populates="match")
    
    def set_calibration_matrix(self, matrix):
        """Store calibration matrix as JSON string"""
        self.calibration_matrix = json.dumps(matrix.tolist())
    
    def get_calibration_matrix(self):
        """Retrieve calibration matrix from JSON string"""
        if self.calibration_matrix:
            return json.loads(self.calibration_matrix)
        return None


class Detection(Base):
    """
    Raw object detection results from YOLO model.
    Stores bounding boxes for each detected object in each frame.
    """
    __tablename__ = 'detections'
    
    id = Column(Integer, primary_key=True)
    match_id = Column(Integer, ForeignKey('matches.id'), nullable=False)
    frame_number = Column(Integer, nullable=False)
    object_type = Column(String(20), nullable=False)  # 'ball' or 'player'
    bbox_raw = Column(Text, nullable=False)  # JSON string: [x1, y1, x2, y2, confidence]
    confidence = Column(Float, nullable=False)
    
    # Relationships
    match = relationship("Match", back_populates="detections")
    
    def set_bbox(self, bbox):
        """Store bounding box as JSON string"""
        self.bbox_raw = json.dumps(bbox)
    
    def get_bbox(self):
        """Retrieve bounding box from JSON string"""
        return json.loads(self.bbox_raw)


class TrackingData(Base):
    """
    Processed tracking data after applying tracking algorithms and calibration.
    Contains real-world positions in meters.
    """
    __tablename__ = 'tracking_data'
    
    id = Column(Integer, primary_key=True)
    match_id = Column(Integer, ForeignKey('matches.id'), nullable=False)
    frame_number = Column(Integer, nullable=False)
    track_id = Column(Integer, nullable=False)  # Unique ID for each tracked player/ball
    team_id = Column(Integer, nullable=True)  # Team identifier (1 or 2)
    jersey_number = Column(Integer, nullable=True)  # Player jersey number if recognized
    pixel_x = Column(Float, nullable=False)  # X position in pixels
    pixel_y = Column(Float, nullable=False)  # Y position in pixels
    real_x = Column(Float, nullable=True)  # X position in meters (after calibration)
    real_y = Column(Float, nullable=True)  # Y position in meters (after calibration)
    
    # Relationships
    match = relationship("Match", back_populates="tracking_data")


class Event(Base):
    """
    Match events detected from tracking data (passes, shots, goals, etc.).
    """
    __tablename__ = 'events'
    
    id = Column(Integer, primary_key=True)
    match_id = Column(Integer, ForeignKey('matches.id'), nullable=False)
    event_type = Column(String(20), nullable=False)  # PASS, SHOT, GOAL, etc.
    start_frame = Column(Integer, nullable=False)
    end_frame = Column(Integer, nullable=True)
    player_id = Column(Integer, nullable=True)  # Track ID of the player involved
    description = Column(Text, nullable=True)  # Additional event details
    
    # Relationships
    match = relationship("Match", back_populates="events")


class DatabaseManager:
    """
    Manages database connections and operations.
    """
    
    def __init__(self, db_path: str = "football_analysis.db"):
        self.db_path = db_path
        self.engine = create_engine(f'sqlite:///{db_path}', echo=False)
        self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
    
    def create_tables(self):
        """Create all database tables"""
        Base.metadata.create_all(bind=self.engine)
    
    def get_session(self):
        """Get a database session"""
        return self.SessionLocal()
    
    def close_session(self, session):
        """Close a database session"""
        session.close()
    
    def __enter__(self):
        """Context manager entry"""
        self.session = self.get_session()
        return self.session
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        if exc_type:
            self.session.rollback()
        else:
            self.session.commit()
        self.close_session(self.session)


# Utility functions for bulk operations
def bulk_insert_detections(session, detections_data):
    """Bulk insert detection records"""
    session.bulk_insert_mappings(Detection, detections_data)


def bulk_insert_tracking_data(session, tracking_data):
    """Bulk insert tracking data records"""
    session.bulk_insert_mappings(TrackingData, tracking_data)


def bulk_insert_events(session, events_data):
    """Bulk insert event records"""
    session.bulk_insert_mappings(Event, events_data)