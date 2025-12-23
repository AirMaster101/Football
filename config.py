"""
Configuration settings for Football Analysis System
Manages development mode, model settings, and processing parameters.
"""

import os
import numpy as np
from dotenv import load_dotenv
from typing import Dict, Any, Optional
from dataclasses import dataclass

# Load environment variables from .env file
load_dotenv()


@dataclass
class Config:
    """Configuration class for football analysis system"""
    
    # Development settings
    DEV_MODE: bool = True
    MAX_VIDEO_SECONDS: int = 60  # Maximum seconds to process in dev mode
    FRAME_SKIP: int = 1  # Process every Nth frame in dev mode (Set to 1 for max accuracy)
    NUMBER_OF_FRAMES_TO_PROCESS: Optional[int] = None  # Max frames to process (override)
    
    # Environment & Camera Settings
    FISHEYE_CORRECTION: bool = False
    CAMERA_MATRIX: Optional[np.ndarray] = None  # K matrix
    DISTORTION_COEFFS: Optional[np.ndarray] = None  # D matrix
    
    # Match Settings
    TEAM_COMPOSITION: str = "4+4"  # Total players on field
    TEAM1_JERSEY_COLOR: str = "White in Red"
    TEAM2_JERSEY_COLOR: str = "Black in Turquoise"
    
    # Model settings
    MODEL_NAME_DEV: str = "yolov8n.pt"  # Nano model for dev mode
    MODEL_NAME_PROD: str = "yolov8s.pt"  # Small model for production
    
    # Database settings
    DB_PATH: str = "football_analysis.db"
    CACHE_DIR: str = "cache"
    
    # Detection settings
    CONFIDENCE_THRESHOLD: float = 0.5
    PERSON_CLASS_ID: int = 0  # YOLO class for person
    BALL_CLASS_ID: int = 32  # YOLO class for sports ball
    
    # Tracking settings
    MAX_TRACK_GAP: int = 10  # Maximum frames gap for track continuity
    TRACK_DISTANCE_THRESHOLD: float = 100.0  # Maximum pixel distance for track matching
    
    # Analysis settings
    FIELD_WIDTH_METERS: float = 105.0  # Standard football field width
    FIELD_HEIGHT_METERS: float = 68.0  # Standard football field height
    
    # Pass detection settings
    PASS_MAX_DISTANCE: float = 2.0  # Maximum distance for ball possession (meters)
    
    # Shot detection settings
    SHOT_SPEED_THRESHOLD: float = 5.0  # Minimum ball speed for shot detection (m/s)
    VIDEO_FPS: float = 25.0  # Assumed video FPS for calculations
    
    # Heatmap settings
    HEATMAP_GRID_SIZE: tuple = (10, 10)  # Grid size for player heatmaps
    
    # Advanced tracking settings
    USE_ADVANCED_TRACKER: bool = False  # Whether to use ByteTrack algorithm
    
    @classmethod
    def from_env(cls) -> 'Config':
        """Create configuration from environment variables"""
        return cls(
            DEV_MODE=os.getenv("FOOTBALL_DEV_MODE", "true").lower() == "true",
            MAX_VIDEO_SECONDS=int(os.getenv("FOOTBALL_MAX_SECONDS", "60")),
            FRAME_SKIP=int(os.getenv("FOOTBALL_FRAME_SKIP", "1")),
            MODEL_NAME_DEV=os.getenv("FOOTBALL_MODEL_DEV", "yolov8n.pt"),
            MODEL_NAME_PROD=os.getenv("FOOTBALL_MODEL_PROD", "yolov8s.pt"),
            DB_PATH=os.getenv("FOOTBALL_DB_PATH", "football_analysis.db"),
            CACHE_DIR=os.getenv("FOOTBALL_CACHE_DIR", "cache"),
            CONFIDENCE_THRESHOLD=float(os.getenv("FOOTBALL_CONF_THRESHOLD", "0.5")),
            PASS_MAX_DISTANCE=float(os.getenv("FOOTBALL_PASS_DISTANCE", "2.0")),
            SHOT_SPEED_THRESHOLD=float(os.getenv("FOOTBALL_SHOT_THRESHOLD", "5.0")),
            VIDEO_FPS=float(os.getenv("FOOTBALL_VIDEO_FPS", "25.0")),
            NUMBER_OF_FRAMES_TO_PROCESS=int(os.getenv("NUMBER_OF_FRAMES_TO_PROCESS")) if os.getenv("NUMBER_OF_FRAMES_TO_PROCESS") else None,
            FISHEYE_CORRECTION=os.getenv("FISHEYE_CORRECTION", "false").lower() == "true",
            TEAM_COMPOSITION=os.getenv("TEAM_COMPOSITION", "4+4"),
            TEAM1_JERSEY_COLOR=os.getenv("TEAM1_JERSEY_COLOR", "White in Red"),
            TEAM2_JERSEY_COLOR=os.getenv("TEAM2_JERSEY_COLOR", "Black in Turquoise")
        )
    
    def get_model_name(self) -> str:
        """Get appropriate model name based on mode"""
        return self.MODEL_NAME_DEV if self.DEV_MODE else self.MODEL_NAME_PROD
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary"""
        return {
            "DEV_MODE": self.DEV_MODE,
            "MAX_VIDEO_SECONDS": self.MAX_VIDEO_SECONDS,
            "FRAME_SKIP": self.FRAME_SKIP,
            "MODEL_NAME": self.get_model_name(),
            "DB_PATH": self.DB_PATH,
            "CACHE_DIR": self.CACHE_DIR,
            "CONFIDENCE_THRESHOLD": self.CONFIDENCE_THRESHOLD,
            "PASS_MAX_DISTANCE": self.PASS_MAX_DISTANCE,
            "SHOT_SPEED_THRESHOLD": self.SHOT_SPEED_THRESHOLD,
            "VIDEO_FPS": self.VIDEO_FPS,
            "VIDEO_FPS": self.VIDEO_FPS,
            "NUMBER_OF_FRAMES_TO_PROCESS": self.NUMBER_OF_FRAMES_TO_PROCESS,
            "TEAM1_JERSEY_COLOR": self.TEAM1_JERSEY_COLOR,
            "TEAM2_JERSEY_COLOR": self.TEAM2_JERSEY_COLOR
        }


# Global configuration instance
config = Config.from_env()


def get_config() -> Config:
    """Get the global configuration instance"""
    return config


def update_config(updates: Dict[str, Any]) -> None:
    """Update the global configuration with new values"""
    global config
    for key, value in updates.items():
        if hasattr(config, key):
            setattr(config, key, value)
        else:
            print(f"Warning: Unknown configuration key: {key}")


def print_config() -> None:
    """Print current configuration settings"""
    print("Current Football Analysis Configuration:")
    print("-" * 40)
    for key, value in config.to_dict().items():
        print(f"{key}: {value}")
    print("-" * 40)