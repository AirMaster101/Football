"""
Video processor for Football Analysis System
Handles object detection, tracking, and data processing for football match videos.
Optimized for CPU execution with caching capabilities.
"""

import os
import pickle
import cv2
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional, Union
from ultralytics import YOLO
from collections import defaultdict
import time
from pathlib import Path
from sqlalchemy import and_

from config import get_config
from models import (
    DatabaseManager, Match, Detection, TrackingData, Event,
    bulk_insert_detections, bulk_insert_tracking_data
)
from team_classifier import TeamClassifier
from jersey_ocr import JerseyNumberRecognizer
from advanced_tracker import AdvancedFootballTracker, create_advanced_tracker
from utils import cache_manager


class FootballProcessor:
    """
    Main processor class for football video analysis.
    Handles detection, tracking, and data storage.
    """
    
    def __init__(self, db_path: str = "football_analysis.db", dev_mode: bool = True):
        """
        Initialize the processor with database connection and configuration.
        
        Args:
            db_path: Path to SQLite database file
            dev_mode: If True, uses optimized settings for CPU development
        """
        self.db_manager = DatabaseManager(db_path)
        self.dev_mode = dev_mode
        self.model = None
        self.max_frames = None  # Will be set based on video FPS if in dev_mode
        self.team_classifier = TeamClassifier(cache_manager)
        self.jersey_recognizer = JerseyNumberRecognizer(cache_manager)
        self.advanced_tracker = None  # Will be initialized when needed
        
        # Create database tables if they don't exist
        self.db_manager.create_tables()
        
        # Initialize YOLO model
        self._load_model()
    
    def _load_model(self):
        """Load YOLO model, auto-detecting CPU/GPU"""
        # Use nano model in dev mode for faster processing
        model_name = 'yolov8n.pt' if self.dev_mode else 'yolov8s.pt'
        
        try:
            # Auto-detect device (CPU/GPU)
            self.model = YOLO(model_name)
            print(f"Loaded YOLO model: {model_name}")
        except Exception as e:
            print(f"Error loading YOLO model: {e}")
            raise
    
    def process_video(self, video_path: str, use_cache: bool = True, 
                     max_seconds: Optional[int] = None) -> int:
        """
        Process a football video through detection and tracking pipeline.
        
        Args:
            video_path: Path to the video file
            use_cache: Whether to use cached detections if available
            max_seconds: Maximum seconds of video to process (dev mode only)
            
        Returns:
            match_id: ID of the created match in the database
        """
        # Create match record in database
        with self.db_manager as session:
            match = Match(video_path=video_path)
            session.add(match)
            session.flush()  # Get the match_id
            match_id = match.id
        
        # Run detection and save to database
        detections = self.run_inference(video_path, match_id, use_cache, max_seconds)
        
        # Run tracking on detections and save to database
        use_advanced = get_config().USE_ADVANCED_TRACKER if hasattr(get_config(), 'USE_ADVANCED_TRACKER') else False
        tracking_data = self.run_tracking(match_id, detections, use_advanced)
        
        # Classify players into teams
        self.classify_teams(match_id, video_path, detections, tracking_data, use_cache)
        
        # Recognize jersey numbers
        self.recognize_jersey_numbers(match_id, video_path, detections, tracking_data, use_cache)
        
        return match_id
    
    def run_inference(self, video_path: str, match_id: int, 
                     use_cache: bool = True, max_seconds: Optional[int] = None) -> List[Dict]:
        """
        Run object detection on video frames.
        
        Args:
            video_path: Path to video file
            match_id: Database match ID
            use_cache: Whether to use cached detections
            max_seconds: Maximum seconds of video to process
            
        Returns:
            List of detection dictionaries
        """
        # Check for cached detections using utils cache manager
        if use_cache:
            # If current mode is PROD (not dev_mode), force full detections from cache
            cached_detections = cache_manager.load_detections(video_path, force_full=not self.dev_mode)
            if cached_detections:
                print(f"Loading cached detections for {video_path}")
                self._save_detections_to_db(match_id, cached_detections)
                return cached_detections
        
        # Open video file
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Determine processing limits
        config = get_config()
        if config.NUMBER_OF_FRAMES_TO_PROCESS is not None:
            self.max_frames = min(config.NUMBER_OF_FRAMES_TO_PROCESS, total_frames)
            print(f"LIMIT: Processing first {self.max_frames} frames (from NUMBER_OF_FRAMES_TO_PROCESS)")
        elif self.dev_mode:
            # In dev mode, limit to 60 seconds or specified max_seconds
            max_seconds = max_seconds if max_seconds else 60
            self.max_frames = int(fps * max_seconds)
            print(f"DEV_MODE: Processing first {max_seconds} seconds ({self.max_frames} frames)")
        else:
            self.max_frames = total_frames
        
        detections = []
        frame_count = 0
        processed_frames = 0
        
        print(f"Starting inference on {video_path}...")
        start_time = time.time()
        
        while True:
            ret, frame = cap.read()
            if not ret or frame_count >= self.max_frames:
                break
            
            # Run detection based on FRAME_SKIP in dev mode for speed
            if self.dev_mode and frame_count % config.FRAME_SKIP != 0:
                frame_count += 1
                continue
            
            # Run YOLO detection
            results = self.model(frame, verbose=False)
           
            # Process detection results
            frame_detections = self._process_yolo_results(results, frame_count, frame)
            detections.extend(frame_detections)
            
            processed_frames += 1
            frame_count += 1
            
            # Progress update
            if processed_frames % 50 == 0:
                elapsed = time.time() - start_time
                fps_current = processed_frames / elapsed
                print(f"Processed {processed_frames}/{self.max_frames} frames ({fps_current:.2f} FPS)")
        
        cap.release()
        
        # Save detections to database
        self._save_detections_to_db(match_id, detections)
        
        # Cache detections for future use using utils cache manager
        if use_cache:
            cache_manager.save_detections(video_path, detections, is_dev=self.dev_mode)
        
        print(f"Inference completed. Processed {processed_frames} frames with {len(detections)} detections.")
        return detections
    
    def _process_yolo_results(self, results, frame_number: int, frame: np.ndarray = None) -> List[Dict]:
        """
        Process YOLO detection results into standardized format.
        Also performs additional ball detection for white balls that YOLO might miss.
        
        Args:
            results: YOLO detection results
            frame_number: Current frame number
            frame: Original frame for additional ball detection
            
        Returns:
            List of detection dictionaries
        """
        detections = []
        
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
                
            for box in boxes:
                # Get bounding box coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                confidence = float(box.conf[0].cpu().numpy())
                class_id = int(box.cls[0].cpu().numpy())
                
                # Map class to object type
                # YOLO class 0 = person, 32 = sports ball
                if class_id == 0:  # person
                    object_type = 'player'
                elif class_id == 32:  # sports ball
                    object_type = 'ball'
                else:
                    continue  # Skip other classes
                
                # Create detection record
                detection = {
                    'frame_number': frame_number,
                    'object_type': object_type,
                    'bbox': [float(x1), float(y1), float(x2), float(y2)],
                    'confidence': confidence
                }
                detections.append(detection)
        
        # Additional ball detection for white balls
        if frame is not None:
            white_ball_detections = self._detect_white_balls(frame, frame_number)
            detections.extend(white_ball_detections)
        
        return detections
    
    def _detect_white_balls(self, frame: np.ndarray, frame_number: int) -> List[Dict]:
        """
        Detect white balls in frame using computer vision techniques.
        This method is used to complement YOLO detection for white balls.
        
        Args:
            frame: Input frame
            frame_number: Current frame number
            
        Returns:
            List of ball detection dictionaries
        """
        detections = []
        
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Enhance contrast for better ball detection in indoor settings
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        
        # Apply threshold to isolate white objects
        # Use a slightly more adaptive threshold or range
        _, thresh = cv2.threshold(gray, 220, 255, cv2.THRESH_BINARY)
        
        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            # Calculate contour area
            area = cv2.contourArea(contour)
            
            # Filter by size (typical ball size in pixels)
            if area < 100 or area > 5000:
                continue
            
            # Get bounding rectangle
            x, y, w, h = cv2.boundingRect(contour)
            
            # Check circularity (balls should be roughly circular)
            perimeter = cv2.arcLength(contour, True)
            if perimeter == 0:
                continue
                
            circularity = 4 * np.pi * area / (perimeter * perimeter)
            
            # Only keep circular objects
            if circularity < 0.7:
                continue
            
            # Calculate aspect ratio (balls should be roughly square)
            aspect_ratio = float(w) / h
            if aspect_ratio < 0.7 or aspect_ratio > 1.3:
                continue
            
            # Create detection record
            detection = {
                'frame_number': frame_number,
                'object_type': 'ball',
                'bbox': [float(x), float(y), float(x + w), float(y + h)],
                'confidence': 0.8  # Default confidence for white ball detection
            }
            detections.append(detection)
        
        return detections
    
    def _save_detections_to_db(self, match_id: int, detections: List[Dict]):
        """Save detection data to database"""
        if not detections:
            return
            
        # Prepare data for bulk insert
        detection_data = []
        for det in detections:
            detection_data.append({
                'match_id': match_id,
                'frame_number': det['frame_number'],
                'object_type': det['object_type'],
                'bbox_raw': str(det['bbox']),  # Store as string for simplicity
                'confidence': det['confidence']
            })
        
        # Bulk insert to database
        with self.db_manager as session:
            bulk_insert_detections(session, detection_data)
        
        print(f"Saved {len(detections)} detections to database")
    
    def run_tracking(self, match_id: int, detections: List[Dict],
                   use_advanced_tracker: bool = False) -> List[Dict]:
        """
        Run tracking algorithm on detection data.
        
        Args:
            match_id: Database match ID
            detections: List of detection dictionaries
            use_advanced_tracker: Whether to use advanced ByteTrack algorithm
            
        Returns:
            List of tracking data dictionaries
        """
        print("Starting tracking process...")
        
        # Group detections by frame
        detections_by_frame = defaultdict(list)
        for det in detections:
            detections_by_frame[det['frame_number']].append(det)
        
        if use_advanced_tracker:
            print("Using advanced ByteTrack algorithm")
            
            # Initialize advanced tracker
            if self.advanced_tracker is None:
                config = get_config()
                self.advanced_tracker = create_advanced_tracker(
                    max_track_gap=config.MAX_TRACK_GAP,
                    iou_threshold=0.3
                )
            
            # Run advanced tracking
            tracking_data = self.advanced_tracker.track_objects(detections_by_frame)
            
            # Apply sport-specific constraints
            tracking_data = self.advanced_tracker.apply_sport_constraints(tracking_data)
            
        else:
            print("Using simple tracking algorithm")
            
            # Simple tracking implementation
            tracking_data = []
            player_id_counter = 0
            ball_id_counter = -1
            
            last_player_positions = {}  # track_id -> (frame, x, y)
            last_ball_positions = {}    # track_id -> (frame, x, y)
            
            # Process frames in order
            sorted_frames = sorted(detections_by_frame.keys())
            
            for frame_num in sorted_frames:
                frame_detections = detections_by_frame[frame_num]
                
                for det in frame_detections:
                    # Calculate center point
                    x1, y1, x2, y2 = det['bbox']
                    center_x = (x1 + x2) / 2
                    center_y = (y1 + y2) / 2
                    
                    is_ball = det['object_type'] == 'ball'
                    last_positions = last_ball_positions if is_ball else last_player_positions
                    
                    # Find closest track from previous frame
                    best_track_id = None
                    min_distance = float('inf')
                    
                    for track_id, (last_frame, last_x, last_y) in last_positions.items():
                        if frame_num - last_frame > 15:  # Allow some gap
                            continue
                        
                        distance = np.sqrt((center_x - last_x)**2 + (center_y - last_y)**2)
                        # Threshold for matching: 150 for balls (can move fast), 80 for players
                        threshold = 150 if is_ball else 80
                        if distance < min_distance and distance < threshold: 
                            min_distance = distance
                            best_track_id = track_id
                    
                    # Assign track ID
                    if best_track_id is not None:
                        track_id = best_track_id
                    else:
                        if is_ball:
                            # For football, usually only 1 ball, but we handle multiple detections
                            track_id = ball_id_counter
                            ball_id_counter -= 1
                        else:
                            track_id = player_id_counter
                            player_id_counter += 1
                    
                    # Update last position
                    last_positions[track_id] = (frame_num, center_x, center_y)
                    
                    # Create tracking record
                    tracking_record = {
                        'match_id': match_id,
                        'frame_number': frame_num,
                        'track_id': track_id,
                        'team_id': None,
                        'jersey_number': None,
                        'pixel_x': center_x,
                        'pixel_y': center_y,
                        'real_x': None,
                        'real_y': None
                    }
                    tracking_data.append(tracking_record)
        
        # Save tracking data to database
        self._save_tracking_data_to_db(match_id, tracking_data)
        
        print(f"Tracking completed. Generated {len(set(t['track_id'] for t in tracking_data))} tracks.")
        return tracking_data
    
    def _save_tracking_data_to_db(self, match_id: int, tracking_data: List[Dict]):
        """Save tracking data to database"""
        if not tracking_data:
            return
            
        # Prepare data for bulk insert
        tracking_records = []
        for track in tracking_data:
            tracking_records.append({
                'match_id': match_id,
                'frame_number': track['frame_number'],
                'track_id': track['track_id'],
                'team_id': track['team_id'],
                'jersey_number': track['jersey_number'],
                'pixel_x': track['pixel_x'],
                'pixel_y': track['pixel_y'],
                'real_x': track['real_x'],
                'real_y': track['real_y']
            })
        
        # Bulk insert to database
        with self.db_manager as session:
            bulk_insert_tracking_data(session, tracking_records)
        
        print(f"Saved {len(tracking_data)} tracking records to database")
    
    def _get_cache_path(self, video_path: str) -> str:
        """Generate cache file path for video"""
        video_name = Path(video_path).stem
        cache_dir = "cache"
        return os.path.join(cache_dir, f"{video_name}_detections.pkl")
    
    def apply_calibration(self, match_id: int, calibration_matrix: np.ndarray):
        """
        Apply homography calibration to convert pixel coordinates to real-world coordinates.
        
        Args:
            match_id: Database match ID
            calibration_matrix: 3x3 homography matrix
        """
        # Save calibration matrix to match record
        with self.db_manager as session:
            match = session.query(Match).filter(Match.id == match_id).first()
            if match:
                match.set_calibration_matrix(calibration_matrix)
                session.commit()
        
        # Get all tracking data for this match
        with self.db_manager as session:
            tracking_records = session.query(TrackingData).filter(
                TrackingData.match_id == match_id
            ).all()
            
            # Apply transformation to each record
            for record in tracking_records:
                # Convert pixel coordinates to homogeneous coordinates
                pixel_coords = np.array([record.pixel_x, record.pixel_y, 1])
                
                # Apply homography transformation
                real_coords = calibration_matrix @ pixel_coords
                
                # Convert back from homogeneous coordinates
                if real_coords[2] != 0:
                    record.real_x = real_coords[0] / real_coords[2]
                    record.real_y = real_coords[1] / real_coords[2]
            
            session.commit()
        
        print(f"Applied calibration to {len(tracking_records)} tracking records")
    
    def classify_teams(self, match_id: int, video_path: str,
                      detections: List[Dict], tracking_data: List[Dict],
                      use_cache: bool = True):
        """
        Classify players into teams and update tracking data in database.
        
        Args:
            match_id: Database match ID
            video_path: Path to video file
            detections: List of detection dictionaries
            tracking_data: List of tracking data dictionaries
            use_cache: Whether to use cached team assignments
        """
        print("Classifying players into teams...")
        
        # Classify players into teams
        team_assignments = self.team_classifier.classify_teams_for_match(
            match_id, video_path, detections, tracking_data, use_cache
        )
        
        if not team_assignments:
            print("Warning: No team assignments generated")
            return
        
        # Update tracking data in database with team assignments
        with self.db_manager as session:
            # Update all tracking records with team assignments
            for track_id, team_id in team_assignments.items():
                session.query(TrackingData).filter(
                    and_(
                        TrackingData.match_id == match_id,
                        TrackingData.track_id == track_id
                    )
                ).update({'team_id': team_id})
            
            session.commit()
        
        print(f"Updated {len(team_assignments)} players with team assignments")
    
    def recognize_jersey_numbers(self, match_id: int, video_path: str,
                               detections: List[Dict], tracking_data: List[Dict],
                               use_cache: bool = True):
        """
        Recognize jersey numbers for players and update tracking data in database.
        
        Args:
            match_id: Database match ID
            video_path: Path to video file
            detections: List of detection dictionaries
            tracking_data: List of tracking data dictionaries
            use_cache: Whether to use cached jersey number assignments
        """
        print("Recognizing jersey numbers...")
        
        # Get team info from classifier
        team_assignments = self.team_classifier.player_teams
        team_colors = self.team_classifier.team_colors
        
        # Recognize jersey numbers
        jersey_numbers = self.jersey_recognizer.recognize_numbers_for_match(
            match_id, video_path, detections, tracking_data, use_cache,
            team_assignments=team_assignments,
            team_colors=team_colors
        )
        
        if not jersey_numbers:
            print("Warning: No jersey numbers recognized")
            return
        
        # Update tracking data in database with jersey numbers
        self.jersey_recognizer.update_tracking_data_with_numbers(match_id, jersey_numbers)
        
        return jersey_numbers