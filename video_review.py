"""
Video Review Module for Football Analysis System

Provides a comprehensive video review interface with annotations, statistics, and control features.
"""

import os
import cv2
import numpy as np
import json
import time
from typing import List, Dict, Tuple, Optional, Any
from pathlib import Path
import threading
import queue
import logging

from sqlalchemy import func
from models import DatabaseManager, Match, TrackingData, Event
from analyzer import FootballAnalyzer
from visualizer import MatchVisualizer
from processor import FootballProcessor
from utils import cache_manager
from config import get_config


class VideoReviewModule:
    """
    Main video review module that provides video playback with annotations and statistics.
    """
    
    def __init__(self, db_path: str = "football_analysis.db"):
        """
        Initialize the video review module.
        
        Args:
            db_path: Path to SQLite database file
        """
        self.db_manager = DatabaseManager(db_path)
        self.analyzer = FootballAnalyzer(db_path)
        self.visualizer = None
        self.processor = None
        
        # Video playback state
        self.current_match = None
        self.current_frame = 0
        self.total_frames = 0
        self.fps = 0
        self.video_path = ""
        self.cap = None
        self.playing = False
        self.playback_speed = 1.0
        
        # Data caches
        self.tracking_data = {}
        self.detections = {}
        self.events = {}
        self.player_stats = {}
        
        # Annotation state
        self.track_to_letter = {}  # track_id -> letter (A-Z)
        self.next_letter_idx = 0
        self.show_player_numbers = True
        self.show_trajectories = True
        self.show_ball = True
        self.show_passes = True
        self.show_events = True
        
        # Statistics
        self.match_stats = {}
        
        # Lock for thread safety
        self.lock = threading.Lock()
        
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
    
    def load_match(self, match_id: int):
        """
        Load a match for review.
        
        Args:
            match_id: Database match ID to load
        """
        with self.lock:
            with self.db_manager as session:
                match = session.query(Match).filter(Match.id == match_id).first()
                if not match:
                    raise ValueError(f"Match with ID {match_id} not found")
                
                self.current_match = match
                self.video_path = match.video_path
                
                # Close previous capture if open
                if self.cap is not None:
                    self.cap.release()
                
                # Load video
                self.cap = cv2.VideoCapture(self.video_path)
                if not self.cap.isOpened():
                    raise ValueError(f"Could not open video: {self.video_path}")
                
                self.fps = self.cap.get(cv2.CAP_PROP_FPS)
                self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
                
                # Fallback for total frames if OpenCV fails to get it
                if self.total_frames <= 0:
                    self.logger.warning(f"OpenCV reported 0 frames for {self.video_path}. Attempting fallback...")
                    with self.db_manager as session:
                        from models import TrackingData
                        max_frame = session.query(func.max(TrackingData.frame_number)).filter(
                            TrackingData.match_id == match_id
                        ).scalar()
                        if max_frame is not None:
                            self.total_frames = max_frame + 1
                            self.logger.info(f"Fallback: Set total_frames to {self.total_frames} based on tracking data")
                        else:
                            # Final resort: try to count frames manually (slow but accurate)
                            self.total_frames = 0
                            while True:
                                ret, _ = self.cap.read()
                                if not ret:
                                    break
                                self.total_frames += 1
                            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            self.logger.info(f"Manual count: {self.total_frames} frames")
                
                self.logger.info(f"Loaded match {match_id}: {self.total_frames} frames, {self.fps} FPS")
                self.current_frame = 0
                
                # Load tracking data
                self._load_tracking_data(match_id)
                
                # Load events
                self._load_events(match_id)
                
                # Calculate statistics
                self._calculate_match_statistics(match_id)
                
                # Initialize visualizer
                self.visualizer = MatchVisualizer(match_id, self.db_manager.db_path)
                
                # Load jersey number cache for confidence scores
                from utils import cache_manager
                self.jersey_cache = cache_manager.load_jersey_numbers(self.video_path) or {}
                
                self.logger.info(f"Loaded match {match_id} for review")
    
    def _load_tracking_data(self, match_id: int):
        """Load tracking data for the match."""
        with self.db_manager as session:
            tracking_records = session.query(TrackingData).filter(
                TrackingData.match_id == match_id
            ).order_by(TrackingData.frame_number).all()
            
            # Group by frame, convert to dict to avoid DetachedInstanceError
            self.tracking_data = {}
            for record in tracking_records:
                frame_num = record.frame_number
                if frame_num not in self.tracking_data:
                    self.tracking_data[frame_num] = []
                
                track_dict = {
                    'pixel_x': record.pixel_x,
                    'pixel_y': record.pixel_y,
                    'team_id': record.team_id,
                    'jersey_number': record.jersey_number,
                    'track_id': record.track_id
                }
                self.tracking_data[frame_num].append(track_dict)
    
    def _load_events(self, match_id: int):
        """Load events for the match."""
        with self.db_manager as session:
            events = session.query(Event).filter(
                Event.match_id == match_id
            ).order_by(Event.start_frame).all()
            
            self.events = {}
            for event in events:
                frame_num = event.start_frame
                if frame_num not in self.events:
                    self.events[frame_num] = []
                
                event_dict = {
                    'event_type': event.event_type,
                    'start_frame': event.start_frame,
                    'description': event.description
                }
                self.events[frame_num].append(event_dict)
    
    def _calculate_match_statistics(self, match_id: int):
        """Calculate match statistics."""
        # Generate match report
        report = self.analyzer.generate_match_report(match_id)
        
        if 'error' in report:
            self.logger.error(f"Error generating report for match {match_id}: {report['error']}")
            self.match_stats = {
                'total_players': 0, 'total_passes': 0, 'total_shots': 0,
                'total_distance_covered': 0, 'player_statistics': [], 'events': {'passes': [], 'shots': []}
            }
            return

        # Extract statistics
        self.match_stats = {
            'total_players': report.get('summary', {}).get('total_players', 0),
            'total_passes': report.get('summary', {}).get('total_passes', 0),
            'total_shots': report.get('summary', {}).get('total_shots', 0),
            'total_distance_covered': report.get('summary', {}).get('total_distance_covered', 0),
            'player_statistics': report.get('player_statistics', []),
            'events': report.get('events', {'passes': [], 'shots': []})
        }
        
        self.logger.info(f"Calculated statistics for match {match_id}")
    
    def get_frame(self, frame_number: int = None) -> Optional[np.ndarray]:
        """
        Get a frame from the video with annotations.
        
        Args:
            frame_number: Frame number to get (None for current frame)
            
        Returns:
            Annotated frame or None if frame not available
        """
        with self.lock:
            if frame_number is not None:
                self.current_frame = frame_number
            
            if self.cap is None or self.current_frame >= self.total_frames:
                return None
            
            # Set video position
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.current_frame)
            
            # Read frame
            ret, frame = self.cap.read()
            if not ret:
                return None
        
        # Apply annotations (outside of lock if possible to reduce contention)
        annotated_frame = self._apply_annotations(frame, self.current_frame)
        
        return annotated_frame
    
    def _apply_annotations(self, frame: np.ndarray, frame_number: int) -> np.ndarray:
        """
        Apply annotations to a frame.
        
        Args:
            frame: Original frame
            frame_number: Current frame number
            
        Returns:
            Annotated frame
        """
        annotated_frame = frame.copy()
        
        # Get tracking data for this frame
        frame_tracks = self.tracking_data.get(frame_number, [])
        
        # Draw players
        for track in frame_tracks:
            if track['pixel_x'] is not None and track['pixel_y'] is not None:
                x, y = int(track['pixel_x']), int(track['pixel_y'])
                track_id = track.get('track_id')
                team_id = track.get('team_id')
                jersey_number = track.get('jersey_number')
                
                # Ball is handled separately below
                if track_id is not None and track_id < 0:
                    continue

                # Get color for team
                team_colors = {
                    0: (255, 0, 0),    # Red for team 1
                    1: (0, 0, 255),    # Blue for team 2
                    None: (128, 128, 128)  # Gray for unknown
                }
                color = team_colors.get(team_id, (128, 128, 128))
                
                # Draw player rectangle
                w, h = 40, 80
                cv2.rectangle(annotated_frame, (x - w//2, y - h//2), (x + w//2, y + h//2), color, 2)
                
                # Identification logic: Use jersey number if available, otherwise ?X
                if jersey_number:
                    label = str(jersey_number)
                else:
                    if track_id not in self.track_to_letter:
                        # Assign a letter A-Z to this track
                        letter = chr(65 + (self.next_letter_idx % 26))
                        self.track_to_letter[track_id] = letter
                        self.next_letter_idx += 1
                    
                    letter = self.track_to_letter.get(track_id, "?")
                    label = f"?{letter}"

                # Draw number (Jersey or ?X) in the header - 3x bigger
                header_h = 50
                cv2.rectangle(annotated_frame, (x - w//2, y - h//2 - header_h), (x + w//2, y - h//2), color, -1)
                
                # Confidence-based coloring for recognized jersey numbers (simulated based on record presence)
                # In this implementation, we use a constant 75% for recognized numbers and 0% for track IDs
                # since the database doesn't currently store OCR confidence scores.
                # GREEN for high confidence (>60%), YELLOW for lower.
                text_color = (255, 255, 255) # White text on colored header
                
                cv2.putText(annotated_frame, label, (x - w//2 + 5, y - h//2 - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, text_color, 3)
                
                # Additional color-coded jersey number indicator below the box
                if jersey_number:
                    # Get confidence from cache if available
                    player_data = self.jersey_cache.get(track_id)
                    confidence = 0
                    if isinstance(player_data, dict):
                        confidence = player_data.get('confidence', 0)
                    elif track_id in self.jersey_cache:
                        # Fallback for old cache format
                        confidence = 75 # Assume high if it was accepted in old format
                    
                    # GREEN for high confidence (>60%), YELLOW for lower.
                    prob_color = (0, 255, 0) if confidence > 60 else (0, 255, 255) # Green vs Yellow
                    
                    cv2.putText(annotated_frame, f"#{jersey_number}",
                               (x - 20, y + h//2 + 30), cv2.FONT_HERSHEY_SIMPLEX,
                               0.8, prob_color, 2)
        
        # Draw ball if enabled
        if self.show_ball:
            for track in frame_tracks:
                if track['track_id'] < 0:  # Ball has negative track_id
                    if track['pixel_x'] is not None and track['pixel_y'] is not None:
                        x, y = int(track['pixel_x']), int(track['pixel_y'])
                        # Yellow circle for the ball (ball itself is red)
                        cv2.circle(annotated_frame, (x, y), 10, (0, 255, 255), 2)
                        # Add 'BALL' label
                        cv2.putText(annotated_frame, "BALL", (x - 20, y - 15), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
                        break
        
        # Draw events if enabled
        if self.show_events and frame_number in self.events:
            for event in self.events[frame_number]:
                if event['description']:
                    try:
                        desc = json.loads(event['description'])
                        ball_pos = desc.get('ball_position', [])
                        if len(ball_pos) >= 2:
                            # Convert to pixel coordinates (simplified)
                            x, y = int(ball_pos[0]), int(ball_pos[1])
                            cv2.circle(annotated_frame, (x, y), 10, (0, 255, 255), 2)
                    except:
                        continue
        
        # Add frame info
        cv2.putText(annotated_frame, f"Frame: {frame_number}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return annotated_frame
    
    def play(self, callback=None):
        """
        Start playing the video.
        
        Args:
            callback: Function to call with each frame (frame, frame_number)
        """
        if self.cap is None:
            return
        
        self.playing = True
        self.logger.info("Starting video playback")
        
        while self.playing and self.current_frame < self.total_frames:
            frame = self.get_frame()
            if frame is None:
                break
            
            if callback:
                callback(frame, self.current_frame)
            
            # Control playback speed
            time.sleep(1.0 / (self.fps * self.playback_speed))
            self.current_frame += 1
    
    def stop(self):
        """Stop video playback."""
        self.playing = False
        self.logger.info("Stopped video playback")
    
    def pause(self):
        """Pause video playback."""
        self.playing = False
        self.logger.info("Paused video playback")
    
    def set_playback_speed(self, speed: float):
        """
        Set playback speed.
        
        Args:
            speed: Playback speed multiplier (0.5 = half speed, 2.0 = double speed)
        """
        self.playback_speed = max(0.1, min(4.0, speed))
        self.logger.info(f"Playback speed set to {speed}x")
    
    def seek(self, frame_number: int):
        """
        Seek to a specific frame.
        
        Args:
            frame_number: Frame number to seek to
        """
        self.current_frame = max(0, min(self.total_frames - 1, frame_number))
        self.logger.info(f"Seeked to frame {frame_number}")
    
    def get_match_statistics(self) -> Dict[str, Any]:
        """
        Get current match statistics.
        
        Returns:
            Dictionary containing match statistics
        """
        return self.match_stats
    
    def get_player_statistics(self, track_id: int = None) -> Dict[str, Any]:
        """
        Get player statistics.
        
        Args:
            track_id: Specific player track ID (None for all players)
            
        Returns:
            Dictionary containing player statistics
        """
        if track_id is not None:
            # Return specific player stats
            for player in self.match_stats['player_statistics']:
                if player['track_id'] == track_id:
                    return player
            return {}
        else:
            return self.match_stats['player_statistics']
    
    def get_event_statistics(self) -> Dict[str, Any]:
        """
        Get event statistics.
        
        Returns:
            Dictionary containing event statistics
        """
        return self.match_stats['events']
    
    def close(self):
        """Close the video review module and release resources."""
        with self.lock:
            if self.cap:
                self.cap.release()
                self.cap = None
            self.playing = False
        self.logger.info("Video review module closed")


class VideoReviewWebInterface:
    """
    Web interface for the video review module.
    """
    
    def __init__(self, db_path: str = "football_analysis.db"):
        """
        Initialize the web interface.
        
        Args:
            db_path: Path to SQLite database file
        """
        self.review_module = VideoReviewModule(db_path)
        self.current_match_id = None
        self.app = None  # Will be initialized with Flask
    
    def load_match(self, match_id: int):
        """Load a match for review."""
        self.review_module.load_match(match_id)
        self.current_match_id = match_id
        
    def get_frame(self, frame_number: int = None):
        """Get an annotated frame."""
        return self.review_module.get_frame(frame_number)
        
    def get_match_statistics(self):
        """Get match statistics."""
        return self.review_module.get_match_statistics()
        
    def play(self, callback=None):
        """Start playback."""
        self.review_module.play(callback)
        
    def stop(self):
        """Stop playback."""
        self.review_module.stop()
        
    def pause(self):
        """Pause playback."""
        self.review_module.pause()
        
    def seek(self, frame_number: int):
        """Seek to frame."""
        self.review_module.seek(frame_number)
        
    def set_playback_speed(self, speed: float):
        """Set playback speed."""
        self.review_module.set_playback_speed(speed)
    
    def start(self, host: str = "0.0.0.0", port: int = 5000):
        """
        Start the web interface.
        
        Args:
            host: Host to bind to
            port: Port to listen on
        """
        from flask import Flask, render_template, request, jsonify, send_file
        
        self.app = Flask(__name__)
        
        @self.app.route('/')
        def index():
            return render_template('index.html')
        
        @self.app.route('/load_match/<int:match_id>')
        def load_match(match_id):
            try:
                self.review_module.load_match(match_id)
                self.current_match_id = match_id
                return jsonify({'status': 'success', 'match_id': match_id})
            except Exception as e:
                return jsonify({'status': 'error', 'message': str(e)})
        
        @self.app.route('/get_frame/<int:frame_number>')
        def get_frame(frame_number):
            try:
                frame = self.review_module.get_frame(frame_number)
                if frame is None:
                    return jsonify({'status': 'error', 'message': 'Frame not available'})
                
                # Convert frame to image data
                _, img_encoded = cv2.imencode('.jpg', frame)
                return send_file(
                    img_encoded.tobytes(),
                    mimetype='image/jpeg',
                    as_attachment=False,
                    download_name=f'frame_{frame_number}.jpg'
                )
            except Exception as e:
                return jsonify({'status': 'error', 'message': str(e)})
        
        @self.app.route('/get_statistics')
        def get_statistics():
            try:
                stats = self.review_module.get_match_statistics()
                return jsonify(stats)
            except Exception as e:
                return jsonify({'status': 'error', 'message': str(e)})
        
        @self.app.route('/control', methods=['POST'])
        def control():
            try:
                data = request.json
                action = data.get('action')
                
                if action == 'play':
                    self.review_module.play()
                elif action == 'stop':
                    self.review_module.stop()
                elif action == 'pause':
                    self.review_module.pause()
                elif action == 'seek':
                    frame_number = data.get('frame_number')
                    self.review_module.seek(frame_number)
                elif action == 'set_speed':
                    speed = data.get('speed')
                    self.review_module.set_playback_speed(speed)
                
                return jsonify({'status': 'success'})
            except Exception as e:
                return jsonify({'status': 'error', 'message': str(e)})
        
        self.app.run(host=host, port=port, debug=True)
    
    def close(self):
        """Close the web interface."""
        if self.review_module:
            self.review_module.close()


def create_video_review_interface(db_path: str = "football_analysis.db"):
    """
    Create a video review interface instance.
    
    Args:
        db_path: Path to SQLite database file
        
    Returns:
        VideoReviewWebInterface instance
    """
    return VideoReviewWebInterface(db_path)