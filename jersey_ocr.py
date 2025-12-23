"""
Jersey number recognition module for Football Analysis System
Uses OCR to identify player jersey numbers from video frames.
"""

import cv2
import numpy as np
import pytesseract
import time
from typing import List, Dict, Tuple, Optional
from collections import defaultdict, Counter
import pickle
import os
import re

from utils import CacheManager, TrackingUtils


class JerseyNumberRecognizer:
    """
    Recognizes jersey numbers from player detections using OCR.
    """
    
    def __init__(self, cache_manager: Optional[CacheManager] = None):
        """
        Initialize the jersey number recognizer.
        
        Args:
            cache_manager: Cache manager instance for storing jersey number assignments
        """
        self.cache_manager = cache_manager or CacheManager()
        self.player_numbers = {}  # track_id -> jersey_number
        
        # Configure Tesseract for better digit recognition
        self.tesseract_config = '--oem 3 --psm 8 -c tessedit_char_whitelist=0123456789'
        
    def extract_jersey_region(self, frame: np.ndarray, bbox: List[float]) -> Optional[np.ndarray]:
        """
        Extract the jersey region from a player bounding box.
        
        Args:
            frame: Video frame
            bbox: Bounding box [x1, y1, x2, y2] of the player
            
        Returns:
            Jersey region image or None if extraction fails
        """
        x1, y1, x2, y2 = map(int, bbox)
        
        # Ensure bbox is within frame bounds
        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        
        if x2 <= x1 or y2 <= y1:
            return None
        
        # Extract player region
        player_region = frame[y1:y2, x1:x2]
        
        # Focus on the torso area
        # Typically jersey numbers are in the upper-middle part of the player
        player_height = y2 - y1
        jersey_start = int(player_height * 0.10) # Start slightly higher
        jersey_end = int(player_height * 0.65)   # End slightly lower
        
        jersey_region = player_region[jersey_start:jersey_end, :]
        
        if jersey_region.size == 0:
            return None
        
    def geometric_rectification(self, gray: np.ndarray) -> np.ndarray:
        """
        Apply simple geometric rectification to flatten jersey numbers.
        Uses a perspective transform to 'stretch' the image if it seems compressed.
        """
        h, w = gray.shape
        if h == 0 or w == 0: 
            return gray
            
        # If the image is very tall/narrow (side view of number), stretch width
        aspect_ratio = w / h
        if aspect_ratio < 0.5:
            # Stretch width by 50%
            new_w = int(w * 1.5)
            gray = cv2.resize(gray, (new_w, h), interpolation=cv2.INTER_LINEAR)
            
        return gray

    def preprocess_jersey_image(self, jersey_img: np.ndarray) -> List[np.ndarray]:
        """
        Preprocess jersey image for better OCR recognition.
        Returns a list of preprocessed variations to test.
        """
        if jersey_img is None or jersey_img.size == 0:
            return []
            
        variations = []
        
        # Convert to grayscale
        if len(jersey_img.shape) == 3:
            gray = cv2.cvtColor(jersey_img, cv2.COLOR_BGR2GRAY)
        else:
            gray = jersey_img.copy()
            
        # Apply geometric rectification
        gray = self.geometric_rectification(gray)
            
        # Variation 1: Standard Resizing + CLAHE
        height, width = gray.shape
        scale_factor = 3.0
        resized = cv2.resize(gray, (int(width * scale_factor), int(height * scale_factor)), 
                         interpolation=cv2.INTER_CUBIC)
        
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        var1 = clahe.apply(resized)
        var1 = cv2.GaussianBlur(var1, (3, 3), 0)
        variations.append(var1)
        
        # Variation 2: Stronger Contrast (Histogram Equalization)
        var2 = cv2.equalizeHist(resized)
        variations.append(var2)
        
        # Variation 3: Inverted (for light numbers on dark jerseys)
        var3 = cv2.bitwise_not(var1)
        variations.append(var3)
        
        # Variation 4: Sharpened
        kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
        var4 = cv2.filter2D(var1, -1, kernel)
        variations.append(var4)
        
        return variations
    
    def recognize_number(self, gray_img: np.ndarray) -> Tuple[Optional[int], float]:
        """
        Hyper-robust jersey number recognition.
        Tests multiple segmentation modes and preprocessing iterations.
        """
        if gray_img is None:
            return None, 0.0
            
        candidates = []
        
        # Try multiple PSM modes
        # 7: Treat the image as a single text line (good for numbers)
        # 8: Treat the image as a single word
        # 13: Raw line (sometimes works for difficult cases)
        psm_modes = ['7', '8', '13', '10']
        
        # Multiple binarization methods
        binarization_methods = [
            # Standard Otsu
            lambda img: cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1],
            # Adaptive Thresholding (good for shadows)
            lambda img: cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 5),
            # Inverted Otsu
            lambda img: cv2.bitwise_not(cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]),
            # Simple fixed threshold
            lambda img: cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)[1]
        ]
        
        for method in binarization_methods:
            thresh = method(gray_img)
            
            # Additional cleanup for binary image
            kernel = np.ones((3,3), np.uint8)
            thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
            
            for psm in psm_modes:
                config = f'--oem 3 --psm {psm} -c tessedit_char_whitelist=0123456789'
                try:
                    data = pytesseract.image_to_data(thresh, config=config, output_type=pytesseract.Output.DICT)
                    
                    found_high_conf = False
                    for i in range(len(data['text'])):
                        text = data['text'][i].strip()
                        # Strictly filter for digits
                        if not text.isdigit():
                            continue
                            
                        conf = float(data['conf'][i])
                        
                        if conf > 30: # Look for reasonably confident detections
                            num = int(text)
                            if 1 <= num <= 99:
                                # Prioritize 2-digit numbers slightly as they are less likely to be noise than '1'
                                length_boost = 1.2 if num > 9 else 1.0
                                
                                # Boost confidence for extremely clear reads
                                conf_weight = conf * length_boost
                                candidates.append((num, conf_weight))
                                
                                if conf > 90: 
                                    found_high_conf = True
                    
                    if found_high_conf:
                        break 
                    
                    if found_high_conf:
                        break 
                except:
                    continue
        
        if not candidates:
            return None, 0.0
            
        # Group candidates and find the mathematically most likely number
        vote_map = defaultdict(float)
        for num, weight in candidates:
            vote_map[num] += weight
            
        best_num = max(vote_map, key=vote_map.get)
        # Confidence score normalized to 0-100
        final_conf = min(100, vote_map[best_num] / 2.0) 
        
        return best_num, final_conf
    
    def recognize_player_numbers_in_frame(self, frame: np.ndarray, 
                                         frame_detections: List[Dict],
                                         track_strategies: Optional[Dict[int, str]] = None) -> Dict[int, Tuple[int, float]]:
        """
        Recognize jersey numbers for all players in a frame.
        
        Args:
            frame: Video frame
            frame_detections: List of detections
            track_strategies: Dictionary mapping track_id to 'inverted' or 'normal' strategy
            
        Returns:
            Dictionary mapping track_id to (recognized jersey number, confidence)
        """
        frame_numbers = {}
        
        for detection in frame_detections:
            if detection['object_type'] != 'player':
                continue
                
            track_id = detection.get('track_id')
            if track_id is None or track_id < 0:
                continue
                
            bbox = detection['bbox']
            jersey_region = self.extract_jersey_region(frame, bbox)
            if jersey_region is None:
                continue
            
            # Preprocess for OCR (get multiple variations)
            processed_variations = self.preprocess_jersey_image(jersey_region)
            # Variations: 0=Normal+CLAHE, 1=EqHist, 2=Inverted, 3=Sharpened
            
            best_number = None
            best_conf = 0.0
            
            strategy = track_strategies.get(track_id) if track_strategies else None
            
            # Iterate through variations with strategy weighting
            for idx, variation in enumerate(processed_variations):
                number, confidence = self.recognize_number(variation)
                
                if number is not None:
                    # Apply strategy boost
                    is_inverted_variation = (idx == 2)
                    
                    if strategy == 'inverted':
                        if is_inverted_variation:
                            confidence *= 1.5  # Boost inverted results
                        else:
                            confidence *= 0.7  # Penalize normal results
                    elif strategy == 'normal':
                        if not is_inverted_variation:
                            confidence *= 1.2  # Boost normal results
                        else:
                            confidence *= 0.5  # Penalize inverted results heavily (ghost artifacts)
                    
                    if confidence > best_conf:
                        best_number = number
                        best_conf = confidence
            
            if best_number is not None:
                frame_numbers[track_id] = (best_number, best_conf)
        
        return frame_numbers
    
    def recognize_numbers_for_match(self, match_id: int, video_path: str, 
                                  detections: List[Dict], tracking_data: List[Dict],
                                  use_cache: bool = True,
                                  team_assignments: Optional[Dict[int, int]] = None,
                                  team_colors: Optional[Dict[int, Tuple[int, int, int]]] = None) -> Dict[int, int]:
        """
        Recognize jersey numbers for all players in a match.
        
        Args:
            match_id: Database match ID
            video_path: Path to video file
            detections: List of all detection dictionaries
            tracking_data: List of tracking data dictionaries
            use_cache: Whether to use cached jersey number assignments
            
        Returns:
            Dictionary mapping track_id to jersey number
        """
        # Check cache first
        if use_cache:
            cached_numbers = self.cache_manager.load_jersey_numbers(video_path)
            if cached_numbers:
                self.player_numbers = cached_numbers
                print(f"Loaded jersey numbers from cache for {video_path}")
                return cached_numbers
        
        # Group detections by frame
        detections_by_frame = defaultdict(list)
        for det in detections:
            detections_by_frame[det['frame_number']].append(det)
        
        # Create track_id to detection mapping
        track_to_detection = defaultdict(list)
        for det in detections:
            if det['object_type'] == 'player':
                # Find corresponding tracking data
                matching_tracks = [t for t in tracking_data 
                                 if t['frame_number'] == det['frame_number'] and 
                                 abs(t['pixel_x'] - (det['bbox'][0] + det['bbox'][2])/2) < 50]
                if matching_tracks:
                    track_id = matching_tracks[0]['track_id']
                    det['track_id'] = track_id
                    track_to_detection[track_id].append(det)
        
        # Sample frames for OCR (every 30th frame for efficiency)
        sampled_frames = sorted(detections_by_frame.keys())[::30]
        
        # Open video for frame extraction
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Could not open video for jersey number recognition: {video_path}")
            return {}
        
        frame_numbers = defaultdict(list)
        # Track counts of confident hits per player to skip them later
        confident_hits = defaultdict(int)
        
        # Process sampled frames
        for f_idx, frame_num in enumerate(sampled_frames):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
            ret, frame = cap.read()
            if not ret:
                continue
            
            frame_detections = detections_by_frame[frame_num]
            
            # Filter detections to skip players we are already confident about
            active_detections = []
            for det in frame_detections:
                track_id = det.get('track_id')
                if track_id is not None and confident_hits[track_id] < 10: # Stop after 10 confident hits
                    active_detections.append(det)
            
            if not active_detections:
                continue

            # Recognize numbers in this frame for remaining players
            # We can now be smarter about which preprocessing to trust based on team
            
            # Determine OCR strategies based on config
            from config import get_config
            config = get_config()
            
            # Strategy map: track_id -> preferred variation index (or None)
            track_strategies = {}
            if team_assignments and team_colors:
                for det in active_detections:
                    track_id = det.get('track_id')
                    team_id = team_assignments.get(track_id)
                    
                    if team_id is not None:
                        # Determine if this team is "Light on Dark" (Needs Inversion) or "Dark on Light" (Normal)
                        # We use the config strings to guide this
                        
                        team_config_str = config.TEAM1_JERSEY_COLOR if team_id == 0 else config.TEAM2_JERSEY_COLOR
                        team_config_str = team_config_str.lower()
                        
                        # "White in Red" -> Light on Dark -> Prefer Inverted
                        # "Black in Turquoise" -> Dark on Light -> Prefer Normal
                        
                        if "white" in team_config_str: 
                            # Expecting white text -> Inverted image is best for Tesseract (makes text black)
                            track_strategies[track_id] = 'inverted'
                        elif "black" in team_config_str:
                            # Expecting black text -> Normal image is best
                            track_strategies[track_id] = 'normal'
                        else:
                            # Fallback to luminance check if config is ambiguous
                            color = team_colors.get(team_id)
                            if color:
                                # Calculate luminance: 0.299R + 0.587G + 0.114B
                                # Note: colors are BGR from OpenCV usually, but check team_classifier
                                # TeamClassifier returns RGB or BGR? extract_jersey_color converts to RGB.
                                r, g, b = color
                                luminance = 0.299*r + 0.587*g + 0.114*b
                                if luminance < 100: # Dark Jersey
                                    track_strategies[track_id] = 'inverted'
                                else:
                                    track_strategies[track_id] = 'normal'

            numbers = self.recognize_player_numbers_in_frame(frame, active_detections, track_strategies)
            
            # Collect number assignments weighted by confidence
            for track_id, (number, confidence) in numbers.items():
                frame_numbers[track_id].append((number, confidence))
                if confidence > 80:
                    confident_hits[track_id] += 1
            
            if f_idx % 10 == 0:
                print(f"Jersey OCR Progress: {f_idx}/{len(sampled_frames)} frames processed...")
        
        cap.release()
        
        # Determine final number assignments using confidence-weighted voting
        final_numbers = {}
        for track_id, obs_list in frame_numbers.items():
            if obs_list:
                # Aggregate confidence per number
                number_weights = defaultdict(float)
                number_counts = defaultdict(int)
                for number, confidence in obs_list:
                    number_weights[number] += confidence
                    number_counts[number] += 1
                
                # Pick number with highest total confidence
                best_num = max(number_weights, key=number_weights.get)
                avg_conf = number_weights[best_num] / number_counts[best_num]
                
                # Only assign if total weight/frequency is significant
                if number_counts[best_num] >= 2 and avg_conf > 30: 
                    final_numbers[track_id] = {
                        'number': best_num,
                        'confidence': avg_conf
                    }
        
        # Cache the results
        if use_cache and final_numbers:
            self.cache_manager.save_jersey_numbers(video_path, final_numbers)
        
        self.player_numbers = final_numbers
        print(f"Recognized jersey numbers for {len(final_numbers)} players")
        
        return final_numbers
    
    def update_tracking_data_with_numbers(self, match_id: int, 
                                        jersey_numbers: Dict[int, int]):
        """
        Update tracking data in database with recognized jersey numbers.
        
        Args:
            match_id: Database match ID
            jersey_numbers: Dictionary mapping track_id to jersey number
        """
        if not jersey_numbers:
            return
        
        from models import DatabaseManager, TrackingData
        from sqlalchemy import and_
        
        db_manager = DatabaseManager()
        
        with db_manager as session:
            # Update all tracking records with jersey numbers
            for track_id, data in jersey_numbers.items():
                jersey_number = data['number'] if isinstance(data, dict) else data
                session.query(TrackingData).filter(
                    and_(
                        TrackingData.match_id == match_id,
                        TrackingData.track_id == track_id
                    )
                ).update({'jersey_number': jersey_number})
            
            session.commit()
        
        print(f"Updated {len(jersey_numbers)} players with jersey numbers")
    
    def get_player_jersey_number(self, track_id: int) -> Optional[int]:
        """
        Get the jersey number for a player.
        
        Args:
            track_id: Player track identifier
            
        Returns:
            Jersey number or None if not recognized
        """
        return self.player_numbers.get(track_id)


# Extend CacheManager to handle jersey number recognition
def save_jersey_numbers(self, video_path: str, jersey_numbers: Dict[int, int]):
    """Save jersey number recognition results to cache."""
    cache_path = self.get_cache_path(video_path, "_jersey_numbers")
    
    cache_data = {
        'video_path': video_path,
        'jersey_numbers': jersey_numbers,
        'timestamp': time.time()
    }
    
    with open(cache_path, 'wb') as f:
        pickle.dump(cache_data, f)
    
    print(f"Cached jersey numbers to {cache_path}")


def load_jersey_numbers(self, video_path: str) -> Optional[Dict[int, int]]:
    """Load jersey number recognition results from cache."""
    cache_path = self.get_cache_path(video_path, "_jersey_numbers")
    
    if not os.path.exists(cache_path):
        return None
    
    try:
        with open(cache_path, 'rb') as f:
            cache_data = pickle.load(f)
            
        if cache_data.get('video_path') != video_path:
            return None
            
        return cache_data.get('jersey_numbers', {})
        
    except Exception as e:
        print(f"Error loading jersey number cache: {e}")
        return None


# Add methods to CacheManager if they don't exist
if not hasattr(CacheManager, 'save_jersey_numbers'):
    CacheManager.save_jersey_numbers = save_jersey_numbers
if not hasattr(CacheManager, 'load_jersey_numbers'):
    CacheManager.load_jersey_numbers = load_jersey_numbers