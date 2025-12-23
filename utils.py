"""
Utility functions for Football Analysis System
Provides caching, optimization, and helper functions.
"""

import os
import pickle
import numpy as np
import cv2
import time
from typing import Dict, List, Tuple, Optional, Any, Union
from pathlib import Path
import hashlib
import json

from config import get_config


class CacheManager:
    """Manages caching of detection results and intermediate data"""
    
    def __init__(self, cache_dir: Optional[str] = None):
        """
        Initialize cache manager.
        
        Args:
            cache_dir: Directory to store cache files (uses config if None)
        """
        config = get_config()
        self.cache_dir = cache_dir or config.CACHE_DIR
        os.makedirs(self.cache_dir, exist_ok=True)
    
    def _calculate_file_hash(self, file_path: str) -> str:
        """Calculate MD5 hash of file content to ensure cache matches exact file version."""
        if not os.path.exists(file_path):
            return hashlib.md5(file_path.encode()).hexdigest()[:8]
            
        hash_md5 = hashlib.md5()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()[:8]

    def get_cache_path(self, video_path: str, suffix: str = "") -> str:
        """
        Generate cache file path for a video based on its content hash.
        
        Args:
            video_path: Path to video file
            suffix: Additional suffix for cache file
            
        Returns:
            Path to cache file
        """
        video_name = Path(video_path).stem
        # Use content hash instead of path hash to detect identical videos with different names
        hash_suffix = self._calculate_file_hash(video_path)
        filename = f"{video_name}_{hash_suffix}{suffix}.pkl"
        return os.path.join(self.cache_dir, filename)
    
    def save_detections(self, video_path: str, detections: List[Dict], is_dev: bool = True) -> None:
        """
        Save detection results to cache.
        
        Args:
            video_path: Path to video file
            detections: List of detection dictionaries
            is_dev: Whether these detections were generated in dev mode
        """
        cache_path = self.get_cache_path(video_path, "_detections")
        
        cache_data = {
            'video_path': video_path,
            'detections': detections,
            'timestamp': time.time(),
            'is_dev': is_dev,
            'config': get_config().to_dict()
        }
        
        with open(cache_path, 'wb') as f:
            pickle.dump(cache_data, f)
        
        print(f"Cached {'DEV' if is_dev else 'PROD'} detections to {cache_path}")
    
    def load_detections(self, video_path: str, force_full: bool = False) -> Optional[List[Dict]]:
        """
        Load detection results from cache.
        
        Args:
            video_path: Path to video file
            force_full: If True, ignore cache if it was created in dev mode
            
        Returns:
            List of detection dictionaries or None if not found/invalid
        """
        cache_path = self.get_cache_path(video_path, "_detections")
        
        if not os.path.exists(cache_path):
            return None
        
        try:
            with open(cache_path, 'rb') as f:
                cache_data = pickle.load(f)
                
            # Verify cache is for the same video
            if cache_data.get('video_path') != video_path:
                return None
            
            # If we need full detections but cache is from dev mode, ignore it
            if force_full and cache_data.get('is_dev', True):
                print(f"Ignoring dev-mode cache for {video_path} as full processing is requested")
                return None
                
            return cache_data.get('detections', [])
            
        except Exception as e:
            print(f"Error loading cache: {e}")
            return None
    
    def save_tracking_data(self, video_path: str, tracking_data: List[Dict]) -> None:
        """
        Save tracking results to cache.
        
        Args:
            video_path: Path to video file
            tracking_data: List of tracking dictionaries
        """
        cache_path = self.get_cache_path(video_path, "_tracking")
        
        cache_data = {
            'video_path': video_path,
            'tracking_data': tracking_data,
            'timestamp': time.time()
        }
        
        with open(cache_path, 'wb') as f:
            pickle.dump(cache_data, f)
        
        print(f"Cached tracking data to {cache_path}")
    
    def load_tracking_data(self, video_path: str, force_full: bool = False) -> Optional[List[Dict]]:
        """
        Load tracking results from cache.
        
        Args:
            video_path: Path to video file
            force_full: If True, ignore cache if it was created in dev mode
            
        Returns:
            List of tracking dictionaries or None if not found/invalid
        """
        cache_path = self.get_cache_path(video_path, "_tracking")
        
        if not os.path.exists(cache_path):
            return None
        
        try:
            with open(cache_path, 'rb') as f:
                cache_data = pickle.load(f)
                
            if cache_data.get('video_path') != video_path:
                return None
            
            # Optional: Check is_dev for tracking too if stored
            if force_full and cache_data.get('is_dev', True):
                return None
                
            return cache_data.get('tracking_data', [])
            
        except Exception as e:
            print(f"Error loading tracking cache: {e}")
            return None
    
    def clear_cache(self, video_path: Optional[str] = None) -> None:
        """
        Clear cache files.
        
        Args:
            video_path: Specific video to clear cache for (clears all if None)
        """
        if video_path:
            # Clear cache for specific video
            for suffix in ["_detections", "_tracking"]:
                cache_path = self.get_cache_path(video_path, suffix)
                if os.path.exists(cache_path):
                    os.remove(cache_path)
                    print(f"Removed cache file: {cache_path}")
        else:
            # Clear all cache
            for file in os.listdir(self.cache_dir):
                file_path = os.path.join(self.cache_dir, file)
                if os.path.isfile(file_path):
                    os.remove(file_path)
            print(f"Cleared all cache files in {self.cache_dir}")


class VideoUtils:
    """Utilities for video processing"""
    
    @staticmethod
    def get_video_info(video_path: str) -> Dict[str, Any]:
        """
        Get video information including FPS, frame count, resolution.
        
        Args:
            video_path: Path to video file
            
        Returns:
            Dictionary with video information
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")
        
        info = {
            'fps': cap.get(cv2.CAP_PROP_FPS),
            'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'duration_seconds': 0
        }
        
        if info['fps'] > 0:
            info['duration_seconds'] = info['frame_count'] / info['fps']
        
        cap.release()
        return info
    
    @staticmethod
    def extract_frames(video_path: str, max_frames: Optional[int] = None,
                      frame_skip: int = 1):
        """
        Extract frames from video with optional skipping.
        
        Args:
            video_path: Path to video file
            max_frames: Maximum number of frames to extract
            frame_skip: Skip N frames between extractions
            
        Yields:
            Tuple of (frame, frame_number)
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")
        
        frame_count = 0
        extracted_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_count % frame_skip == 0:
                yield frame, frame_count
                extracted_count += 1
                
                if max_frames and extracted_count >= max_frames:
                    break
            
            frame_count += 1
        
        cap.release()
    
    @staticmethod
    def save_frame(frame: np.ndarray, output_path: str) -> None:
        """
        Save a frame to disk.
        
        Args:
            frame: Frame image
            output_path: Path to save frame
        """
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cv2.imwrite(output_path, frame)


class TrackingUtils:
    """Utilities for object tracking"""
    
    @staticmethod
    def calculate_iou(box1: List[float], box2: List[float]) -> float:
        """
        Calculate Intersection over Union (IoU) of two bounding boxes.
        
        Args:
            box1: [x1, y1, x2, y2]
            box2: [x1, y1, x2, y2]
            
        Returns:
            IoU value between 0 and 1
        """
        # Determine the coordinates of the intersection rectangle
        x_left = max(box1[0], box2[0])
        y_top = max(box1[1], box2[1])
        x_right = min(box1[2], box2[2])
        y_bottom = min(box1[3], box2[3])
        
        if x_right < x_left or y_bottom < y_top:
            return 0.0
        
        # Calculate area of intersection and union
        intersection_area = (x_right - x_left) * (y_bottom - y_top)
        box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
        box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
        
        union_area = box1_area + box2_area - intersection_area
        if union_area == 0:
            return 0.0
            
        iou = intersection_area / float(union_area)
        return iou
    
    @staticmethod
    def calculate_distance(point1: Tuple[float, float], 
                          point2: Tuple[float, float]) -> float:
        """
        Calculate Euclidean distance between two points.
        
        Args:
            point1: (x, y) coordinates
            point2: (x, y) coordinates
            
        Returns:
            Euclidean distance
        """
        return np.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)
    
    @staticmethod
    def interpolate_positions(positions: List[Tuple[int, float, float]], 
                             max_gap: int = 5) -> List[Tuple[int, float, float]]:
        """
        Interpolate missing positions in a track.
        
        Args:
            positions: List of (frame_number, x, y) tuples
            max_gap: Maximum gap to interpolate across
            
        Returns:
            List with interpolated positions
        """
        if len(positions) < 2:
            return positions
        
        # Sort by frame number
        positions = sorted(positions, key=lambda x: x[0])
        
        interpolated = []
        for i in range(len(positions)):
            interpolated.append(positions[i])
            
            # Check if we need to interpolate to next position
            if i < len(positions) - 1:
                current_frame, current_x, current_y = positions[i]
                next_frame, next_x, next_y = positions[i + 1]
                
                gap = next_frame - current_frame
                if 1 < gap <= max_gap:
                    # Interpolate missing frames
                    for j in range(1, gap):
                        alpha = j / gap
                        interp_x = current_x + alpha * (next_x - current_x)
                        interp_y = current_y + alpha * (next_y - current_y)
                        interp_frame = current_frame + j
                        interpolated.append((interp_frame, interp_x, interp_y))
        
        return sorted(interpolated, key=lambda x: x[0])


class CalibrationUtils:
    """Utilities for field calibration and coordinate transformation"""
    
    @staticmethod
    def create_homography_matrix(src_points: List[Tuple[float, float]], 
                                dst_points: List[Tuple[float, float]]) -> np.ndarray:
        """
        Create homography matrix for coordinate transformation.
        
        Args:
            src_points: Source points in image coordinates
            dst_points: Destination points in real-world coordinates
            
        Returns:
            3x3 homography matrix
        """
        if len(src_points) != 4 or len(dst_points) != 4:
            raise ValueError("Exactly 4 points are required for homography")
        
        src_array = np.array(src_points, dtype=np.float32)
        dst_array = np.array(dst_points, dtype=np.float32)
        
        homography, _ = cv2.findHomography(src_array, dst_array)
        return homography
    
    @staticmethod
    def transform_points(points: List[Tuple[float, float]], 
                        homography: np.ndarray) -> List[Tuple[float, float]]:
        """
        Transform points using homography matrix.
        
        Args:
            points: List of (x, y) points to transform
            homography: 3x3 homography matrix
            
        Returns:
            List of transformed points
        """
        transformed = []
        for x, y in points:
            # Convert to homogeneous coordinates
            point = np.array([x, y, 1])
            
            # Apply transformation
            transformed_point = homography @ point
            
            # Convert back from homogeneous coordinates
            if transformed_point[2] != 0:
                tx = transformed_point[0] / transformed_point[2]
                ty = transformed_point[1] / transformed_point[2]
                transformed.append((tx, ty))
        
        return transformed


class PerformanceTimer:
    """Context manager for timing operations"""
    
    def __init__(self, description: str = "Operation"):
        self.description = description
        self.start_time = None
    
    def __enter__(self):
        self.start_time = time.time()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        elapsed = time.time() - self.start_time
        print(f"{self.description} completed in {elapsed:.2f} seconds")


# Global cache manager instance
cache_manager = CacheManager()