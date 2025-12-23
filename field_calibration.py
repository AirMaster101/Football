"""
Field calibration module for Football Analysis System
Provides interface for calibrating camera view to real-world coordinates.
"""

import cv2
import numpy as np
import json
import time
from typing import List, Dict, Tuple, Optional
import pickle
import os

from utils import CacheManager, CalibrationUtils


class FieldCalibrator:
    """
    Handles field calibration by allowing users to select corresponding points
    between the video frame and real-world field coordinates.
    """
    
    def __init__(self, cache_manager: Optional[CacheManager] = None):
        """
        Initialize the field calibrator.
        
        Args:
            cache_manager: Cache manager instance for storing calibration data
        """
        self.cache_manager = cache_manager or CacheManager()
        self.calibration_points = []  # List of (image_point, real_point) tuples
        self.homography_matrix = None
        
        # Standard football field dimensions in meters
        self.field_width = 105.0  # Standard field width
        self.field_height = 68.0   # Standard field height
        
    def get_standard_field_points(self) -> List[Tuple[float, float]]:
        """
        Get standard field corner points in real-world coordinates.
        
        Returns:
            List of (x, y) coordinates for field corners in meters
        """
        # Define field corners in real-world coordinates (meters)
        # Assuming origin (0,0) is top-left corner
        return [
            (0, 0),                    # Top-left corner
            (self.field_width, 0),      # Top-right corner
            (self.field_width, self.field_height),  # Bottom-right corner
            (0, self.field_height)      # Bottom-left corner
        ]
    
    def select_calibration_points_interactive(self, video_path: str) -> bool:
        """
        Interactive point selection for field calibration.
        
        Args:
            video_path: Path to video file
            
        Returns:
            True if calibration successful, False otherwise
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Could not open video: {video_path}")
            return False
        
        # Get a frame from the middle of the video
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        middle_frame = total_frames // 2
        cap.set(cv2.CAP_PROP_POS_FRAMES, middle_frame)
        
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            print("Could not read frame from video")
            return False
        
        # Create a copy for drawing
        calibration_frame = frame.copy()
        
        # Instructions
        print("\n=== Field Calibration Instructions ===")
        print("Click on the four corners of the football field in this order:")
        print("1. Top-left corner")
        print("2. Top-right corner") 
        print("3. Bottom-right corner")
        print("4. Bottom-left corner")
        print("\nPress 'r' to reset points")
        print("Press 'q' to finish and save calibration")
        print("Press 'ESC' to cancel calibration")
        
        # Mouse callback function
        def mouse_callback(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN and len(self.calibration_points) < 4:
                self.calibration_points.append(((x, y), None))
                # Draw point on frame
                cv2.circle(calibration_frame, (x, y), 5, (0, 255, 0), -1)
                cv2.putText(calibration_frame, f"{len(self.calibration_points)}", 
                           (x + 10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Set up window and mouse callback
        window_name = "Field Calibration - Click on Field Corners"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(window_name, mouse_callback)
        
        while True:
            cv2.imshow(window_name, calibration_frame)
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('r'):  # Reset
                self.calibration_points.clear()
                calibration_frame = frame.copy()
                print("Reset calibration points")
                
            elif key == ord('q'):  # Finish
                if len(self.calibration_points) == 4:
                    break
                else:
                    print(f"Please select exactly 4 points (currently have {len(self.calibration_points)})")
                    
            elif key == 27:  # ESC
                cv2.destroyAllWindows()
                return False
        
        cv2.destroyAllWindows()
        
        # Map to standard field coordinates
        field_points = self.get_standard_field_points()
        
        # Update calibration points with real-world coordinates
        updated_points = []
        for i, ((img_x, img_y), _) in enumerate(self.calibration_points):
            updated_points.append(((img_x, img_y), field_points[i]))
        
        self.calibration_points = updated_points
        
        # Calculate homography matrix
        success = self.calculate_homography()
        
        if success:
            print("Field calibration completed successfully!")
            return True
        else:
            print("Failed to calculate homography matrix")
            return False
    
    def calculate_homography(self) -> bool:
        """
        Calculate homography matrix from calibration points.
        
        Returns:
            True if calculation successful, False otherwise
        """
        if len(self.calibration_points) != 4:
            print("Need exactly 4 calibration points")
            return False
        
        # Extract source and destination points
        src_points = [img_point for img_point, _ in self.calibration_points]
        dst_points = [real_point for _, real_point in self.calibration_points]
        
        try:
            self.homography_matrix = CalibrationUtils.create_homography_matrix(
                src_points, dst_points
            )
            return True
            
        except Exception as e:
            print(f"Error calculating homography: {e}")
            return False
    
    def load_calibration_from_file(self, calibration_file: str) -> bool:
        """
        Load calibration data from JSON file.
        
        Args:
            calibration_file: Path to calibration JSON file
            
        Returns:
            True if loading successful, False otherwise
        """
        try:
            with open(calibration_file, 'r') as f:
                data = json.load(f)
            
            # Extract calibration points
            points_data = data.get('calibration_points', [])
            self.calibration_points = [
                (tuple(img_point), tuple(real_point)) 
                for img_point, real_point in points_data
            ]
            
            # Calculate homography matrix
            success = self.calculate_homography()
            
            if success:
                print(f"Loaded calibration from {calibration_file}")
                return True
            else:
                print("Failed to calculate homography from loaded data")
                return False
                
        except Exception as e:
            print(f"Error loading calibration file: {e}")
            return False
    
    def save_calibration_to_file(self, calibration_file: str) -> bool:
        """
        Save calibration data to JSON file.
        
        Args:
            calibration_file: Path to save calibration JSON file
            
        Returns:
            True if saving successful, False otherwise
        """
        try:
            # Convert calibration points to serializable format
            points_data = [
                [list(img_point), list(real_point)] 
                for img_point, real_point in self.calibration_points
            ]
            
            data = {
                'calibration_points': points_data,
                'field_width': self.field_width,
                'field_height': self.field_height,
                'homography_matrix': self.homography_matrix.tolist() if self.homography_matrix is not None else None
            }
            
            with open(calibration_file, 'w') as f:
                json.dump(data, f, indent=2)
            
            print(f"Saved calibration to {calibration_file}")
            return True
            
        except Exception as e:
            print(f"Error saving calibration file: {e}")
            return False
    
    def load_calibration_from_cache(self, video_path: str) -> bool:
        """
        Load calibration data from cache.
        
        Args:
            video_path: Path to video file
            
        Returns:
            True if loading successful, False otherwise
        """
        cached_data = self.cache_manager.load_field_calibration(video_path)
        if cached_data:
            self.calibration_points = cached_data.get('calibration_points', [])
            homography_data = cached_data.get('homography_matrix')
            
            if homography_data:
                self.homography_matrix = np.array(homography_data)
                print(f"Loaded field calibration from cache for {video_path}")
                return True
        
        return False
    
    def save_calibration_to_cache(self, video_path: str) -> bool:
        """
        Save calibration data to cache.
        
        Args:
            video_path: Path to video file
            
        Returns:
            True if saving successful, False otherwise
        """
        if not self.homography_matrix is not None:
            return False
        
        cache_data = {
            'calibration_points': self.calibration_points,
            'homography_matrix': self.homography_matrix.tolist(),
            'field_width': self.field_width,
            'field_height': self.field_height
        }
        
        self.cache_manager.save_field_calibration(video_path, cache_data)
        print(f"Saved field calibration to cache for {video_path}")
        return True
    
    def get_homography_matrix(self) -> Optional[np.ndarray]:
        """
        Get the calculated homography matrix.
        
        Returns:
            3x3 homography matrix or None if not calculated
        """
        return self.homography_matrix
    
    def transform_point(self, point: Tuple[float, float]) -> Optional[Tuple[float, float]]:
        """
        Transform a point from image coordinates to real-world coordinates.
        
        Args:
            point: (x, y) point in image coordinates
            
        Returns:
            (x, y) point in real-world coordinates or None if transformation fails
        """
        if self.homography_matrix is None:
            return None
        
        try:
            transformed = CalibrationUtils.transform_points([point], self.homography_matrix)
            return transformed[0] if transformed else None
        except Exception as e:
            print(f"Error transforming point: {e}")
            return None
    
    def visualize_calibration(self, frame: np.ndarray) -> np.ndarray:
        """
        Visualize calibration on a frame.
        
        Args:
            frame: Input frame
            
        Returns:
            Frame with calibration visualization
        """
        vis_frame = frame.copy()
        
        # Draw calibration points
        for i, ((img_x, img_y), real_point) in enumerate(self.calibration_points):
            # Draw point
            cv2.circle(vis_frame, (int(img_x), int(img_y)), 8, (0, 255, 0), -1)
            
            # Draw label
            if real_point:
                label = f"({real_point[0]:.1f}, {real_point[1]:.1f})m"
                cv2.putText(vis_frame, label, 
                           (int(img_x) + 10, int(img_y) - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Draw field outline if homography is available
        if self.homography_matrix is not None:
            # Transform field corners to image coordinates
            field_corners = self.get_standard_field_points()
            try:
                # Calculate inverse homography to transform real-world to image coordinates
                inv_h = np.linalg.inv(self.homography_matrix)
                
                image_corners = []
                for real_point in field_corners:
                    # Convert to homogeneous coordinates
                    real_homo = np.array([real_point[0], real_point[1], 1])
                    # Apply inverse transformation
                    img_homo = inv_h @ real_homo
                    if img_homo[2] != 0:
                        img_x = img_homo[0] / img_homo[2]
                        img_y = img_homo[1] / img_homo[2]
                        image_corners.append((int(img_x), int(img_y)))
                
                # Draw field outline
                if len(image_corners) == 4:
                    for i in range(4):
                        next_i = (i + 1) % 4
                        cv2.line(vis_frame, image_corners[i], image_corners[next_i], 
                                (255, 0, 0), 3)
                        
            except Exception as e:
                print(f"Error drawing field outline: {e}")
        
        return vis_frame


# Extend CacheManager to handle field calibration
def save_field_calibration(self, video_path: str, calibration_data: Dict):
    """Save field calibration data to cache."""
    cache_path = self.get_cache_path(video_path, "_field_calibration")
    
    cache_data = {
        'video_path': video_path,
        'calibration_data': calibration_data,
        'timestamp': time.time()
    }
    
    with open(cache_path, 'wb') as f:
        pickle.dump(cache_data, f)
    
    print(f"Cached field calibration to {cache_path}")


def load_field_calibration(self, video_path: str) -> Optional[Dict]:
    """Load field calibration data from cache."""
    cache_path = self.get_cache_path(video_path, "_field_calibration")
    
    if not os.path.exists(cache_path):
        return None
    
    try:
        with open(cache_path, 'rb') as f:
            cache_data = pickle.load(f)
            
        if cache_data.get('video_path') != video_path:
            return None
            
        return cache_data.get('calibration_data', {})
        
    except Exception as e:
        print(f"Error loading field calibration cache: {e}")
        return None


# Add methods to CacheManager
CacheManager.save_field_calibration = save_field_calibration
CacheManager.load_field_calibration = load_field_calibration