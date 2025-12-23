"""
Team classification module for Football Analysis System
Classifies players into teams based on their jersey colors and positions.
"""

import cv2
import numpy as np
import time
from typing import List, Dict, Tuple, Optional
from collections import defaultdict, Counter
import pickle
import os

from utils import CacheManager, TrackingUtils


class TeamClassifier:
    """
    Classifies players into teams based on jersey colors and spatial clustering.
    """
    
    def __init__(self, cache_manager: Optional[CacheManager] = None):
        """
        Initialize the team classifier.
        
        Args:
            cache_manager: Cache manager instance for storing team assignments
        """
        self.cache_manager = cache_manager or CacheManager()
        self.team_colors = {}  # team_id -> dominant color
        self.player_teams = {}  # track_id -> team_id
        
    def extract_jersey_color(self, frame: np.ndarray, bbox: List[float]) -> Optional[Tuple[int, int, int]]:
        """
        Extract the dominant color from the jersey region of a player.
        
        Args:
            frame: Video frame
            bbox: Bounding box [x1, y1, x2, y2] of the player
            
        Returns:
            Dominant RGB color tuple or None if extraction fails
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
        
        # Focus on upper torso region (jersey area)
        # Approximate jersey area as upper 40% of the bounding box
        jersey_height = int((y2 - y1) * 0.4)
        jersey_region = player_region[:jersey_height, :]
        
        if jersey_region.size == 0:
            return None
        
        # Convert to RGB for color analysis
        jersey_rgb = cv2.cvtColor(jersey_region, cv2.COLOR_BGR2RGB)
        
        # Reshape for K-means clustering
        pixels = jersey_rgb.reshape(-1, 3)
        
        # Remove very dark or very bright pixels (likely shadows or overexposure)
        mask = np.all(pixels > [30, 30, 30], axis=1) & np.all(pixels < [225, 225, 225], axis=1)
        filtered_pixels = pixels[mask]
        
        if len(filtered_pixels) < 10:  # Not enough valid pixels
            return None
        
        # Use K-means to find dominant color
        try:
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
            _, labels, centers = cv2.kmeans(
                filtered_pixels.astype(np.float32), 
                2,  # Find 2 dominant colors (jersey and background)
                None, 
                criteria, 
                10, 
                cv2.KMEANS_RANDOM_CENTERS
            )
            
            # Count occurrences of each cluster
            label_counts = Counter(labels.flatten())
            
            # Get the most common color (likely the jersey)
            dominant_label = max(label_counts, key=label_counts.get)
            dominant_color = centers[dominant_label].astype(int)
            
            return tuple(dominant_color)
            
        except Exception as e:
            print(f"Error in color extraction: {e}")
            return None
    
    def calculate_color_distance(self, color1: Tuple[int, int, int], 
                                color2: Tuple[int, int, int]) -> float:
        """
        Calculate Euclidean distance between two RGB colors.
        
        Args:
            color1: First RGB color tuple
            color2: Second RGB color tuple
            
        Returns:
            Color distance
        """
        return np.sqrt(sum((c1 - c2) ** 2 for c1, c2 in zip(color1, color2)))
    
    def classify_players_by_color(self, frame_detections: List[Dict], 
                                 frame: np.ndarray) -> Dict[int, int]:
        """
        Classify players in a frame based on their jersey colors.
        
        Args:
            frame_detections: List of detection dictionaries for the frame
            frame: Video frame
            
        Returns:
            Dictionary mapping track_id to team_id
        """
        frame_teams = {}
        player_colors = {}
        
        # Extract colors for all players in this frame
        for detection in frame_detections:
            if detection['object_type'] != 'player':
                continue
                
            track_id = detection.get('track_id')
            if track_id is None or track_id < 0:  # Skip if no track_id or it's the ball
                continue
                
            bbox = detection['bbox']
            color = self.extract_jersey_color(frame, bbox)
            
            if color:
                player_colors[track_id] = color
        
        # If we have established team colors, classify based on them
        if self.team_colors:
            for track_id, color in player_colors.items():
                # Find closest team color
                min_distance = float('inf')
                best_team_id = None
                
                for team_id, team_color in self.team_colors.items():
                    distance = self.calculate_color_distance(color, team_color)
                    if distance < min_distance:
                        min_distance = distance
                        best_team_id = team_id
                
                # Only assign if color is close enough to a team color
                if min_distance < 50:  # Threshold for color matching
                    frame_teams[track_id] = best_team_id
        
        # If we don't have team colors yet or need to establish them
        if not self.team_colors or len(set(frame_teams.values())) < 2:
            # Perform color clustering to find team colors, accounting for goalkeepers
            if len(player_colors) >= 4:
                colors = np.array(list(player_colors.values()))
                
                try:
                    # Detect number of players to decide k
                    # For 4+4, we might have up to 4 distinct color sets (Team1, GK1, Team2, GK2)
                    k = min(4, len(colors))
                    
                    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
                    _, labels, centers = cv2.kmeans(
                        colors.astype(np.float32), 
                        k, 
                        None, 
                        criteria, 
                        10, 
                        cv2.KMEANS_RANDOM_CENTERS
                    )
                    
                    # Merge clusters into 2 main teams
                    # Typically, larger clusters are outfield players, size 1 clusters are GKs
                    label_counts = Counter(labels.flatten())
                    sorted_labels = sorted(label_counts.items(), key=lambda x: x[1], reverse=True)
                    
                    # Assign top 2 clusters as main team bases
                    if len(sorted_labels) >= 2:
                        team0_cluster = sorted_labels[0][0]
                        team1_cluster = sorted_labels[1][0]
                        
                        team_mapping = {team0_cluster: 0, team1_cluster: 1}
                        
                        # Assign remaining (GK) clusters to closest main team
                        for i in range(2, len(sorted_labels)):
                            l = sorted_labels[i][0]
                            dist0 = self.calculate_color_distance(centers[l], centers[team0_cluster])
                            dist1 = self.calculate_color_distance(centers[l], centers[team1_cluster])
                            team_mapping[l] = 0 if dist0 < dist1 else 1
                        
                        self.team_colors = {
                            0: tuple(centers[team0_cluster].astype(int)),
                            1: tuple(centers[team1_cluster].astype(int))
                        }
                        
                        track_ids = list(player_colors.keys())
                        for i, track_id in enumerate(track_ids):
                            frame_teams[track_id] = team_mapping[int(labels[i])]
                            
                except Exception as e:
                    print(f"Error in robust color clustering: {e}")
        
        return frame_teams
    
    def classify_players_by_position(self, tracking_data: List[Dict]) -> Dict[int, int]:
        """
        Classify players into teams based on their spatial positions.
        Uses the fact that teams tend to occupy different halves of the field.
        
        Args:
            tracking_data: List of tracking data dictionaries
            
        Returns:
            Dictionary mapping track_id to team_id
        """
        if not tracking_data:
            return {}
        
        # Group positions by track_id
        player_positions = defaultdict(list)
        for track in tracking_data:
            if track['track_id'] >= 0:  # Players only (not ball)
                player_positions[track['track_id']].append((track['real_x'], track['real_y']))
        
        # Calculate average position for each player
        avg_positions = {}
        for track_id, positions in player_positions.items():
            if positions:
                avg_x = np.mean([p[0] for p in positions if p[0] is not None])
                avg_y = np.mean([p[1] for p in positions if p[1] is not None])
                avg_positions[track_id] = (avg_x, avg_y)
        
        if len(avg_positions) < 2:
            return {}
        
        # Find the median x-coordinate to split teams
        x_coords = [pos[0] for pos in avg_positions.values() if pos[0] is not None]
        if not x_coords:
            return {}
            
        median_x = np.median(x_coords)
        
        # Classify based on average position
        team_assignments = {}
        for track_id, (avg_x, avg_y) in avg_positions.items():
            if avg_x is not None:
                team_assignments[track_id] = 0 if avg_x < median_x else 1
        
        return team_assignments
    
    def classify_teams_for_match(self, match_id: int, video_path: str, 
                               detections: List[Dict], tracking_data: List[Dict],
                               use_cache: bool = True) -> Dict[int, int]:
        """
        Classify all players in a match into teams.
        
        Args:
            match_id: Database match ID
            video_path: Path to video file
            detections: List of all detection dictionaries
            tracking_data: List of tracking data dictionaries
            use_cache: Whether to use cached team assignments
            
        Returns:
            Dictionary mapping track_id to team_id
        """
        # Check cache first
        if use_cache:
            # We don't have a strict dev/prod distinction for teams yet, 
            # but we can force re-run if detections were full
            cached_teams = self.cache_manager.load_team_classifications(video_path)
            if cached_teams:
                self.player_teams = cached_teams
                print(f"Loaded team classifications from cache for {video_path}")
                return cached_teams
        
        # Group detections by frame
        detections_by_frame = defaultdict(list)
        for det in detections:
            detections_by_frame[det['frame_number']].append(det)
        
        # Sample frames for color analysis (every 30th frame)
        sampled_frames = sorted(detections_by_frame.keys())[::30]
        
        # Open video for frame extraction
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Could not open video for team classification: {video_path}")
            return {}
        
        frame_teams = defaultdict(list)
        
        # Process sampled frames
        for frame_num in sampled_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
            ret, frame = cap.read()
            if not ret:
                continue
            
            frame_detections = detections_by_frame[frame_num]
            
            # Add track_id information to detections
            track_dict = {track['frame_number']: track for track in tracking_data}
            for det in frame_detections:
                if det['object_type'] == 'player':
                    # Find corresponding tracking data
                    matching_tracks = [t for t in tracking_data 
                                     if t['frame_number'] == frame_num and 
                                     abs(t['pixel_x'] - (det['bbox'][0] + det['bbox'][2])/2) < 50]
                    if matching_tracks:
                        det['track_id'] = matching_tracks[0]['track_id']
            
            # Classify players in this frame
            teams = self.classify_players_by_color(frame_detections, frame)
            
            # Collect team assignments
            for track_id, team_id in teams.items():
                frame_teams[track_id].append(team_id)
        
        cap.release()
        
        # Determine final team assignments by majority vote
        final_teams = {}
        for track_id, team_list in frame_teams.items():
            if team_list:
                # Use most common team assignment
                team_counts = Counter(team_list)
                final_teams[track_id] = team_counts.most_common(1)[0][0]
        
        # If color-based classification failed, try position-based
        if len(set(final_teams.values())) < 2:
            print("Color classification insufficient, trying position-based classification")
            position_teams = self.classify_players_by_position(tracking_data)
            final_teams.update(position_teams)
        
        # Cache the results
        if use_cache and final_teams:
            self.cache_manager.save_team_classifications(video_path, final_teams)
        
        self.player_teams = final_teams
        print(f"Classified {len(final_teams)} players into {len(set(final_teams.values()))} teams")
        
        return final_teams
    
    def get_team_color(self, team_id: int) -> Optional[Tuple[int, int, int]]:
        """
        Get the representative color for a team.
        
        Args:
            team_id: Team identifier
            
        Returns:
            RGB color tuple or None if not available
        """
        return self.team_colors.get(team_id)
    
    def get_player_team(self, track_id: int) -> Optional[int]:
        """
        Get the team assignment for a player.
        
        Args:
            track_id: Player track identifier
            
        Returns:
            Team ID or None if not classified
        """
        return self.player_teams.get(track_id)


# Extend CacheManager to handle team classifications
def save_team_classifications(self, video_path: str, team_assignments: Dict[int, int]):
    """Save team classification results to cache."""
    cache_path = self.get_cache_path(video_path, "_teams")
    
    cache_data = {
        'video_path': video_path,
        'team_assignments': team_assignments,
        'timestamp': time.time()
    }
    
    with open(cache_path, 'wb') as f:
        pickle.dump(cache_data, f)
    
    print(f"Cached team classifications to {cache_path}")


def load_team_classifications(self, video_path: str) -> Optional[Dict[int, int]]:
    """Load team classification results from cache."""
    cache_path = self.get_cache_path(video_path, "_teams")
    
    if not os.path.exists(cache_path):
        return None
    
    try:
        with open(cache_path, 'rb') as f:
            cache_data = pickle.load(f)
            
        if cache_data.get('video_path') != video_path:
            return None
            
        return cache_data.get('team_assignments', {})
        
    except Exception as e:
        print(f"Error loading team classification cache: {e}")
        return None


# Add methods to CacheManager if they don't exist
if not hasattr(CacheManager, 'save_team_classifications'):
    CacheManager.save_team_classifications = save_team_classifications
if not hasattr(CacheManager, 'load_team_classifications'):
    CacheManager.load_team_classifications = load_team_classifications