"""
Advanced tracking module for Football Analysis System
Implements ByteTrack algorithm for more robust multi-object tracking.
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
from collections import defaultdict
import torch
from ultralytics import YOLO

from models import TrackingData
from utils import TrackingUtils


class ByteTrack:
    """
    ByteTrack implementation for multi-object tracking.
    A simplified version inspired by the original ByteTrack algorithm.
    """
    
    def __init__(self, track_thresh: float = 0.5, track_buffer: int = 30):
        """
        Initialize ByteTracker.
        
        Args:
            track_thresh: Detection confidence threshold
            track_buffer: Maximum frames to keep lost tracks
        """
        self.track_thresh = track_thresh
        self.track_buffer = track_buffer
        
        self.tracks = {}  # track_id -> Track object
        self.next_track_id = 0
        self.frame_count = 0
        
    def update(self, detections: List[Dict]) -> List[Dict]:
        """
        Update tracker with new detections.
        
        Args:
            detections: List of detection dictionaries with bbox and confidence
            
        Returns:
            List of track dictionaries with updated positions
        """
        self.frame_count += 1
        
        # Convert detections to format expected by tracker
        dets = []
        for det in detections:
            if det['confidence'] >= self.track_thresh:
                x1, y1, x2, y2 = det['bbox']
                dets.append([x1, y1, x2, y2, det['confidence']])
        
        if not dets:
            # No detections, just update existing tracks
            return self._update_tracks_without_detections()
        
        # Convert to numpy array
        dets = np.array(dets)
        
        # Predict track positions for current frame
        predicted_tracks = self._predict_tracks()
        
        # Associate detections with existing tracks
        matched_dets, matched_tracks, unmatched_dets, unmatched_tracks = self._associate_detections_to_tracks(
            dets, predicted_tracks
        )
        
        # Update matched tracks
        track_results = []
        for det_idx, track_idx in zip(matched_dets, matched_tracks):
            track_id = list(self.tracks.keys())[track_idx]
            track = self.tracks[track_id]
            
            # Update track with new detection
            track['bbox'] = dets[det_idx][:4]
            track['confidence'] = dets[det_idx][4]
            track['last_frame'] = self.frame_count
            track['lost_count'] = 0
            
            # Calculate center point
            x1, y1, x2, y2 = track['bbox']
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2
            track['center'] = (center_x, center_y)
            
            track_results.append({
                'track_id': track_id,
                'bbox': track['bbox'],
                'center': track['center'],
                'confidence': track['confidence'],
                'state': 'confirmed'
            })
        
        # Create new tracks for unmatched detections
        for det_idx in unmatched_dets:
            track_id = self.next_track_id
            self.next_track_id += 1
            
            x1, y1, x2, y2 = dets[det_idx][:4]
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2
            
            self.tracks[track_id] = {
                'bbox': dets[det_idx][:4],
                'center': (center_x, center_y),
                'confidence': dets[det_idx][4],
                'state': 'tentative',
                'last_frame': self.frame_count,
                'lost_count': 0,
                'history': [(center_x, center_y)]
            }
            
            track_results.append({
                'track_id': track_id,
                'bbox': self.tracks[track_id]['bbox'],
                'center': self.tracks[track_id]['center'],
                'confidence': self.tracks[track_id]['confidence'],
                'state': 'tentative'
            })
        
        # Mark unmatched tracks as lost
        for track_idx in unmatched_tracks:
            track_id = list(self.tracks.keys())[track_idx]
            track = self.tracks[track_id]
            track['lost_count'] += 1
            track['state'] = 'lost'
            
            # Keep lost tracks in results for a few frames
            if track['lost_count'] <= 5:
                track_results.append({
                    'track_id': track_id,
                    'bbox': track['bbox'],
                    'center': track['center'],
                    'confidence': track['confidence'],
                    'state': 'lost'
                })
        
        # Remove tracks that have been lost for too long
        tracks_to_remove = []
        for track_id, track in self.tracks.items():
            if track['lost_count'] > self.track_buffer:
                tracks_to_remove.append(track_id)
        
        for track_id in tracks_to_remove:
            del self.tracks[track_id]
        
        return track_results
    
    def _predict_tracks(self) -> np.ndarray:
        """Predict track positions for current frame"""
        if not self.tracks:
            return np.array([])
        
        predicted = []
        for track in self.tracks.values():
            # Simple linear prediction based on last movement
            if len(track['history']) >= 2:
                # Calculate velocity
                prev_pos = track['history'][-2]
                curr_pos = track['history'][-1]
                velocity = (curr_pos[0] - prev_pos[0], curr_pos[1] - prev_pos[1])
                
                # Predict next position
                pred_x = curr_pos[0] + velocity[0]
                pred_y = curr_pos[1] + velocity[1]
                pred_center = (pred_x, pred_y)
            else:
                pred_center = track['center']
            
            # Create predicted bbox (same size, new center)
            x1, y1, x2, y2 = track['bbox']
            width = x2 - x1
            height = y2 - y1
            
            pred_bbox = [
                pred_center[0] - width/2,
                pred_center[1] - height/2,
                pred_center[0] + width/2,
                pred_center[1] + height/2
            ]
            
            predicted.append(pred_bbox + [track['confidence']])
        
        return np.array(predicted) if predicted else np.array([])
    
    def _associate_detections_to_tracks(self, dets: np.ndarray, tracks: np.ndarray):
        """Associate detections with existing tracks using IoU"""
        if len(dets) == 0:
            return [], [], list(range(len(dets))), []
        
        if len(tracks) == 0:
            return list(range(len(dets))), [], [], []
        
        # Calculate IoU matrix
        iou_matrix = np.zeros((len(dets), len(tracks)))
        for i, det in enumerate(dets):
            for j, track in enumerate(tracks):
                iou = TrackingUtils.calculate_iou(det[:4], track[:4])
                iou_matrix[i, j] = iou
        
        # Hungarian algorithm for optimal assignment
        try:
            from scipy.optimize import linear_sum_assignment
            row_ind, col_ind = linear_sum_assignment(-iou_matrix)  # Negative for maximization
        except ImportError:
            # Fallback to greedy assignment if scipy not available
            row_ind, col_ind = self._greedy_assignment(iou_matrix)
        
        # Find matches
        matched_dets = []
        matched_tracks = []
        unmatched_dets = []
        unmatched_tracks = []
        
        track_matched = [False] * len(tracks)
        det_matched = [False] * len(dets)
        
        for i, j in zip(row_ind, col_ind):
            if iou_matrix[i, j] > 0.3:  # IoU threshold
                matched_dets.append(i)
                matched_tracks.append(j)
                det_matched[i] = True
                track_matched[j] = True
        
        # Find unmatched detections
        for i, matched in enumerate(det_matched):
            if not matched:
                unmatched_dets.append(i)
        
        # Find unmatched tracks
        for j, matched in enumerate(track_matched):
            if not matched:
                unmatched_tracks.append(j)
        
        return matched_dets, matched_tracks, unmatched_dets, unmatched_tracks
    
    def _greedy_assignment(self, iou_matrix: np.ndarray):
        """Greedy assignment fallback when scipy is not available"""
        row_ind = []
        col_ind = []
        used_rows = set()
        used_cols = set()
        
        # Sort by IoU value (descending)
        matches = []
        for i in range(iou_matrix.shape[0]):
            for j in range(iou_matrix.shape[1]):
                matches.append((iou_matrix[i, j], i, j))
        
        matches.sort(reverse=True)
        
        for iou_val, i, j in matches:
            if i not in used_rows and j not in used_cols and iou_val > 0.3:
                row_ind.append(i)
                col_ind.append(j)
                used_rows.add(i)
                used_cols.add(j)
        
        return row_ind, col_ind
    
    def _update_tracks_without_detections(self) -> List[Dict]:
        """Update tracks when no detections are available"""
        track_results = []
        
        for track_id, track in self.tracks.items():
            track['lost_count'] += 1
            track['state'] = 'lost'
            
            # Keep lost tracks in results for a few frames
            if track['lost_count'] <= 5:
                track_results.append({
                    'track_id': track_id,
                    'bbox': track['bbox'],
                    'center': track['center'],
                    'confidence': track['confidence'],
                    'state': 'lost'
                })
        
        # Remove tracks that have been lost for too long
        tracks_to_remove = []
        for track_id, track in self.tracks.items():
            if track['lost_count'] > self.track_buffer:
                tracks_to_remove.append(track_id)
        
        for track_id in tracks_to_remove:
            del self.tracks[track_id]
        
        return track_results


class AdvancedFootballTracker:
    """
    Advanced football tracker using ByteTrack algorithm with sport-specific optimizations.
    """
    
    def __init__(self, max_track_gap: int = 10, iou_threshold: float = 0.3):
        """
        Initialize advanced tracker.
        
        Args:
            max_track_gap: Maximum frames gap for track continuity
            iou_threshold: IoU threshold for track matching
        """
        self.player_tracker = ByteTrack(track_thresh=0.5, track_buffer=max_track_gap)
        self.ball_tracker = ByteTrack(track_thresh=0.5, track_buffer=max_track_gap)
        self.max_track_gap = max_track_gap
        self.iou_threshold = iou_threshold
        
        # Sport-specific parameters
        self.max_player_speed = 10.0  # Maximum expected player speed (m/frame)
        self.max_ball_speed = 20.0    # Maximum expected ball speed (m/frame)
        
    def track_objects(self, detections_by_frame: Dict[int, List[Dict]]) -> List[Dict]:
        """
        Track objects across multiple frames.
        
        Args:
            detections_by_frame: Dictionary mapping frame number to detections
            
        Returns:
            List of tracking data dictionaries
        """
        all_tracking_data = []
        
        # Process frames in order
        sorted_frames = sorted(detections_by_frame.keys())
        
        for frame_num in sorted_frames:
            frame_detections = detections_by_frame[frame_num]
            
            # Separate detections by type
            player_dets = [d for d in frame_detections if d['object_type'] == 'player']
            ball_dets = [d for d in frame_detections if d['object_type'] == 'ball']
            
            # Update trackers
            player_results = self.player_tracker.update(player_dets)
            ball_results = self.ball_tracker.update(ball_dets)
            
            # Process player results (track_id >= 0)
            for track in player_results:
                if track['state'] in ['confirmed', 'lost'] and track['lost_count'] <= 5:
                    tracking_record = {
                        'frame_number': frame_num,
                        'track_id': track['track_id'],
                        'team_id': None,
                        'jersey_number': None,
                        'pixel_x': track['center'][0],
                        'pixel_y': track['center'][1],
                        'real_x': None,
                        'real_y': None
                    }
                    all_tracking_data.append(tracking_record)
            
            # Process ball results (track_id < 0)
            for track in ball_results:
                if track['state'] in ['confirmed', 'lost'] and track['lost_count'] <= 5:
                    tracking_record = {
                        'frame_number': frame_num,
                        'track_id': - (track['track_id'] + 1),  # Map 0 -> -1, 1 -> -2, etc.
                        'team_id': None,
                        'jersey_number': None,
                        'pixel_x': track['center'][0],
                        'pixel_y': track['center'][1],
                        'real_x': None,
                        'real_y': None
                    }
                    all_tracking_data.append(tracking_record)
        
        return all_tracking_data
    
    def apply_sport_constraints(self, tracking_data: List[Dict], 
                           fps: float = 25.0) -> List[Dict]:
        """
        Apply sport-specific constraints to tracking data.
        
        Args:
            tracking_data: List of tracking data dictionaries
            fps: Video frame rate
            
        Returns:
            Filtered tracking data
        """
        # Group by track_id
        tracks_by_id = defaultdict(list)
        for track in tracking_data:
            tracks_by_id[track['track_id']].append(track)
        
        filtered_data = []
        
        for track_id, track_list in tracks_by_id.items():
            # Sort by frame number
            track_list.sort(key=lambda x: x['frame_number'])
            
            # Apply speed constraints
            valid_positions = []
            for i, track in enumerate(track_list):
                if i == 0:
                    # First position is always valid
                    valid_positions.append(track)
                    continue
                
                # Calculate distance from previous position
                prev_track = track_list[i-1]
                distance = np.sqrt(
                    (track['pixel_x'] - prev_track['pixel_x'])**2 +
                    (track['pixel_y'] - prev_track['pixel_y'])**2
                )
                
                # Convert to meters (assuming calibration will be applied later)
                # For now, use pixel distance as a proxy
                max_distance = self.max_player_speed  # pixels per frame
                
                # Check if movement is reasonable
                if distance <= max_distance:
                    valid_positions.append(track)
                else:
                    # Skip this position (likely a tracking error)
                    print(f"Skipping unrealistic movement for track {track_id}: {distance:.2f} pixels")
            
            filtered_data.extend(valid_positions)
        
        return filtered_data


def create_advanced_tracker(max_track_gap: int = 10, 
                          iou_threshold: float = 0.3) -> AdvancedFootballTracker:
    """
    Factory function to create an advanced tracker instance.
    
    Args:
        max_track_gap: Maximum frames gap for track continuity
        iou_threshold: IoU threshold for track matching
        
    Returns:
        AdvancedFootballTracker instance
    """
    return AdvancedFootballTracker(max_track_gap, iou_threshold)