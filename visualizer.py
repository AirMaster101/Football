"""
Visualization module for Football Analysis System
Provides visualization of player trajectories, heatmaps, and match events.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
from typing import List, Dict, Tuple, Optional
import os
import json

from models import DatabaseManager, TrackingData, Event
from analyzer import FootballAnalyzer
from config import get_config


class MatchVisualizer:
    """
    Visualizes football match data including player trajectories, heatmaps, and events.
    """
    
    def __init__(self, match_id: int, db_path: str = "football_analysis.db"):
        """
        Initialize the match visualizer.
        
        Args:
            match_id: Database match ID
            db_path: Path to SQLite database file
        """
        self.match_id = match_id
        self.db_manager = DatabaseManager(db_path)
        self.analyzer = FootballAnalyzer(db_path)
        self.config = get_config()
        
        # Field dimensions in meters
        self.field_width = self.config.FIELD_WIDTH_METERS
        self.field_height = self.config.FIELD_HEIGHT_METERS
        
        # Team colors for visualization
        # Team colors for visualization (BGR format for OpenCV)
        self.team_colors = {
            0: (0, 0, 255),    # Red for team 1 (in BGR)
            1: (255, 0, 0),    # Blue for team 2 (in BGR, for "Turquoise" team)
            None: (128, 128, 128)  # Gray for unknown
        }
        
    def draw_field(self, ax=None, real_coordinates=True):
        """
        Draw a football field on the given axis.
        
        Args:
            ax: Matplotlib axis (creates new if None)
            real_coordinates: If True, uses real-world coordinates in meters
            
        Returns:
            Matplotlib axis with field drawn
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(12, 8))
        
        if real_coordinates:
            # Real-world coordinates in meters
            field_width = self.field_width
            field_height = self.field_height
            xlabel = "Distance (meters)"
            ylabel = "Distance (meters)"
        else:
            # Pixel coordinates (normalized to 0-1)
            field_width = 1.0
            field_height = 1.0
            xlabel = "Normalized X"
            ylabel = "Normalized Y"
        
        # Set axis limits
        ax.set_xlim(0, field_width)
        ax.set_ylim(0, field_height)
        ax.set_aspect('equal')
        
        # Draw field outline
        field_rect = patches.Rectangle((0, 0), field_width, field_height, 
                                  linewidth=2, edgecolor='black', facecolor='green')
        ax.add_patch(field_rect)
        
        # Draw center line
        ax.axvline(x=field_width/2, color='white', linewidth=2)
        
        # Draw center circle
        center_circle = patches.Circle((field_width/2, field_height/2), 9.15, 
                                  linewidth=2, edgecolor='white', facecolor='none')
        ax.add_patch(center_circle)
        
        # Draw penalty areas
        penalty_width = 16.5
        penalty_height = 40.3
        penalty_depth = 11.0
        
        # Left penalty area
        left_penalty = patches.Rectangle((0, (field_height - penalty_height)/2), 
                                   penalty_depth, penalty_height,
                                   linewidth=2, edgecolor='white', facecolor='none')
        ax.add_patch(left_penalty)
        
        # Right penalty area
        right_penalty = patches.Rectangle((field_width - penalty_depth, (field_height - penalty_height)/2), 
                                    penalty_depth, penalty_height,
                                    linewidth=2, edgecolor='white', facecolor='none')
        ax.add_patch(right_penalty)
        
        # Draw goals
        goal_width = 7.32
        goal_depth = 2.44
        
        # Left goal
        left_goal = patches.Rectangle((-goal_depth, (field_height - goal_width)/2), 
                                 goal_depth, goal_width,
                                 linewidth=2, edgecolor='black', facecolor='white')
        ax.add_patch(left_goal)
        
        # Right goal
        right_goal = patches.Rectangle((field_width, (field_height - goal_width)/2), 
                                  goal_depth, goal_width,
                                  linewidth=2, edgecolor='black', facecolor='white')
        ax.add_patch(right_goal)
        
        # Labels
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(f'Football Field - Match {self.match_id}')
        
        return ax
    
    def plot_player_trajectory(self, track_id: int, output_path: Optional[str] = None):
        """
        Plot the trajectory of a specific player.
        
        Args:
            track_id: Player track ID
            output_path: Path to save the plot (optional)
        """
        # Get player tracking data
        with self.db_manager as session:
            tracking_data = session.query(TrackingData).filter(
                TrackingData.match_id == self.match_id,
                TrackingData.track_id == track_id,
                TrackingData.real_x.isnot(None),
                TrackingData.real_y.isnot(None)
            ).order_by(TrackingData.frame_number).all()
        
        if not tracking_data:
            print(f"No tracking data found for player {track_id}")
            return
        
        # Extract coordinates
        x_coords = [track.real_x for track in tracking_data]
        y_coords = [track.real_y for track in tracking_data]
        
        # Get player info
        player_info = tracking_data[0]
        team_id = player_info.team_id
        jersey_number = player_info.jersey_number
        
        # Create plot
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Draw field
        self.draw_field(ax, real_coordinates=True)
        
        # Plot trajectory
        color = self.team_colors.get(team_id, (128, 128, 128))
        ax.plot(x_coords, y_coords, color=color, linewidth=2, alpha=0.7)
        
        # Mark start and end points
        ax.plot(x_coords[0], y_coords[0], 'go', markersize=10, label='Start')
        ax.plot(x_coords[-1], y_coords[-1], 'ro', markersize=10, label='End')
        
        # Add player info
        title = f'Player Trajectory - Track {track_id}'
        if jersey_number:
            title += f' (#{jersey_number})'
        if team_id is not None:
            title += f' - Team {team_id + 1}'
        ax.set_title(title)
        
        ax.legend()
        plt.tight_layout()
        
        # Save or show
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"Trajectory plot saved to {output_path}")
        else:
            plt.show()
        
        plt.close()
    
    def plot_player_heatmap(self, track_id: int, grid_size: Tuple[int, int] = (20, 20),
                          output_path: Optional[str] = None):
        """
        Plot a heatmap of player positions.
        
        Args:
            track_id: Player track ID
            grid_size: Size of the heatmap grid
            output_path: Path to save the plot (optional)
        """
        # Calculate heatmap
        heatmap = self.analyzer.calculate_player_heatmap(self.match_id, track_id, grid_size)
        
        if np.sum(heatmap) == 0:
            print(f"No position data found for player {track_id}")
            return
        
        # Get player info
        with self.db_manager as session:
            player = session.query(TrackingData).filter(
                TrackingData.match_id == self.match_id,
                TrackingData.track_id == track_id
            ).first()
        
        if not player:
            print(f"Player {track_id} not found")
            return
        
        team_id = player.team_id
        jersey_number = player.jersey_number
        
        # Create plot
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Draw field
        self.draw_field(ax, real_coordinates=True)
        
        # Create custom colormap
        colors = ['white', 'yellow', 'orange', 'red']
        n_bins = 100
        cmap = LinearSegmentedColormap.from_list('heatmap', colors, N=n_bins)
        
        # Plot heatmap
        im = ax.imshow(heatmap.T, origin='lower', extent=[0, self.field_width, 0, self.field_height],
                      cmap=cmap, alpha=0.7, interpolation='gaussian')
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Time Spent (relative)')
        
        # Add player info
        title = f'Player Heatmap - Track {track_id}'
        if jersey_number:
            title += f' (#{jersey_number})'
        if team_id is not None:
            title += f' - Team {team_id + 1}'
        ax.set_title(title)
        
        plt.tight_layout()
        
        # Save or show
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"Heatmap plot saved to {output_path}")
        else:
            plt.show()
        
        plt.close()
    
    def plot_match_events(self, output_path: Optional[str] = None):
        """
        Plot all events (passes, shots) on the field.
        
        Args:
            output_path: Path to save the plot (optional)
        """
        # Get events from database
        with self.db_manager as session:
            events = session.query(Event).filter(
                Event.match_id == self.match_id
            ).all()
        
        if not events:
            print("No events found for this match")
            return
        
        # Create plot
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Draw field
        self.draw_field(ax, real_coordinates=True)
        
        # Group events by type
        passes = [e for e in events if e.event_type == 'PASS']
        shots = [e for e in events if e.event_type == 'SHOT']
        
        # Plot passes
        if passes:
            pass_x = []
            pass_y = []
            for event in passes:
                if event.description:
                    try:
                        desc = json.loads(event.description)
                        ball_pos = desc.get('ball_position', [])
                        if len(ball_pos) >= 2:
                            pass_x.append(ball_pos[0])
                            pass_y.append(ball_pos[1])
                    except:
                        continue
            
            if pass_x:
                ax.scatter(pass_x, pass_y, color='blue', marker='o', s=50, alpha=0.7, label='Passes')
        
        # Plot shots
        if shots:
            shot_x = []
            shot_y = []
            for event in shots:
                if event.description:
                    try:
                        desc = json.loads(event.description)
                        ball_pos = desc.get('ball_position', [])
                        if len(ball_pos) >= 2:
                            shot_x.append(ball_pos[0])
                            shot_y.append(ball_pos[1])
                    except:
                        continue
            
            if shot_x:
                ax.scatter(shot_x, shot_y, color='red', marker='^', s=100, alpha=0.7, label='Shots')
        
        ax.legend()
        ax.set_title(f'Match Events - Match {self.match_id}')
        plt.tight_layout()
        
        # Save or show
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"Events plot saved to {output_path}")
        else:
            plt.show()
        
        plt.close()
    
    def create_video_visualization(self, video_path: str, output_path: str,
                               show_trajectories: bool = True,
                               show_heatmaps: bool = False,
                               show_events: bool = True):
        """
        Create an annotated video with visualizations.
        
        Args:
            video_path: Path to original video file
            output_path: Path to save annotated video
            show_trajectories: Whether to show player trajectories
            show_heatmaps: Whether to show player heatmaps
            show_events: Whether to show match events
        """
        # Get tracking data
        with self.db_manager as session:
            tracking_data = session.query(TrackingData).filter(
                TrackingData.match_id == self.match_id
            ).order_by(TrackingData.frame_number).all()
        
        # Get events
        with self.db_manager as session:
            events = session.query(Event).filter(
                Event.match_id == self.match_id
            ).all()
        
        # Group tracking data by frame
        tracking_by_frame = {}
        for track in tracking_data:
            frame_num = track.frame_number
            if frame_num not in tracking_by_frame:
                tracking_by_frame[frame_num] = []
            tracking_by_frame[frame_num].append(track)
        
        # Open video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Could not open video: {video_path}")
            return
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Player trajectories history
        trajectory_history = {}
        
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Get tracking data for current frame
            frame_tracks = tracking_by_frame.get(frame_count, [])
            
            # Draw players
            for track in frame_tracks:
                if track.pixel_x is not None and track.pixel_y is not None:
                    x, y = int(track.pixel_x), int(track.pixel_y)
                    team_id = track.team_id
                    
                    # Get color for team
                    color = self.team_colors.get(team_id, (128, 128, 128))
                    
                    # Draw player circle
                    cv2.circle(frame, (x, y), 8, color, -1)
                    
                    # Draw jersey number if available
                    if track.jersey_number:
                        cv2.putText(frame, str(track.jersey_number),
                                   (x - 10, y - 15), cv2.FONT_HERSHEY_SIMPLEX,
                                   0.6, (255, 255, 255), 2)
                    
                    # Update trajectory history
                    if show_trajectories:
                        if track.track_id not in trajectory_history:
                            trajectory_history[track.track_id] = []
                        trajectory_history[track.track_id].append((x, y))
                        
                        # Keep only last 30 positions
                        if len(trajectory_history[track.track_id]) > 30:
                            trajectory_history[track.track_id].pop(0)
                        
                        # Draw trajectory
                        if len(trajectory_history[track.track_id]) > 1:
                            points = trajectory_history[track.track_id]
                            for i in range(len(points) - 1):
                                alpha = i / len(points)  # Fade older points
                                cv2.line(frame, points[i], points[i + 1], 
                                        tuple(int(c * alpha) for c in color), 2)
            
            # Draw events
            if show_events:
                for event in events:
                    if abs(event.start_frame - frame_count) < fps:  # Show event for 1 second
                        if event.description:
                            try:
                                desc = json.loads(event.description)
                                ball_pos = desc.get('ball_position', [])
                                if len(ball_pos) >= 2 and track.real_x is not None and track.real_y is not None:
                                    # Convert real coordinates to pixel coordinates
                                    # This would require the inverse homography matrix
                                    # For now, skip event visualization in video
                                    pass
                            except:
                                continue
            
            # Add frame info
            cv2.putText(frame, f"Frame: {frame_count}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Write frame
            out.write(frame)
            
            frame_count += 1
        
        # Release resources
        cap.release()
        out.release()
        
        print(f"Annotated video saved to {output_path}")
    
    def generate_report_visualizations(self, output_dir: str):
        """
        Generate all visualization plots for a match report.
        
        Args:
            output_dir: Directory to save visualization files
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Get all players
        with self.db_manager as session:
            players = session.query(TrackingData.track_id).filter(
                TrackingData.match_id == self.match_id,
                TrackingData.track_id >= 0  # Players only
            ).distinct().all()
        
        player_ids = [p[0] for p in players]
        
        print(f"Generating visualizations for {len(player_ids)} players...")
        
        # Generate trajectory and heatmap for each player
        for track_id in player_ids:
            # Trajectory
            traj_path = os.path.join(output_dir, f"trajectory_{track_id}.png")
            self.plot_player_trajectory(track_id, traj_path)
            
            # Heatmap
            heatmap_path = os.path.join(output_dir, f"heatmap_{track_id}.png")
            self.plot_player_heatmap(track_id, output_path=heatmap_path)
        
        # Generate events plot
        events_path = os.path.join(output_dir, "match_events.png")
        self.plot_match_events(events_path)
        
        print(f"All visualizations saved to {output_dir}")


def create_visualization_report(match_id: int, output_dir: str, 
                           db_path: str = "football_analysis.db"):
    """
    Create a complete visualization report for a match.
    
    Args:
        match_id: Database match ID
        output_dir: Directory to save visualization files
        db_path: Path to SQLite database file
    """
    visualizer = MatchVisualizer(match_id, db_path)
    visualizer.generate_report_visualizations(output_dir)