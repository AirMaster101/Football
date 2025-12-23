"""
Statistical analyzer for Football Analysis System
Queries the SQLite database to calculate player statistics and match events.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from sqlalchemy.orm import Session
from sqlalchemy import func, and_, or_
import json

from models import (
    DatabaseManager, Match, TrackingData, Event, Detection
)


class FootballAnalyzer:
    """
    Analyzes tracking data to calculate player statistics and detect events.
    """
    
    def __init__(self, db_path: str = "football_analysis.db"):
        """
        Initialize the analyzer with database connection.
        
        Args:
            db_path: Path to SQLite database file
        """
        self.db_manager = DatabaseManager(db_path)
    
    def calculate_total_distance(self, match_id: int) -> Dict[int, float]:
        """
        Calculate total distance run by each player in meters.
        
        Args:
            match_id: Database match ID
            
        Returns:
            Dictionary mapping track_id to total distance in meters
        """
        # Query tracking data ordered by frame number
        with self.db_manager as session:
            query = session.query(
                TrackingData.track_id,
                TrackingData.frame_number,
                TrackingData.real_x,
                TrackingData.real_y
            ).filter(
                and_(
                    TrackingData.match_id == match_id,
                    TrackingData.real_x.isnot(None),
                    TrackingData.real_y.isnot(None)
                )
            ).order_by(TrackingData.track_id, TrackingData.frame_number)
            
            # Load data into pandas DataFrame for efficient processing
            df = pd.read_sql(query.statement, session.bind)
        
        if df.empty:
            return {}
        
        # Calculate distance between consecutive frames for each player
        df['prev_x'] = df.groupby('track_id')['real_x'].shift(1)
        df['prev_y'] = df.groupby('track_id')['real_y'].shift(1)
        
        # Calculate distance in meters
        df['distance'] = np.sqrt(
            (df['real_x'] - df['prev_x'])**2 + 
            (df['real_y'] - df['prev_y'])**2
        )
        
        # Fill NaN values (first frame of each track)
        df['distance'] = df['distance'].fillna(0)
        
        # Sum distance by track_id
        total_distances = df.groupby('track_id')['distance'].sum().to_dict()
        
        return total_distances
    
    def detect_passes(self, match_id: int, max_distance: float = 2.0) -> List[Dict]:
        """
        Detect pass events by analyzing ball possession changes between players.
        
        Args:
            match_id: Database match ID
            max_distance: Maximum distance for ball possession (meters)
            
        Returns:
            List of pass events with details
        """
        # Get ball and player tracking data
        with self.db_manager as session:
            # Get ball tracking data
            ball_query = session.query(
                TrackingData.frame_number,
                TrackingData.real_x.label('ball_x'),
                TrackingData.real_y.label('ball_y')
            ).filter(
                and_(
                    TrackingData.match_id == match_id,
                    TrackingData.real_x.isnot(None),
                    TrackingData.real_y.isnot(None),
                    TrackingData.track_id.in_(
                        session.query(TrackingData.track_id).filter(
                            and_(
                                TrackingData.match_id == match_id,
                                TrackingData.track_id < 0  # Assuming ball has negative track_id
                            )
                        )
                    )
                )
            ).order_by(TrackingData.frame_number)
            
            # Get player tracking data
            player_query = session.query(
                TrackingData.frame_number,
                TrackingData.track_id,
                TrackingData.real_x,
                TrackingData.real_y
            ).filter(
                and_(
                    TrackingData.match_id == match_id,
                    TrackingData.real_x.isnot(None),
                    TrackingData.real_y.isnot(None),
                    TrackingData.track_id >= 0  # Assuming players have non-negative track_id
                )
            ).order_by(TrackingData.frame_number)
            
            ball_df = pd.read_sql(ball_query.statement, session.bind)
            player_df = pd.read_sql(player_query.statement, session.bind)
        
        if ball_df.empty or player_df.empty:
            return []
        
        # Find closest player to ball for each frame
        passes = []
        previous_possession = None
        
        # Process each frame
        for _, ball_row in ball_df.iterrows():
            frame_num = ball_row['frame_number']
            ball_x, ball_y = ball_row['ball_x'], ball_row['ball_y']
            
            # Get players in this frame
            frame_players = player_df[player_df['frame_number'] == frame_num]
            
            if frame_players.empty:
                continue
            
            # Calculate distances from ball to each player
            frame_players['distance'] = np.sqrt(
                (frame_players['real_x'] - ball_x)**2 + 
                (frame_players['real_y'] - ball_y)**2
            )
            
            # Find closest player within max_distance
            closest_players = frame_players[frame_players['distance'] <= max_distance]
            
            if closest_players.empty:
                current_possession = None
            else:
                # Get the player with minimum distance
                closest_player = closest_players.loc[closest_players['distance'].idxmin()]
                current_possession = closest_player['track_id']
            
            # Detect pass (change in possession)
            if (previous_possession is not None and 
                current_possession is not None and 
                previous_possession != current_possession):
                
                passes.append({
                    'event_type': 'PASS',
                    'from_player': previous_possession,
                    'to_player': current_possession,
                    'frame_number': frame_num,
                    'ball_position': [ball_x, ball_y]
                })
            
            previous_possession = current_possession
        
        # Save passes to database
        self._save_events_to_db(match_id, passes)
        
        return passes
    
    def detect_shots(self, match_id: int, speed_threshold: float = 5.0) -> List[Dict]:
        """
        Detect shot events by analyzing ball velocity and direction.
        
        Args:
            match_id: Database match ID
            speed_threshold: Minimum ball speed to consider as shot (m/s)
            
        Returns:
            List of shot events with details
        """
        # Get ball tracking data
        with self.db_manager as session:
            ball_query = session.query(
                TrackingData.frame_number,
                TrackingData.real_x,
                TrackingData.real_y
            ).filter(
                and_(
                    TrackingData.match_id == match_id,
                    TrackingData.real_x.isnot(None),
                    TrackingData.real_y.isnot(None),
                    TrackingData.track_id < 0  # Assuming ball has negative track_id
                )
            ).order_by(TrackingData.frame_number)
            
            ball_df = pd.read_sql(ball_query.statement, session.bind)
        
        if ball_df.empty or len(ball_df) < 2:
            return []
        
        # Calculate ball velocity
        ball_df['prev_x'] = ball_df['real_x'].shift(1)
        ball_df['prev_y'] = ball_df['real_y'].shift(1)
        ball_df['prev_frame'] = ball_df['frame_number'].shift(1)
        
        # Calculate distance and time difference
        ball_df['distance'] = np.sqrt(
            (ball_df['real_x'] - ball_df['prev_x'])**2 + 
            (ball_df['real_y'] - ball_df['prev_y'])**2
        )
        
        # Assuming 25 FPS, calculate time difference in seconds
        ball_df['time_diff'] = (ball_df['frame_number'] - ball_df['prev_frame']) / 25.0
        
        # Calculate speed (m/s)
        ball_df['speed'] = ball_df['distance'] / ball_df['time_diff']
        
        # Find frames with high speed (potential shots)
        shot_frames = ball_df[ball_df['speed'] > speed_threshold]
        
        shots = []
        for _, shot_row in shot_frames.iterrows():
            shots.append({
                'event_type': 'SHOT',
                'frame_number': shot_row['frame_number'],
                'ball_position': [shot_row['real_x'], shot_row['real_y']],
                'speed': shot_row['speed']
            })
        
        # Save shots to database
        self._save_events_to_db(match_id, shots)
        
        return shots
    
    def detect_goals(self, match_id: int, goal_line_y: float = 34.0) -> List[Dict]:
        """
        Detect goal events by analyzing ball position relative to goal line.
        
        Args:
            match_id: Database match ID
            goal_line_y: Y-coordinate of goal line in meters
            
        Returns:
            List of goal events with details
        """
        # Get ball tracking data
        with self.db_manager as session:
            ball_query = session.query(
                TrackingData.frame_number,
                TrackingData.real_x,
                TrackingData.real_y
            ).filter(
                and_(
                    TrackingData.match_id == match_id,
                    TrackingData.real_x.isnot(None),
                    TrackingData.real_y.isnot(None),
                    TrackingData.track_id < 0  # Assuming ball has negative track_id
                )
            ).order_by(TrackingData.frame_number)
            
            ball_df = pd.read_sql(ball_query.statement, session.bind)
        
        if ball_df.empty or len(ball_df) < 2:
            return []
        
        # Detect goals by checking ball crossing goal line
        goals = []
        prev_y = None
        
        for _, ball_row in ball_df.iterrows():
            current_y = ball_row['real_y']
            
            # Check if ball crossed goal line
            if prev_y is not None:
                # Goal detected if ball moved from one side to the other
                if (prev_y < goal_line_y and current_y >= goal_line_y) or \
                   (prev_y > goal_line_y and current_y <= goal_line_y):
                    
                    # Determine which team scored
                    scoring_team = None
                    if current_y < goal_line_y:
                        scoring_team = 0  # Team 0 scored (bottom goal)
                    else:
                        scoring_team = 1  # Team 1 scored (top goal)
                    
                    goals.append({
                        'event_type': 'GOAL',
                        'frame_number': ball_row['frame_number'],
                        'ball_position': [ball_row['real_x'], ball_row['real_y']],
                        'scoring_team': scoring_team,
                        'description': f"Team {scoring_team + 1} goal"
                    })
            
            prev_y = current_y
        
        # Save goals to database
        self._save_events_to_db(match_id, goals)
        
        return goals
    
    def detect_fouls(self, match_id: int, proximity_threshold: float = 2.0) -> List[Dict]:
        """
        Detect potential foul events based on player proximity and sudden stops.
        
        Args:
            match_id: Database match ID
            proximity_threshold: Distance threshold for player proximity (meters)
            
        Returns:
            List of potential foul events
        """
        # Get player tracking data
        with self.db_manager as session:
            player_query = session.query(
                TrackingData.frame_number,
                TrackingData.track_id,
                TrackingData.real_x,
                TrackingData.real_y,
                TrackingData.team_id
            ).filter(
                and_(
                    TrackingData.match_id == match_id,
                    TrackingData.real_x.isnot(None),
                    TrackingData.real_y.isnot(None),
                    TrackingData.track_id >= 0  # Players only
                )
            ).order_by(TrackingData.frame_number)
            
            player_df = pd.read_sql(player_query.statement, session.bind)
        
        if player_df.empty:
            return []
        
        # Group by frame
        fouls = []
        
        for frame_num, frame_group in player_df.groupby('frame_number'):
            frame_players = frame_group.to_dict('records')
            
            # Check for player clusters (potential fouls)
            for i, player1 in enumerate(frame_players):
                for player2 in frame_players[i+1:]:
                    distance = np.sqrt(
                        (player1['real_x'] - player2['real_x'])**2 +
                        (player1['real_y'] - player2['real_y'])**2
                    )
                    
                    # Potential foul if players are too close
                    if distance < proximity_threshold:
                        fouls.append({
                            'event_type': 'FOUL',
                            'frame_number': frame_num,
                            'player1_id': player1['track_id'],
                            'player2_id': player2['track_id'],
                            'player1_team': player1['team_id'],
                            'player2_team': player2['team_id'],
                            'distance': distance,
                            'ball_position': [player1['real_x'], player1['real_y']],
                            'description': f"Close proximity ({distance:.2f}m) between players"
                        })
        
        # Save fouls to database
        self._save_events_to_db(match_id, fouls)
        
        return fouls
    
    def detect_card_events(self, match_id: int,
                        card_duration_threshold: int = 30) -> List[Dict]:
        """
        Detect card events (yellow/red) based on player tracking interruptions.
        
        Args:
            match_id: Database match ID
            card_duration_threshold: Frames a player must be absent to trigger card detection
            
        Returns:
            List of card events
        """
        # Get player tracking data
        with self.db_manager as session:
            player_query = session.query(
                TrackingData.frame_number,
                TrackingData.track_id,
                TrackingData.real_x,
                TrackingData.real_y,
                TrackingData.team_id
            ).filter(
                and_(
                    TrackingData.match_id == match_id,
                    TrackingData.real_x.isnot(None),
                    TrackingData.real_y.isnot(None),
                    TrackingData.track_id >= 0  # Players only
                )
            ).order_by(TrackingData.frame_number)
            
            player_df = pd.read_sql(player_query.statement, session.bind)
        
        if player_df.empty:
            return []
        
        # Track player appearances
        player_appearances = {}
        card_events = []
        
        for _, player_row in player_df.iterrows():
            track_id = player_row['track_id']
            frame_num = player_row['frame_number']
            
            if track_id not in player_appearances:
                player_appearances[track_id] = {'first_frame': frame_num, 'last_frame': frame_num}
            else:
                player_appearances[track_id]['last_frame'] = frame_num
                
                # Check for gap (potential card event)
                gap = frame_num - player_appearances[track_id]['last_frame']
                
                if gap > card_duration_threshold:
                    # Player was absent for significant time - potential card
                    card_events.append({
                        'event_type': 'CARD',
                        'frame_number': frame_num,
                        'player_id': track_id,
                        'team_id': player_row['team_id'],
                        'absence_duration': gap,
                        'ball_position': [player_row['real_x'], player_row['real_y']],
                        'description': f"Player absent for {gap} frames"
                    })
        
        # Save card events to database
        self._save_events_to_db(match_id, card_events)
        
        return card_events
    
    def calculate_player_heatmap(self, match_id: int, track_id: int, 
                               grid_size: Tuple[int, int] = (10, 10)) -> np.ndarray:
        """
        Calculate a heatmap of player positions on the field.
        
        Args:
            match_id: Database match ID
            track_id: Player track ID
            grid_size: Size of the heatmap grid (width, height)
            
        Returns:
            2D numpy array representing the heatmap
        """
        # Get player tracking data
        with self.db_manager as session:
            query = session.query(
                TrackingData.real_x,
                TrackingData.real_y
            ).filter(
                and_(
                    TrackingData.match_id == match_id,
                    TrackingData.track_id == track_id,
                    TrackingData.real_x.isnot(None),
                    TrackingData.real_y.isnot(None)
                )
            )
            
            df = pd.read_sql(query.statement, session.bind)
        
        if df.empty:
            return np.zeros(grid_size)
        
        # Create 2D histogram
        heatmap, xedges, yedges = np.histogram2d(
            df['real_x'], df['real_y'], bins=grid_size
        )
        
        return heatmap
    
    def generate_match_report(self, match_id: int) -> Dict[str, Any]:
        """
        Generate a comprehensive match report with all statistics.
        
        Args:
            match_id: Database match ID
            
        Returns:
            Dictionary containing match report
        """
        # Calculate player statistics
        total_distances = self.calculate_total_distance(match_id)
        
        # Detect events
        passes = self.detect_passes(match_id)
        shots = self.detect_shots(match_id)
        goals = self.detect_goals(match_id)
        fouls = self.detect_fouls(match_id)
        cards = self.detect_card_events(match_id)
        
        # Get match information
        with self.db_manager as session:
            match = session.query(Match).filter(Match.id == match_id).first()
            if not match:
                return {"error": f"Match with ID {match_id} not found"}
            
            # Store match data in local variables to avoid DetachedInstanceError
            video_path = match.video_path
            match_date = match.date
        
        # Get unique players
        with self.db_manager as session:
            players_query = session.query(
                TrackingData.track_id,
                TrackingData.team_id,
                TrackingData.jersey_number
            ).filter(
                and_(
                    TrackingData.match_id == match_id,
                    TrackingData.track_id >= 0  # Players only
                )
            ).distinct()
            
            players_df = pd.read_sql(players_query.statement, session.bind)
        
        # Compile player statistics
        player_stats = []
        for _, player_row in players_df.iterrows():
            track_id = player_row['track_id']
            stats = {
                'track_id': track_id,
                'team_id': player_row['team_id'],
                'jersey_number': player_row['jersey_number'],
                'total_distance': total_distances.get(track_id, 0.0)
            }
            player_stats.append(stats)
        
        # Compile report
        report = {
            'match_id': match_id,
            'video_path': video_path,
            'date': match_date.isoformat() if match_date else None,
            'player_statistics': player_stats,
            'events': {
                'passes': passes,
                'shots': shots
            },
            'summary': {
                'total_players': len(player_stats),
                'total_passes': len(passes),
                'total_shots': len(shots),
                'total_distance_covered': sum(total_distances.values())
            }
        }
        
        return report
    
    def _save_events_to_db(self, match_id: int, events: List[Dict]):
        """Save detected events to database"""
        if not events:
            return
            
        with self.db_manager as session:
            for event in events:
                db_event = Event(
                    match_id=match_id,
                    event_type=event['event_type'],
                    start_frame=event['frame_number'],
                    player_id=event.get('from_player') or event.get('player_id'),
                    description=json.dumps(event)
                )
                session.add(db_event)
            
            session.commit()
        
        print(f"Saved {len(events)} events to database")