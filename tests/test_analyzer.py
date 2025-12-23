"""
Unit tests for analyzer module
"""

import unittest
import tempfile
import os
import numpy as np
import pandas as pd

from models import DatabaseManager, Match, TrackingData, Event
from analyzer import FootballAnalyzer


class TestFootballAnalyzer(unittest.TestCase):
    """Test cases for FootballAnalyzer class"""
    
    def setUp(self):
        """Set up test database and sample data"""
        self.temp_db = tempfile.NamedTemporaryFile(suffix='.db', delete=False)
        self.db_path = self.temp_db.name
        self.db_manager = DatabaseManager(self.db_path)
        self.db_manager.create_tables()
        
        # Create test match
        with self.db_manager as session:
            self.match = Match(video_path="test_video.mp4")
            session.add(self.match)
            session.flush()
            self.match_id = self.match.id
        
        # Create sample tracking data
        self.create_sample_tracking_data()
        
        self.analyzer = FootballAnalyzer(self.db_path)
    
    def tearDown(self):
        """Clean up test database"""
        self.temp_db.close()
        try:
            os.unlink(self.db_path)
        except PermissionError:
            # Handle Windows file permission issues
            pass
    
    def create_sample_tracking_data(self):
        """Create sample tracking data for testing"""
        with self.db_manager as session:
            # Player 1 track (moving in a straight line)
            for frame in range(100, 110):
                tracking = TrackingData(
                    match_id=self.match_id,
                    frame_number=frame,
                    track_id=1,
                    team_id=0,
                    jersey_number=10,
                    pixel_x=100 + (frame - 100) * 2,
                    pixel_y=200,
                    real_x=10 + (frame - 100) * 0.2,
                    real_y=20
                )
                session.add(tracking)
            
            # Player 2 track (moving diagonally)
            for frame in range(100, 110):
                tracking = TrackingData(
                    match_id=self.match_id,
                    frame_number=frame,
                    track_id=2,
                    team_id=1,
                    jersey_number=20,
                    pixel_x=300 + (frame - 100),
                    pixel_y=400 + (frame - 100),
                    real_x=30 + (frame - 100) * 0.1,
                    real_y=40 + (frame - 100) * 0.1
                )
                session.add(tracking)
            
            session.commit()
    
    def test_calculate_total_distance(self):
        """Test total distance calculation"""
        distances = self.analyzer.calculate_total_distance(self.match_id)
        
        self.assertIn(1, distances)
        self.assertIn(2, distances)
        
        # Player 1 should have moved 2 meters (10 frames * 0.2m/frame)
        # Allow for floating point precision
        self.assertAlmostEqual(distances[1], 2.0, places=0)
        
        # Player 2 should have moved sqrt(1^2 + 1^2) * 10 frames
        expected_distance_2 = np.sqrt(0.1**2 + 0.1**2) * 10
        self.assertAlmostEqual(distances[2], expected_distance_2, places=0)
    
    def test_calculate_player_heatmap(self):
        """Test player heatmap calculation"""
        heatmap = self.analyzer.calculate_player_heatmap(self.match_id, 1, (5, 5))
        
        self.assertIsInstance(heatmap, np.ndarray)
        self.assertEqual(heatmap.shape, (5, 5))
        
        # Should have some non-zero values
        self.assertGreater(np.sum(heatmap), 0)
    
    def test_generate_match_report(self):
        """Test match report generation"""
        report = self.analyzer.generate_match_report(self.match_id)
        
        self.assertIn('match_id', report)
        self.assertIn('video_path', report)
        self.assertIn('player_statistics', report)
        self.assertIn('events', report)
        self.assertIn('summary', report)
        
        self.assertEqual(report['match_id'], self.match_id)
        self.assertEqual(report['video_path'], "test_video.mp4")
        
        # Check player statistics
        player_stats = report['player_statistics']
        self.assertEqual(len(player_stats), 2)
        
        # Check that both players are included
        track_ids = [p['track_id'] for p in player_stats]
        self.assertIn(1, track_ids)
        self.assertIn(2, track_ids)
        
        # Check summary
        summary = report['summary']
        self.assertIn('total_players', summary)
        self.assertIn('total_passes', summary)
        self.assertIn('total_shots', summary)
        self.assertIn('total_distance_covered', summary)
        
        self.assertEqual(summary['total_players'], 2)
        self.assertGreater(summary['total_distance_covered'], 0)


class TestEventDetection(unittest.TestCase):
    """Test cases for event detection methods"""
    
    def setUp(self):
        """Set up test database with ball tracking data"""
        self.temp_db = tempfile.NamedTemporaryFile(suffix='.db', delete=False)
        self.db_path = self.temp_db.name
        self.db_manager = DatabaseManager(self.db_path)
        self.db_manager.create_tables()
        
        # Create test match
        with self.db_manager as session:
            self.match = Match(video_path="test_video.mp4")
            session.add(self.match)
            session.flush()
            self.match_id = self.match.id
        
        self.analyzer = FootballAnalyzer(self.db_path)
    
    def tearDown(self):
        """Clean up test database"""
        self.temp_db.close()
        try:
            os.unlink(self.db_path)
        except PermissionError:
            # Handle Windows file permission issues
            pass
    
    def create_ball_tracking_data(self):
        """Create sample ball tracking data for testing"""
        with self.db_manager as session:
            # Ball track (using negative track_id)
            for frame in range(100, 110):
                tracking = TrackingData(
                    match_id=self.match_id,
                    frame_number=frame,
                    track_id=-1,  # Negative ID for ball
                    team_id=None,
                    jersey_number=None,
                    pixel_x=200 + (frame - 100) * 3,
                    pixel_y=300,
                    real_x=20 + (frame - 100) * 0.3,
                    real_y=30
                )
                session.add(tracking)
            
            session.commit()
    
    def test_detect_shots(self):
        """Test shot detection"""
        self.create_ball_tracking_data()
        
        shots = self.analyzer.detect_shots(self.match_id, speed_threshold=1.0)
        
        self.assertIsInstance(shots, list)
        # With our test data, the ball is moving at 0.3m/frame
        # At 25 FPS, this is 7.5 m/s, which should trigger shot detection
        self.assertGreater(len(shots), 0)
        
        # Check shot structure
        for shot in shots:
            self.assertIn('event_type', shot)
            self.assertIn('frame_number', shot)
            self.assertIn('ball_position', shot)
            self.assertEqual(shot['event_type'], 'SHOT')


if __name__ == '__main__':
    unittest.main()