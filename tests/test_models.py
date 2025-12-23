"""
Unit tests for models module
"""

import unittest
import tempfile
import os
from datetime import datetime

from models import DatabaseManager, Match, Detection, TrackingData, Event


class TestDatabaseManager(unittest.TestCase):
    """Test cases for DatabaseManager class"""
    
    def setUp(self):
        """Set up test database"""
        self.temp_db = tempfile.NamedTemporaryFile(suffix='.db', delete=False)
        self.db_path = self.temp_db.name
        self.db_manager = DatabaseManager(self.db_path)
        self.db_manager.create_tables()
    
    def tearDown(self):
        """Clean up test database"""
        self.temp_db.close()
        try:
            os.unlink(self.db_path)
        except PermissionError:
            # Handle Windows file permission issues
            pass
    
    def test_create_tables(self):
        """Test table creation"""
        # Tables should be created without errors
        with self.db_manager as session:
            # Try to query each table - should not raise exceptions
            session.query(Match).first()
            session.query(Detection).first()
            session.query(TrackingData).first()
            session.query(Event).first()
    
    def test_insert_match(self):
        """Test match insertion"""
        with self.db_manager as session:
            match = Match(video_path="test_video.mp4")
            session.add(match)
            session.flush()
            
            self.assertIsNotNone(match.id)
            self.assertEqual(match.video_path, "test_video.mp4")
            self.assertIsInstance(match.date, datetime)
    
    def test_insert_detection(self):
        """Test detection insertion"""
        with self.db_manager as session:
            # First create a match
            match = Match(video_path="test_video.mp4")
            session.add(match)
            session.flush()
            
            # Then create a detection
            detection = Detection(
                match_id=match.id,
                frame_number=100,
                object_type='player',
                bbox_raw="[10, 20, 30, 40]",
                confidence=0.85
            )
            session.add(detection)
            session.flush()
            
            self.assertIsNotNone(detection.id)
            self.assertEqual(detection.match_id, match.id)
            self.assertEqual(detection.frame_number, 100)
            self.assertEqual(detection.object_type, 'player')
    
    def test_insert_tracking_data(self):
        """Test tracking data insertion"""
        with self.db_manager as session:
            # First create a match
            match = Match(video_path="test_video.mp4")
            session.add(match)
            session.flush()
            
            # Then create tracking data
            tracking = TrackingData(
                match_id=match.id,
                frame_number=100,
                track_id=5,
                team_id=1,
                jersey_number=10,
                pixel_x=100.5,
                pixel_y=200.5,
                real_x=10.5,
                real_y=20.5
            )
            session.add(tracking)
            session.flush()
            
            self.assertIsNotNone(tracking.id)
            self.assertEqual(tracking.match_id, match.id)
            self.assertEqual(tracking.track_id, 5)
            self.assertEqual(tracking.team_id, 1)
            self.assertEqual(tracking.jersey_number, 10)
    
    def test_insert_event(self):
        """Test event insertion"""
        with self.db_manager as session:
            # First create a match
            match = Match(video_path="test_video.mp4")
            session.add(match)
            session.flush()
            
            # Then create an event
            event = Event(
                match_id=match.id,
                event_type='PASS',
                start_frame=100,
                end_frame=105,
                player_id=5,
                description='Test pass event'
            )
            session.add(event)
            session.flush()
            
            self.assertIsNotNone(event.id)
            self.assertEqual(event.match_id, match.id)
            self.assertEqual(event.event_type, 'PASS')
            self.assertEqual(event.start_frame, 100)


class TestMatchModel(unittest.TestCase):
    """Test cases for Match model"""
    
    def test_calibration_matrix_methods(self):
        """Test calibration matrix storage and retrieval"""
        import numpy as np
        
        match = Match(video_path="test_video.mp4")
        
        # Test setting and getting calibration matrix
        test_matrix = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        match.set_calibration_matrix(test_matrix)
        
        retrieved_matrix = match.get_calibration_matrix()
        
        self.assertIsNotNone(retrieved_matrix)
        self.assertEqual(len(retrieved_matrix), 3)
        self.assertEqual(len(retrieved_matrix[0]), 3)
        self.assertEqual(retrieved_matrix[0][0], 1.0)
        self.assertEqual(retrieved_matrix[1][1], 1.0)
        self.assertEqual(retrieved_matrix[2][2], 1.0)


class TestDetectionModel(unittest.TestCase):
    """Test cases for Detection model"""
    
    def test_bbox_methods(self):
        """Test bbox storage and retrieval"""
        detection = Detection(
            match_id=1,
            frame_number=100,
            object_type='player',
            bbox_raw="[10, 20, 30, 40]",
            confidence=0.85
        )
        
        # Test setting and getting bbox
        test_bbox = [10, 20, 30, 40]
        detection.set_bbox(test_bbox)
        
        retrieved_bbox = detection.get_bbox()
        
        self.assertIsNotNone(retrieved_bbox)
        self.assertEqual(len(retrieved_bbox), 4)
        self.assertEqual(retrieved_bbox[0], 10)
        self.assertEqual(retrieved_bbox[1], 20)
        self.assertEqual(retrieved_bbox[2], 30)
        self.assertEqual(retrieved_bbox[3], 40)


if __name__ == '__main__':
    unittest.main()