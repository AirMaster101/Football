"""
Test script for the Football Video Review module
"""

import sys
import os
import unittest
from unittest.mock import Mock, patch
import cv2
import numpy as np

# Add the current directory to the path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from video_review import VideoReviewModule, VideoReviewWebInterface


class TestVideoReviewModule(unittest.TestCase):
    """Test cases for the VideoReviewModule class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.db_path = "test_football_analysis.db"
        self.review_module = VideoReviewModule(self.db_path)
    
    def test_initialization(self):
        """Test module initialization."""
        self.assertIsNotNone(self.review_module.db_manager)
        self.assertIsNotNone(self.review_module.analyzer)
        self.assertIsNone(self.review_module.visualizer)
        self.assertFalse(self.review_module.playing)
        self.assertEqual(self.review_module.playback_speed, 1.0)
    
    @patch('cv2.VideoCapture')
    def test_load_match(self, mock_capture):
        """Test loading a match."""
        # Create mock match data
        mock_match = Mock()
        mock_match.id = 1
        mock_match.video_path = "test_video.mp4"
        
        # Mock database session
        mock_session = Mock()
        mock_session.query.return_value.first.return_value = mock_match
        
        with patch('models.DatabaseManager') as mock_db:
            mock_db.return_value.__enter__.return_value = mock_session
            
            # Mock video capture
            mock_capture.return_value.isOpened.return_value = True
            mock_capture.return_value.get.return_value = 30  # FPS
            mock_capture.return_value.get.return_value = 900  # Total frames
            
            # Mock tracking data
            mock_tracking_data = [
                Mock(frame_number=0, pixel_x=100, pixel_y=100, team_id=0, jersey_number=10),
                Mock(frame_number=1, pixel_x=105, pixel_y=102, team_id=1, jersey_number=7)
            ]
            
            mock_session.query.return_value.filter.return_value.order_by.return_value.all.return_value = mock_tracking_data
            
            # Mock events
            mock_events = [
                Mock(start_frame=10, description='{"ball_position": [50, 50]}'),
                Mock(start_frame=20, description='{"ball_position": [60, 55]}')
            ]
            mock_session.query.return_value.filter.return_value.order_by.return_value.all.return_value = mock_events
            
            # Mock statistics
            mock_session.query.return_value.first.return_value = mock_match
            
            # Test loading match
            self.review_module.load_match(1)
            
            # Verify
            self.assertEqual(self.review_module.current_match.id, 1)
            self.assertEqual(self.review_module.video_path, "test_video.mp4")
            self.assertEqual(self.review_module.fps, 30)
            self.assertEqual(self.review_module.total_frames, 900)
            self.assertIn(0, self.review_module.tracking_data)
            self.assertIn(1, self.review_module.tracking_data)
            self.assertIn(10, self.review_module.events)
            self.assertIn(20, self.review_module.events)
    
    @patch('cv2.VideoCapture')
    def test_get_frame(self, mock_capture):
        """Test getting a frame."""
        # Setup mock
        mock_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        mock_capture.return_value.read.return_value = (True, mock_frame)
        
        # Load match first
        self.review_module.load_match(1)
        
        # Test getting frame
        frame = self.review_module.get_frame(0)
        self.assertIsNotNone(frame)
        self.assertEqual(frame.shape, mock_frame.shape)
    
    def test_match_statistics(self):
        """Test getting match statistics."""
        # Mock statistics data
        mock_stats = {
            'total_players': 22,
            'total_passes': 150,
            'total_shots': 12,
            'total_distance_covered': 12500.5,
            'player_statistics': [
                {'track_id': 1, 'jersey_number': 10, 'total_distance': 8500.2},
                {'track_id': 2, 'jersey_number': 7, 'total_distance': 4200.8}
            ],
            'events': {
                'passes': [{'event_type': 'PASS', 'frame_number': 10}],
                'shots': [{'event_type': 'SHOT', 'frame_number': 25}]
            }
        }
        
        with patch.object(self.review_module.analyzer, 'generate_match_report', return_value=mock_stats):
            stats = self.review_module.get_match_statistics()
            self.assertEqual(stats['total_players'], 22)
            self.assertEqual(stats['total_passes'], 150)
            self.assertEqual(len(stats['player_statistics']), 2)
            self.assertEqual(len(stats['events']['passes']), 1)
    
    def test_control_methods(self):
        """Test control methods."""
        # Test playback speed setting
        self.review_module.set_playback_speed(2.0)
        self.assertEqual(self.review_module.playback_speed, 2.0)
        
        # Test seeking
        self.review_module.seek(100)
        self.assertEqual(self.review_module.current_frame, 100)
    
    def test_close(self):
        """Test closing the module."""
        with patch.object(self.review_module, 'cap', Mock()) as mock_cap:
            self.review_module.close()
            mock_cap.release.assert_called_once()
            self.assertFalse(self.review_module.playing)


class TestVideoReviewWebInterface(unittest.TestCase):
    """Test cases for the VideoReviewWebInterface class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.db_path = "test_football_analysis.db"
        self.web_interface = VideoReviewWebInterface(self.db_path)
    
    def test_initialization(self):
        """Test web interface initialization."""
        self.assertIsNotNone(self.web_interface.review_module)
        self.assertIsNone(self.web_interface.app)
        self.assertIsNone(self.web_interface.current_match_id)
    
    @patch('video_review.VideoReviewWebInterface.start')
    def test_start_interface(self, mock_start):
        """Test starting the web interface."""
        self.web_interface.start(host="localhost", port=5000)
        mock_start.assert_called_once_with(host="localhost", port=5000)
    
    def test_close_interface(self):
        """Test closing the web interface."""
        with patch.object(self.web_interface.review_module, 'close') as mock_close:
            self.web_interface.close()
            mock_close.assert_called_once()


if __name__ == '__main__':
    unittest.main()