# Football Video Review Module

A comprehensive video review system for football matches with annotations, statistics, and interactive controls.

## Features

- **Video Playback**: Full video player with play, pause, stop, and seek controls
- **Annotations**: Player numbers, trajectories, ball tracking, and event markers
- **Statistics**: Real-time match statistics including players, passes, shots, and distances
- **Interactive Timeline**: Clickable timeline for frame navigation
- **Speed Control**: Adjustable playback speed (0.5x to 2x)
- **Web Interface**: Modern web-based interface with responsive design

## Installation

1. **Install dependencies**:
```bash
pip install -r requirements_video_review.txt
```

2. **Start the web interface**:
```bash
python main.py --web
```

3. **Access the interface**:
Open your browser and go to `http://localhost:5000`

## Usage

1. **Load a match**: Use the web interface to load a processed football match
2. **Play video**: Use the control buttons to play, pause, or stop the video
3. **Navigate**: Use the timeline or navigation buttons to jump to specific frames
4. **View statistics**: See real-time statistics about players, passes, and events
5. **Adjust speed**: Change playback speed using the speed selector

## Components

### VideoReviewModule
The core video review functionality with:
- Video playback and control
- Frame annotation with player numbers, trajectories, and events
- Statistics calculation and display
- Integration with existing analysis modules

### VideoReviewWebInterface
Web-based interface with:
- Flask web server
- Interactive video player
- Real-time statistics display
- Responsive design with Bootstrap

### Main Application
Entry point for both CLI and web interfaces.

## Configuration

The module integrates with the existing football analysis system configuration:
- Database path: `football_analysis.db` (configurable)
- Video processing settings
- Display preferences

## Testing

Run the test suite:
```bash
python test_video_review.py
```

## File Structure

```
video_review/
├── video_review.py          # Main video review module
├── web/
│   └── templates/
│       └── index.html      # Web interface template
├── main.py                 # Application entry point
├── requirements_video_review.txt  # Dependencies
└── test_video_review.py    # Test suite
```

## Integration

The video review module integrates with:
- `processor.py`: Video processing and detection
- `analyzer.py`: Statistical analysis
- `visualizer.py`: Visualization
- `models.py`: Database models

## Requirements

- Python 3.7+
- OpenCV
- NumPy
- Flask
- SQLAlchemy
- Matplotlib
- Seaborn
- Tesseract OCR (optional for jersey number recognition)

## License

This project is licensed under the MIT License.