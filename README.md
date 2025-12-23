
# Football Analysis MVP

A CPU-compatible football match analysis system that uses computer vision to track players and ball movements, analyze game events, and generate statistical reports.

## Features

- **Object Detection**: Uses YOLOv8 to detect players and ball in video frames
- **Player Tracking**: Tracks player movements across frames
- **Event Detection**: Identifies passes, shots, and other game events
- **Statistical Analysis**: Calculates player distances, heatmaps, and other metrics
- **CPU Optimized**: Designed to run efficiently on CPU-only machines
- **SQLite Storage**: Uses SQLite for efficient data storage and querying
- **Caching System**: Saves detection results to speed up development

## System Architecture

The system follows an ETL (Extract-Transform-Load) pattern:

1. **Extract**: Process video frames and detect objects using YOLO
2. **Transform**: Apply tracking algorithms and coordinate transformations
3. **Load**: Store processed data in SQLite database
4. **Analyze**: Query database to generate statistics and reports

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd football-analysis
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Create necessary directories:
```bash
mkdir cache
```

## Usage

### Command Line Interface

The system provides a command-line interface for processing videos and generating reports.

#### Process a Video

```bash
# Process a video in development mode (first 60 seconds)
python main.py process path/to/video.mp4

# Process full video in production mode
python main.py process path/to/video.mp4 --no-dev-mode

# Process with custom settings
python main.py process path/to/video.mp4 --max-seconds 120 --frame-skip 3

# Process and generate report
python main.py process path/to/video.mp4 --generate-report --output report.json

# Process with advanced tracking algorithm
python main.py process path/to/video.mp4 --advanced-tracker
```

#### Generate Reports

```bash
# Generate report for a specific match
python main.py report 1 --output match_report.json

# List all matches in database
python main.py list
```

#### Analyze Matches

```bash
# Analyze a specific match
python main.py analyze 1

# Analyze with heatmap generation
python main.py analyze 1 --heatmap
```

#### Field Calibration

```bash
# Calibrate field coordinates interactively
python main.py calibrate path/to/video.mp4

# Calibrate and save to file
python main.py calibrate path/to/video.mp4 --output calibration.json

# Calibrate and apply to existing match
python main.py calibrate path/to/video.mp4 --match-id 1

# Force recalibration even if cached data exists
python main.py calibrate path/to/video.mp4 --force
```

#### Visualization

```bash
# Generate player trajectory plot
python main.py visualize trajectory 1 5 --output trajectory.png

# Generate player heatmap
python main.py visualize heatmap 1 5 --grid-width 30 --grid-height 20 --output heatmap.png

# Generate match events plot
python main.py visualize events 1 --output events.png

# Generate complete visualization report
python main.py visualize report 1 visualizations/

# Create annotated video with visualizations
python main.py visualize video 1 path/to/video.mp4 annotated_video.mp4
```

#### Configuration

```bash
# Show current configuration
python main.py config

# Clear cache
python main.py clear-cache --all
python main.py clear-cache --video path/to/video.mp4
```

### Python API

You can also use the system programmatically:

```python
from processor import FootballProcessor
from analyzer import FootballAnalyzer
from field_calibration import FieldCalibrator
from config import update_config

# Update configuration
update_config({'DEV_MODE': True, 'MAX_VIDEO_SECONDS': 60})

# Process a video
processor = FootballProcessor(dev_mode=True)
match_id = processor.process_video("path/to/video.mp4")

# Calibrate field coordinates
calibrator = FieldCalibrator()
success = calibrator.select_calibration_points_interactive("path/to/video.mp4")
if success:
    homography = calibrator.get_homography_matrix()
    processor.apply_calibration(match_id, homography)

# Analyze the match
analyzer = FootballAnalyzer()
report = analyzer.generate_match_report(match_id)
print(f"Total passes: {report['summary']['total_passes']}")
```

## Configuration

The system can be configured using environment variables or the config.py file:

```python
# Environment variables
FOOTBALL_DEV_MODE=true
FOOTBALL_MAX_SECONDS=60
FOOTBALL_FRAME_SKIP=2
FOOTBALL_MODEL_DEV=yolov8n.pt
FOOTBALL_MODEL_PROD=yolov8s.pt
FOOTBALL_DB_PATH=football_analysis.db
FOOTBALL_CACHE_DIR=cache
```

## Testing

### Running Unit Tests

```bash
# Run all tests
python tests/run_tests.py

# Run specific test module
python -m unittest tests.test_models
python -m unittest tests.test_analyzer
```

The test suite includes:
- Database model tests (models.py)
- Analyzer functionality tests (analyzer.py)
- Integration tests for core workflows

### Test Coverage

The test suite covers:
- Database operations and model relationships
- Distance calculations and player statistics
- Event detection algorithms
- Data validation and error handling

## Development Mode

In development mode, the system applies several optimizations for CPU execution:

- Uses YOLOv8n (nano model) for faster processing
- Processes only the first 60 seconds of video (configurable)
- Skips frames to reduce processing time
- Caches detection results for faster iteration

## Database Schema

The system uses SQLite with the following tables:

- **matches**: Stores match information and video paths
- **detections**: Raw object detection results
- **tracking_data**: Processed tracking information with real-world coordinates
- **events**: Detected game events (passes, shots, goals)

## Output Format

The system generates JSON reports with the following structure:

```json
{
  "match_id": 1,
  "video_path": "match.mp4",
  "date": "2023-01-01T12:00:00",
  "player_statistics": [
    {
      "track_id": 1,
      "team_id": 1,
      "jersey_number": 10,
      "total_distance": 5234.5
    }
  ],
  "events": {
    "passes": [...],
    "shots": [...]
  },
  "summary": {
    "total_players": 22,
    "total_passes": 150,
    "total_shots": 12,
    "total_distance_covered": 45678.9
  }
}
```

## Performance Considerations

### CPU Optimization

The system is designed to run efficiently on CPU-only machines:

1. **Model Selection**: Uses YOLOv8n in development mode for faster processing
