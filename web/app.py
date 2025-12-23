"""
Web interface for Football Analysis System
Provides a simple Flask web application for viewing analysis results.
"""

from flask import Flask, render_template, jsonify, request, send_from_directory
import os
import json
from typing import Dict, List, Any

from models import DatabaseManager, Match
from analyzer import FootballAnalyzer
from visualizer import MatchVisualizer


app = Flask(__name__)


@app.route('/')
def index():
    """Home page with list of matches"""
    db_manager = DatabaseManager()
    
    with db_manager as session:
        matches = session.query(Match).all()
    
    return render_template('index.html', matches=matches)


@app.route('/match/<int:match_id>')
def match_detail(match_id: int):
    """Match detail page with statistics and visualizations"""
    analyzer = FootballAnalyzer()
    
    # Get match report
    report = analyzer.generate_match_report(match_id)
    
    if 'error' in report:
        return render_template('error.html', error=report['error'])
    
    # Get visualizations
    visualizer = MatchVisualizer(match_id)
    
    return render_template('match_detail.html', 
                      match=report, 
                      visualizer=visualizer)


@app.route('/api/matches')
def api_matches():
    """API endpoint for matches list"""
    db_manager = DatabaseManager()
    
    with db_manager as session:
        matches = session.query(Match).all()
    
    matches_data = []
    for match in matches:
        matches_data.append({
            'id': match.id,
            'video_path': match.video_path,
            'date': match.date.isoformat() if match.date else None
        })
    
    return jsonify({'matches': matches_data})


@app.route('/api/match/<int:match_id>/report')
def api_match_report(match_id: int):
    """API endpoint for match report"""
    analyzer = FootballAnalyzer()
    report = analyzer.generate_match_report(match_id)
    
    return jsonify(report)


@app.route('/api/match/<int:match_id>/trajectory/<int:track_id>')
def api_player_trajectory(match_id: int, track_id: int):
    """API endpoint for player trajectory visualization"""
    visualizer = MatchVisualizer(match_id)
    
    # Generate trajectory plot
    import tempfile
    import base64
    
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp_file:
        visualizer.plot_player_trajectory(track_id, tmp_file.name)
        
        # Read the generated image and convert to base64
        with open(tmp_file.name, 'rb') as img_file:
            img_data = base64.b64encode(img_file.read()).decode('utf-8')
        
        return jsonify({
            'image': f"data:image/png;base64,{img_data}",
            'track_id': track_id
        })


@app.route('/api/match/<int:match_id>/heatmap/<int:track_id>')
def api_player_heatmap(match_id: int, track_id: int):
    """API endpoint for player heatmap visualization"""
    visualizer = MatchVisualizer(match_id)
    
    # Generate heatmap plot
    import tempfile
    import base64
    
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp_file:
        visualizer.plot_player_heatmap(track_id, output_path=tmp_file.name)
        
        # Read the generated image and convert to base64
        with open(tmp_file.name, 'rb') as img_file:
            img_data = base64.b64encode(img_file.read()).decode('utf-8')
        
        return jsonify({
            'image': f"data:image/png;base64,{img_data}",
            'track_id': track_id
        })


@app.route('/static/<path:filename>')
def static_files(filename):
    """Serve static files"""
    return send_from_directory('static', filename)


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)