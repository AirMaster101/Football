"""
Main application for Football Video Review System

This file provides the entry point for the video review system with both CLI and web interfaces.
"""

import argparse
import sys
import cv2
import os
import sqlite3
from werkzeug.utils import secure_filename
from video_review import create_video_review_interface
from processor import FootballProcessor
import base64

# Run database migration
def ensure_database_schema(db_path="football_analysis.db"):
    """Ensure database schema is up to date"""
    try:
        from models import DatabaseManager
        db_manager = DatabaseManager(db_path)
        db_manager.create_tables()  # This will create tables if they don't exist
        
        # Check if we need to add the 'name' column
        import sqlite3
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("PRAGMA table_info(matches)")
        columns = [column[1] for column in cursor.fetchall()]
        
        if 'name' not in columns:
            print("Adding 'name' column to matches table...")
            cursor.execute("ALTER TABLE matches ADD COLUMN name TEXT")
            conn.commit()
            print("Successfully added 'name' column to matches table")
        
        conn.close()
    except Exception as e:
        print(f"Error ensuring database schema: {e}")

def main():
    """Main entry point for the application."""
    parser = argparse.ArgumentParser(description='Football Video Review System')
    parser.add_argument('--web', action='store_true', help='Start web interface')
    parser.add_argument('--host', default='0.0.0.0', help='Web server host')
    parser.add_argument('--port', type=int, default=5000, help='Web server port')
    parser.add_argument('--db', default='football_analysis.db', help='Database path')
    
    args = parser.parse_args()
    
    if args.web:
        # Ensure database schema is up to date
        ensure_database_schema(args.db)
        
        # Start web interface
        print(f"Starting Football Video Review web interface on http://{args.host}:{args.port}")
        print("Access the interface at http://localhost:5000")
        print("Note: You need to load a match first using the web interface")
        
        interface = create_video_review_interface(args.db)
        print(f"Created video review interface with database: {args.db}")
        try:
            # Configure Flask app with proper template path
            from flask import Flask, render_template, request, jsonify, send_file
            app = Flask(__name__)
            app.template_folder = 'web/templates'  # Set template folder
            
            @app.route('/')
            def index():
                return render_template('index.html')
            
            @app.route('/load_match/<int:match_id>', methods=['GET', 'POST'])
            def load_match(match_id):
                try:
                    print(f"Backend: Loading match {match_id}...")
                    interface.load_match(match_id)
                    total_frames = interface.review_module.total_frames
                    fps = interface.review_module.fps
                    print(f"Backend: Match {match_id} loaded. Total frames: {total_frames}, FPS: {fps}")
                    return jsonify({
                        'status': 'success', 
                        'match_id': match_id,
                        'total_frames': total_frames,
                        'fps': fps
                    })
                except Exception as e:
                    print(f"Backend: Error loading match {match_id}: {e}")
                    import traceback
                    traceback.print_exc()
                    return jsonify({'status': 'error', 'message': str(e)})
            
            @app.route('/get_frame/<int:frame_number>')
            def get_frame(frame_number):
                try:
                    match_id = request.args.get('match_id', type=int)
                    if match_id is not None and interface.current_match_id != match_id:
                        print(f"Auto-loading match {match_id} for frame request")
                        interface.load_match(match_id)

                    frame = interface.get_frame(frame_number)
                    if frame is None:
                        print(f"Frame {frame_number} not available for match {interface.current_match_id}")
                        return jsonify({'status': 'error', 'message': 'Frame not available'})
                    
                    # Optional: Resize large frames for faster web delivery
                    h, w = frame.shape[:2]
                    if w > 1280:
                        scale = 1280 / w
                        frame = cv2.resize(frame, (0, 0), fx=scale, fy=scale)

                    # Convert frame to image data
                    _, img_encoded = cv2.imencode('.jpg', frame)
                    img_base64 = base64.b64encode(img_encoded.tobytes()).decode('utf-8')
                    
                    print(f"Serving frame {frame_number} for match {interface.current_match_id}, encoded size: {len(img_base64)}")
                    return jsonify({
                        'status': 'success',
                        'frame': img_base64,
                        'frame_number': frame_number
                    })
                except Exception as e:
                    print(f"Error serving frame {frame_number}: {e}")
                    return jsonify({'status': 'error', 'message': str(e)})
            
            @app.route('/get_statistics')
            def get_statistics():
                try:
                    match_id = request.args.get('match_id', type=int)
                    if match_id is not None and interface.current_match_id != match_id:
                        print(f"Auto-loading match {match_id} for statistics request")
                        interface.load_match(match_id)

                    stats = interface.get_match_statistics()
                    stats['status'] = 'success'
                    stats['total_frames'] = interface.review_module.total_frames
                    stats['fps'] = interface.review_module.fps
                    return jsonify(stats)
                except Exception as e:
                    return jsonify({'status': 'error', 'message': str(e)})
            
            @app.route('/control', methods=['POST'])
            def control():
                try:
                    data = request.json
                    action = data.get('action')
                    
                    if action == 'play':
                        interface.play()
                    elif action == 'stop':
                        interface.stop()
                    elif action == 'pause':
                        interface.pause()
                    elif action == 'seek':
                        frame_number = data.get('frame_number')
                        interface.seek(frame_number)
                    elif action == 'set_speed':
                        speed = data.get('speed')
                        interface.set_playback_speed(speed)
                    
                    return jsonify({'status': 'success'})
                except Exception as e:
                    return jsonify({'status': 'error', 'message': str(e)})
            
            @app.route('/upload_video', methods=['POST'])
            def upload_video():
                try:
                    if 'video' not in request.files:
                        return jsonify({'status': 'error', 'message': 'No video file provided'})
                    
                    file = request.files['video']
                    if file.filename == '':
                        return jsonify({'status': 'error', 'message': 'No video file selected'})
                    
                    if file:
                        filename = secure_filename(file.filename)
                        upload_path = os.path.join('uploads', filename)
                        os.makedirs('uploads', exist_ok=True)
                        file.save(upload_path)
                        
                        # Process the video - dev_mode=False ensures all frames are processed
                        processor = FootballProcessor(args.db, dev_mode=False)
                        match_id = processor.process_video(upload_path, use_cache=True)
                        
                        # Update match name if provided
                        match_name = request.form.get('match_name')
                        if match_name:
                            from models import DatabaseManager, Match
                            db_manager = DatabaseManager(args.db)
                            with db_manager as session:
                                match = session.query(Match).filter(Match.id == match_id).first()
                                if match:
                                    match.name = match_name
                                    session.commit()
                        
                        return jsonify({
                            'status': 'success',
                            'match_id': match_id,
                            'message': 'Video uploaded and processed successfully'
                        })
                    
                    return jsonify({'status': 'error', 'message': 'Failed to process video'})
                except Exception as e:
                    return jsonify({'status': 'error', 'message': str(e)})
            
            @app.route('/delete_match/<int:match_id>', methods=['POST', 'DELETE'])
            def delete_match(match_id):
                try:
                    from models import DatabaseManager, Match, Detection, TrackingData, Event
                    db_manager = DatabaseManager(args.db)
                    
                    with db_manager as session:
                        match = session.query(Match).filter(Match.id == match_id).first()
                        if not match:
                            return jsonify({'status': 'error', 'message': 'Match not found'})
                        
                        video_path = match.video_path
                        # Delete associated records
                        session.query(Detection).filter(Detection.match_id == match_id).delete()
                        session.query(TrackingData).filter(TrackingData.match_id == match_id).delete()
                        session.query(Event).filter(Event.match_id == match_id).delete()
                        # Delete the match record
                        session.delete(match)
                        session.commit()
                        
                        # Try to delete the video file
                        if video_path and os.path.exists(video_path):
                            try:
                                os.remove(video_path)
                            except Exception as e:
                                print(f"Warning: Could not delete video file {video_path}: {e}")
                                
                        # If the deleted match was the currently loaded one, clear the interface
                        if interface.current_match_id == match_id:
                            interface.current_match_id = None
                            
                        return jsonify({'status': 'success', 'message': 'Match deleted successfully'})
                except Exception as e:
                    return jsonify({'status': 'error', 'message': str(e)})

            @app.route('/get_matches')
            def get_matches():
                try:
                    from models import DatabaseManager, Match
                    from analyzer import FootballAnalyzer
                    
                    db_manager = DatabaseManager(args.db)
                    analyzer = FootballAnalyzer(args.db)
                    
                    matches_list = []
                    
                    with db_manager as session:
                        matches = session.query(Match).all()
                        
                        # Store all match data while session is open
                        for match in matches:
                            match_data = {
                                'id': match.id,
                                'name': getattr(match, 'name', None),
                                'date': match.date.isoformat() if match.date else None,
                                'total_players': 0,
                                'total_passes': 0,
                                'total_shots': 0
                            }
                            
                            # Try to get statistics, but don't fail if it doesn't work
                            try:
                                report = analyzer.generate_match_report(match.id)
                                match_data.update({
                                    'total_players': report.get('summary', {}).get('total_players', 0),
                                    'total_passes': report.get('summary', {}).get('total_passes', 0),
                                    'total_shots': report.get('summary', {}).get('total_shots', 0)
                                })
                            except Exception as e:
                                print(f"Error generating report for match {match.id}: {e}")
                            
                            matches_list.append(match_data)
                    
                    return jsonify({'status': 'success', 'matches': matches_list})
                except Exception as e:
                    return jsonify({'status': 'error', 'message': str(e)})
            
            @app.route('/get_events')
            def get_events():
                try:
                    from models import DatabaseManager, Event
                    match_id = request.args.get('match_id', type=int)
                    if not match_id:
                        return jsonify({'status': 'error', 'message': 'match_id parameter required'})
                    
                    db_manager = DatabaseManager(args.db)
                    with db_manager as session:
                        events = session.query(Event).filter(Event.match_id == match_id).all()
                    
                    events_list = []
                    for event in events:
                        events_list.append({
                            'event_type': event.event_type,
                            'frame_number': event.start_frame,
                            'description': event.description
                        })
                    
                    return jsonify({'status': 'success', 'events': events_list})
                except Exception as e:
                    return jsonify({'status': 'error', 'message': str(e)})
            
            @app.route('/test')
            def test():
                return jsonify({'status': 'success', 'message': 'Video review interface is working!'})
            
            @app.route('/favicon.ico')
            def favicon():
                return '', 204  # Return empty response with 204 status
            
            app.run(host=args.host, port=args.port, debug=True)
        except KeyboardInterrupt:
            print("\nShutting down...")
            sys.exit(0)
    else:
        # CLI interface (basic functionality)
        print("Football Video Review System")
        print("Usage: python main.py --web to start the web interface")
        print("Or use the video_review.py module directly for programmatic access")
        sys.exit(0)

if __name__ == '__main__':
    main()