"""
Database migration script to add the 'name' column to the matches table
"""

import sqlite3
import sys

def migrate_database(db_path="football_analysis.db"):
    """
    Add the 'name' column to the matches table if it doesn't exist.
    
    Args:
        db_path: Path to the SQLite database file
    """
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # Check if the column already exists
        cursor.execute("PRAGMA table_info(matches)")
        columns = [column[1] for column in cursor.fetchall()]
        
        if 'name' not in columns:
            print("Adding 'name' column to matches table...")
            cursor.execute("ALTER TABLE matches ADD COLUMN name TEXT")
            conn.commit()
            print("Successfully added 'name' column to matches table")
        else:
            print("'name' column already exists in matches table")
        
        conn.close()
        return True
        
    except Exception as e:
        print(f"Error migrating database: {e}")
        return False

if __name__ == "__main__":
    db_path = sys.argv[1] if len(sys.argv) > 1 else "football_analysis.db"
    success = migrate_database(db_path)
    
    if success:
        print("Database migration completed successfully")
    else:
        print("Database migration failed")
        sys.exit(1)