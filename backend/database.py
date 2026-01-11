"""
Database models and operations for Voice of Customer Analytics.
Uses SQLite for simplicity and portability.

Features:
- Create feedback table automatically
- Store feedback text, sentiment, confidence score, timestamp
- Provide reusable functions to insert and fetch data
- Ensure persistence with proper connection handling
"""

import sqlite3
from datetime import datetime
from typing import List, Dict, Optional
from contextlib import contextmanager
import logging
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Database:
    """
    Database handler for Voice of Customer Analytics using SQLite.
    
    Features:
    - Automatic table creation on initialization
    - Persistent storage with proper transaction handling
    - Reusable functions for data insertion and retrieval
    - Stores feedback text, sentiment labels, scores, confidence, and timestamps
    """
    
    def __init__(self, db_path: str = "voc_analytics.db"):
        """
        Initialize database connection and create tables.
        
        Args:
            db_path: Path to SQLite database file (default: voc_analytics.db)
        """
        self.db_path = db_path
        self.init_database()
        logger.info(f"Database initialized at: {os.path.abspath(self.db_path)}")
    
    @contextmanager
    def get_connection(self):
        """Context manager for database connections."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
    
    def init_database(self):
        """
        Initialize database tables automatically.
        Creates all required tables if they don't exist.
        """
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                
                # Feedback table - stores feedback text, sentiment, confidence, and timestamp
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS feedback (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        text TEXT NOT NULL,
                        source TEXT,
                        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                        sentiment_label TEXT,
                        sentiment_score REAL,
                        confidence_score REAL,
                        language_code TEXT,
                        language_name TEXT,
                        created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                    )
                """)
                
                # Create index on created_at for faster queries
                cursor.execute("""
                    CREATE INDEX IF NOT EXISTS idx_feedback_created_at 
                    ON feedback(created_at)
                """)
                
                # Create index on sentiment_label for faster filtering
                cursor.execute("""
                    CREATE INDEX IF NOT EXISTS idx_feedback_sentiment 
                    ON feedback(sentiment_label)
                """)
                
                # Topics table
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS topics (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        topic_id INTEGER,
                        topic_name TEXT,
                        feedback_id INTEGER,
                        probability REAL,
                        created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                        FOREIGN KEY (feedback_id) REFERENCES feedback(id)
                    )
                """)
                
                # Alerts table
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS alerts (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        alert_type TEXT NOT NULL,
                        message TEXT NOT NULL,
                        severity TEXT,
                        feedback_id INTEGER,
                        resolved BOOLEAN DEFAULT 0,
                        created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                        FOREIGN KEY (feedback_id) REFERENCES feedback(id)
                    )
                """)
                
                # Analytics summary table
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS analytics_summary (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        date DATE,
                        total_feedback INTEGER,
                        positive_count INTEGER,
                        negative_count INTEGER,
                        neutral_count INTEGER,
                        avg_sentiment_score REAL,
                        created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                        UNIQUE(date)
                    )
                """)
                
                logger.info("Database tables initialized successfully")
        except Exception as e:
            logger.error(f"Error initializing database: {e}")
            raise
    
    def insert_feedback(
        self, 
        text: str, 
        source: Optional[str] = None, 
        sentiment_label: Optional[str] = None,
        sentiment_score: Optional[float] = None,
        confidence_score: Optional[float] = None,
        language_code: Optional[str] = None,
        language_name: Optional[str] = None
    ) -> int:
        """
        Insert feedback into database with sentiment and confidence scores.
        
        Args:
            text: Feedback text content
            source: Source of feedback (e.g., "Email", "Survey", "Review")
            sentiment_label: Sentiment label ("positive", "negative", "neutral")
            sentiment_score: Sentiment score from -1 to 1
            confidence_score: Confidence score from 0 to 1
            language_code: Detected language code (e.g., "en", "hi")
            language_name: Detected language name (e.g., "English", "Hindi")
            
        Returns:
            ID of the inserted feedback record
        """
        if not text or not text.strip():
            raise ValueError("Feedback text cannot be empty")
        
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    INSERT INTO feedback (
                        text, source, sentiment_label, sentiment_score, 
                        confidence_score, language_code, language_name
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (
                    text.strip(), 
                    source, 
                    sentiment_label, 
                    sentiment_score,
                    confidence_score,
                    language_code,
                    language_name
                ))
                feedback_id = cursor.lastrowid
                logger.debug(f"Inserted feedback with ID: {feedback_id}")
                return feedback_id
        except sqlite3.Error as e:
            logger.error(f"Database error inserting feedback: {e}")
            raise
        except Exception as e:
            logger.error(f"Error inserting feedback: {e}")
            raise
    
    def get_feedback(
        self, 
        feedback_id: Optional[int] = None,
        sentiment_label: Optional[str] = None,
        limit: int = 100, 
        offset: int = 0,
        order_by: str = "created_at DESC"
    ) -> List[Dict]:
        """
        Retrieve feedback from database.
        Reusable function for fetching feedback with various filters.
        
        Args:
            feedback_id: Specific feedback ID to retrieve (if provided, other params ignored)
            sentiment_label: Filter by sentiment label ("positive", "negative", "neutral")
            limit: Maximum number of records to return
            offset: Number of records to skip
            order_by: SQL ORDER BY clause (default: "created_at DESC")
            
        Returns:
            List of feedback records as dictionaries
        """
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                
                if feedback_id:
                    # Get specific feedback by ID
                    cursor.execute("""
                        SELECT * FROM feedback WHERE id = ?
                    """, (feedback_id,))
                elif sentiment_label:
                    # Filter by sentiment label
                    cursor.execute(f"""
                        SELECT * FROM feedback 
                        WHERE sentiment_label = ?
                        ORDER BY {order_by}
                        LIMIT ? OFFSET ?
                    """, (sentiment_label, limit, offset))
                else:
                    # Get all feedback with pagination
                    cursor.execute(f"""
                        SELECT * FROM feedback 
                        ORDER BY {order_by}
                        LIMIT ? OFFSET ?
                    """, (limit, offset))
                
                rows = cursor.fetchall()
                return [dict(row) for row in rows]
        except sqlite3.Error as e:
            logger.error(f"Database error retrieving feedback: {e}")
            return []
        except Exception as e:
            logger.error(f"Error retrieving feedback: {e}")
            return []
    
    def insert_topics(self, feedback_id: int, topics: List[Dict]):
        """Insert topic assignments for feedback."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            for topic in topics:
                cursor.execute("""
                    INSERT INTO topics (topic_id, topic_name, feedback_id, probability)
                    VALUES (?, ?, ?, ?)
                """, (topic.get('topic_id'), topic.get('topic_name'), 
                     feedback_id, topic.get('probability')))
    
    def get_topics_for_feedback(self, feedback_id: int) -> List[Dict]:
        """Get topics for a specific feedback."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM topics WHERE feedback_id = ?
            """, (feedback_id,))
            rows = cursor.fetchall()
            return [dict(row) for row in rows]
    
    def get_all_topics(self) -> List[Dict]:
        """Get all unique topics with counts."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT topic_id, topic_name, COUNT(*) as count, AVG(probability) as avg_probability
                FROM topics
                GROUP BY topic_id, topic_name
                ORDER BY count DESC
            """)
            rows = cursor.fetchall()
            return [dict(row) for row in rows]
    
    def insert_alert(self, alert_type: str, message: str, 
                    severity: str = "medium", feedback_id: Optional[int] = None) -> int:
        """Insert an alert."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO alerts (alert_type, message, severity, feedback_id)
                VALUES (?, ?, ?, ?)
            """, (alert_type, message, severity, feedback_id))
            return cursor.lastrowid
    
    def get_alerts(self, unresolved_only: bool = True) -> List[Dict]:
        """Get alerts from database."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            if unresolved_only:
                cursor.execute("""
                    SELECT * FROM alerts 
                    WHERE resolved = 0 
                    ORDER BY created_at DESC
                """)
            else:
                cursor.execute("""
                    SELECT * FROM alerts 
                    ORDER BY created_at DESC
                """)
            rows = cursor.fetchall()
            return [dict(row) for row in rows]
    
    def resolve_alert(self, alert_id: int):
        """Mark an alert as resolved."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE alerts SET resolved = 1 WHERE id = ?
            """, (alert_id,))
    
    def get_sentiment_stats(self, days: int = 30) -> Dict:
        """Get sentiment statistics for the last N days."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT 
                    COUNT(*) as total,
                    SUM(CASE WHEN sentiment_label = 'positive' THEN 1 ELSE 0 END) as positive,
                    SUM(CASE WHEN sentiment_label = 'negative' THEN 1 ELSE 0 END) as negative,
                    SUM(CASE WHEN sentiment_label = 'neutral' THEN 1 ELSE 0 END) as neutral,
                    AVG(sentiment_score) as avg_score
                FROM feedback
                WHERE created_at >= datetime('now', '-' || ? || ' days')
            """, (days,))
            
            row = cursor.fetchone()
            if row:
                return dict(row)
            return {
                'total': 0,
                'positive': 0,
                'negative': 0,
                'neutral': 0,
                'avg_score': 0.0
            }
    
    def update_feedback_sentiment(
        self, 
        feedback_id: int, 
        sentiment_label: str, 
        sentiment_score: float,
        confidence_score: Optional[float] = None
    ):
        """
        Update sentiment information for existing feedback.
        
        Args:
            feedback_id: ID of feedback to update
            sentiment_label: New sentiment label
            sentiment_score: New sentiment score
            confidence_score: New confidence score (optional)
        """
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                if confidence_score is not None:
                    cursor.execute("""
                        UPDATE feedback 
                        SET sentiment_label = ?, sentiment_score = ?, confidence_score = ?
                        WHERE id = ?
                    """, (sentiment_label, sentiment_score, confidence_score, feedback_id))
                else:
                    cursor.execute("""
                        UPDATE feedback 
                        SET sentiment_label = ?, sentiment_score = ?
                        WHERE id = ?
                    """, (sentiment_label, sentiment_score, feedback_id))
                logger.debug(f"Updated sentiment for feedback ID: {feedback_id}")
        except sqlite3.Error as e:
            logger.error(f"Database error updating feedback sentiment: {e}")
            raise
        except Exception as e:
            logger.error(f"Error updating feedback sentiment: {e}")
            raise
    
    def get_feedback_count(self, sentiment_label: Optional[str] = None) -> int:
        """
        Get total count of feedback records.
        
        Args:
            sentiment_label: Optional filter by sentiment label
            
        Returns:
            Total count of feedback records
        """
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                if sentiment_label:
                    cursor.execute("""
                        SELECT COUNT(*) FROM feedback WHERE sentiment_label = ?
                    """, (sentiment_label,))
                else:
                    cursor.execute("SELECT COUNT(*) FROM feedback")
                result = cursor.fetchone()
                return result[0] if result else 0
        except sqlite3.Error as e:
            logger.error(f"Database error getting feedback count: {e}")
            return 0
    
    def delete_feedback(self, feedback_id: int) -> bool:
        """
        Delete a feedback record by ID.
        
        Args:
            feedback_id: ID of feedback to delete
            
        Returns:
            True if deleted successfully, False otherwise
        """
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("DELETE FROM feedback WHERE id = ?", (feedback_id,))
                deleted = cursor.rowcount > 0
                if deleted:
                    logger.debug(f"Deleted feedback ID: {feedback_id}")
                return deleted
        except sqlite3.Error as e:
            logger.error(f"Database error deleting feedback: {e}")
            return False
