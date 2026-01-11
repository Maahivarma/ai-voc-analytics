"""
Alert system for monitoring sentiment trends and critical feedback.
Analyzes recent feedback from database and triggers alerts when negative sentiment exceeds threshold.

Features:
- Analyze recent feedback from database
- Calculate percentage of negative sentiment
- Trigger alert if negative sentiment exceeds 40%
- Print alert message (email/Slack ready)
- Code is schedulable (can be run as cron job or scheduled task)
"""

from typing import List, Dict, Optional
from datetime import datetime, timedelta
from backend.database import Database
import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class AlertManager:
    """
    Manages alerts for sentiment and feedback monitoring.
    
    Analyzes recent feedback from database and triggers alerts when negative sentiment
    exceeds the configured threshold (default: 40%).
    """
    
    def __init__(self, db: Database, negative_threshold: float = 0.4):
        """
        Initialize alert manager.
        
        Args:
            db: Database instance
            negative_threshold: Threshold for negative sentiment percentage (default: 0.4 = 40%)
        """
        self.db = db
        self.negative_threshold = negative_threshold
        self.alert_rules = {
            "negative_threshold": negative_threshold,  # Alert if >40% negative sentiment
            "sentiment_drop_threshold": 0.2,  # Alert if sentiment drops by 20%
            "critical_keywords": [
                "refund", "cancel", "lawsuit", "terrible", "awful",
                "horrible", "worst", "disappointed", "angry", "furious"
            ],
            "volume_spike_threshold": 2.0,  # Alert if volume doubles
        }
    
    def check_sentiment_threshold(self, recent_stats: Dict) -> Optional[Dict]:
        """
        Check if negative sentiment exceeds threshold.
        (Legacy method - use check_negative_sentiment_threshold for new code)
        
        Args:
            recent_stats: Recent sentiment statistics
            
        Returns:
            Alert dictionary if threshold exceeded, None otherwise
        """
        negative_pct = (recent_stats.get('negative', 0) / 
                       max(recent_stats.get('total', 1), 1)) * 100
        
        if negative_pct > (self.negative_threshold * 100):
            return {
                "type": "high_negative_sentiment",
                "severity": "high",
                "message": f"Negative sentiment is {negative_pct:.1f}% (threshold: {self.negative_threshold*100}%)",
                "data": recent_stats
            }
        return None
    
    def check_sentiment_drop(self, current_stats: Dict, 
                            previous_stats: Dict) -> Optional[Dict]:
        """
        Check if sentiment has dropped significantly.
        
        Args:
            current_stats: Current sentiment statistics
            previous_stats: Previous period statistics
            
        Returns:
            Alert dictionary if drop detected, None otherwise
        """
        current_avg = current_stats.get('avg_score', 0.0)
        previous_avg = previous_stats.get('avg_score', 0.0)
        
        if previous_avg > 0:
            drop_pct = ((previous_avg - current_avg) / previous_avg) * 100
            
            if drop_pct > (self.alert_rules["sentiment_drop_threshold"] * 100):
                return {
                    "type": "sentiment_drop",
                    "severity": "medium",
                    "message": f"Sentiment dropped by {drop_pct:.1f}% (from {previous_avg:.2f} to {current_avg:.2f})",
                    "data": {
                        "current": current_stats,
                        "previous": previous_stats
                    }
                }
        return None
    
    def check_critical_keywords(self, text: str) -> Optional[Dict]:
        """
        Check if text contains critical keywords.
        
        Args:
            text: Text to check
            
        Returns:
            Alert dictionary if critical keywords found, None otherwise
        """
        text_lower = text.lower()
        found_keywords = [
            keyword for keyword in self.alert_rules["critical_keywords"]
            if keyword in text_lower
        ]
        
        if found_keywords:
            return {
                "type": "critical_keywords",
                "severity": "high",
                "message": f"Critical keywords detected: {', '.join(found_keywords)}",
                "data": {
                    "keywords": found_keywords,
                    "text_preview": text[:200]
                }
            }
        return None
    
    def check_volume_spike(self, current_count: int, 
                          previous_count: int) -> Optional[Dict]:
        """
        Check if feedback volume has spiked.
        
        Args:
            current_count: Current period feedback count
            previous_count: Previous period feedback count
            
        Returns:
            Alert dictionary if spike detected, None otherwise
        """
        if previous_count > 0:
            increase_ratio = current_count / previous_count
            
            if increase_ratio >= self.alert_rules["volume_spike_threshold"]:
                return {
                    "type": "volume_spike",
                    "severity": "medium",
                    "message": f"Feedback volume increased by {increase_ratio:.1f}x (from {previous_count} to {current_count})",
                    "data": {
                        "current": current_count,
                        "previous": previous_count,
                        "ratio": increase_ratio
                    }
                }
        return None
    
    def process_feedback(self, feedback_id: int, text: str, 
                        sentiment_label: str, sentiment_score: float):
        """
        Process new feedback and generate alerts if needed.
        
        Args:
            feedback_id: Feedback ID
            text: Feedback text
            sentiment_label: Sentiment label
            sentiment_score: Sentiment score
        """
        alerts_created = []
        
        # Check for critical keywords
        keyword_alert = self.check_critical_keywords(text)
        if keyword_alert:
            alert_id = self.db.insert_alert(
                alert_type=keyword_alert["type"],
                message=keyword_alert["message"],
                severity=keyword_alert["severity"],
                feedback_id=feedback_id
            )
            alerts_created.append(alert_id)
            logger.info(f"Created critical keyword alert: {alert_id}")
        
        # Check for very negative sentiment
        if sentiment_label == "negative" and sentiment_score < -0.7:
            alert_id = self.db.insert_alert(
                alert_type="very_negative_sentiment",
                message=f"Very negative feedback detected (score: {sentiment_score:.2f})",
                severity="high",
                feedback_id=feedback_id
            )
            alerts_created.append(alert_id)
            logger.info(f"Created negative sentiment alert: {alert_id}")
        
        return alerts_created
    
    def analyze_recent_feedback(self, days: int = 1) -> Dict:
        """
        Analyze recent feedback from database and calculate sentiment statistics.
        
        Args:
            days: Number of recent days to analyze (default: 1)
            
        Returns:
            Dictionary with sentiment statistics including negative percentage
        """
        try:
            stats = self.db.get_sentiment_stats(days=days)
            
            total = stats.get('total', 0)
            negative = stats.get('negative', 0)
            positive = stats.get('positive', 0)
            neutral = stats.get('neutral', 0)
            avg_score = stats.get('avg_score', 0.0)
            
            # Calculate percentages
            negative_pct = (negative / total * 100) if total > 0 else 0.0
            positive_pct = (positive / total * 100) if total > 0 else 0.0
            neutral_pct = (neutral / total * 100) if total > 0 else 0.0
            
            return {
                'total': total,
                'positive': positive,
                'negative': negative,
                'neutral': neutral,
                'positive_pct': round(positive_pct, 2),
                'negative_pct': round(negative_pct, 2),
                'neutral_pct': round(neutral_pct, 2),
                'avg_score': round(avg_score, 4),
                'days': days
            }
        except Exception as e:
            logger.error(f"Error analyzing recent feedback: {e}")
            raise
    
    def check_negative_sentiment_threshold(self, stats: Dict) -> Optional[Dict]:
        """
        Check if negative sentiment percentage exceeds threshold (40%).
        
        Args:
            stats: Sentiment statistics dictionary
            
        Returns:
            Alert dictionary if threshold exceeded, None otherwise
        """
        negative_pct = stats.get('negative_pct', 0.0)
        total = stats.get('total', 0)
        threshold_pct = self.negative_threshold * 100
        
        if negative_pct > threshold_pct and total > 0:
            return {
                "type": "high_negative_sentiment",
                "severity": "high",
                "threshold": threshold_pct,
                "negative_percentage": negative_pct,
                "total_feedback": total,
                "negative_count": stats.get('negative', 0),
                "stats": stats
            }
        return None
    
    def format_alert_message(self, alert: Dict, format_type: str = "email") -> str:
        """
        Format alert message for email or Slack.
        
        Args:
            alert: Alert dictionary
            format_type: "email" or "slack"
            
        Returns:
            Formatted alert message string
        """
        alert_type = alert.get("type", "unknown")
        severity = alert.get("severity", "medium").upper()
        negative_pct = alert.get("negative_percentage", 0.0)
        threshold = alert.get("threshold", 40.0)
        total = alert.get("total_feedback", 0)
        negative_count = alert.get("negative_count", 0)
        stats = alert.get("stats", {})
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        if format_type.lower() == "slack":
            # Slack format with markdown
            message = f"""
🚨 *ALERT: High Negative Sentiment Detected*

*Severity:* {severity}
*Type:* {alert_type.replace('_', ' ').title()}
*Time:* {timestamp}

*Details:*
• Negative Sentiment: *{negative_pct:.1f}%* (Threshold: {threshold:.1f}%)
• Total Feedback: {total}
• Negative Feedback: {negative_count}
• Positive Feedback: {stats.get('positive', 0)} ({stats.get('positive_pct', 0):.1f}%)
• Neutral Feedback: {stats.get('neutral', 0)} ({stats.get('neutral_pct', 0):.1f}%)
• Average Sentiment Score: {stats.get('avg_score', 0.0):.3f}

*Action Required:* Review recent customer feedback and take appropriate action.
"""
        else:
            # Email format (plain text)
            message = f"""
ALERT: High Negative Sentiment Detected

Severity: {severity}
Type: {alert_type.replace('_', ' ').title()}
Time: {timestamp}

Details:
- Negative Sentiment: {negative_pct:.1f}% (Threshold: {threshold:.1f}%)
- Total Feedback: {total}
- Negative Feedback: {negative_count}
- Positive Feedback: {stats.get('positive', 0)} ({stats.get('positive_pct', 0):.1f}%)
- Neutral Feedback: {stats.get('neutral', 0)} ({stats.get('neutral_pct', 0):.1f}%)
- Average Sentiment Score: {stats.get('avg_score', 0.0):.3f}

Action Required: Review recent customer feedback and take appropriate action.

---
This is an automated alert from Voice of Customer Analytics System.
"""
        
        return message.strip()
    
    def run_periodic_checks(self, days: int = 1) -> List[Dict]:
        """
        Run periodic checks on sentiment trends.
        Analyzes recent feedback and triggers alerts if threshold exceeded.
        
        Args:
            days: Number of recent days to analyze (default: 1)
            
        Returns:
            List of alert dictionaries that were triggered
        """
        alerts_triggered = []
        
        try:
            logger.info(f"Running periodic sentiment check for last {days} day(s)")
            
            # Analyze recent feedback from database
            stats = self.analyze_recent_feedback(days=days)
            
            logger.info(f"Analyzed {stats['total']} feedback records")
            logger.info(f"Negative sentiment: {stats['negative_pct']:.1f}%")
            
            # Check if negative sentiment exceeds threshold (40%)
            alert = self.check_negative_sentiment_threshold(stats)
            
            if alert:
                # Store alert in database
                alert_message = f"Negative sentiment is {alert['negative_percentage']:.1f}% (threshold: {alert['threshold']:.1f}%)"
                alert_id = self.db.insert_alert(
                    alert_type=alert["type"],
                    message=alert_message,
                    severity=alert["severity"]
                )
                alert["alert_id"] = alert_id
                alerts_triggered.append(alert)
                
                # Print alert message (email/Slack ready)
                email_message = self.format_alert_message(alert, format_type="email")
                slack_message = self.format_alert_message(alert, format_type="slack")
                
                print("\n" + "="*80)
                print("EMAIL FORMAT:")
                print("="*80)
                print(email_message)
                print("\n" + "="*80)
                print("SLACK FORMAT:")
                print("="*80)
                print(slack_message)
                print("="*80 + "\n")
                
                logger.warning(f"ALERT TRIGGERED: {alert_message}")
            else:
                logger.info(f"No alert triggered. Negative sentiment ({stats['negative_pct']:.1f}%) is below threshold ({self.negative_threshold * 100:.1f}%)")
            
            return alerts_triggered
            
        except Exception as e:
            logger.error(f"Error running periodic checks: {e}", exc_info=True)
            raise
    
    def get_alert_summary(self) -> Dict:
        """Get summary of all alerts."""
        all_alerts = self.db.get_alerts(unresolved_only=False)
        unresolved = self.db.get_alerts(unresolved_only=True)
        
        by_type = {}
        by_severity = {"low": 0, "medium": 0, "high": 0}
        
        for alert in all_alerts:
            alert_type = alert['alert_type']
            severity = alert.get('severity', 'medium')
            
            by_type[alert_type] = by_type.get(alert_type, 0) + 1
            by_severity[severity] = by_severity.get(severity, 0) + 1
        
        return {
            "total": len(all_alerts),
            "unresolved": len(unresolved),
            "by_type": by_type,
            "by_severity": by_severity
        }
    
    def get_current_alert_status(self, days: int = 1) -> Dict:
        """
        Get current negative sentiment alert status.
        Analyzes recent feedback and returns alert status without storing alerts.
        
        This method is reusable and extensible - can be called from API endpoints
        without triggering database writes or background processes.
        
        Args:
            days: Number of recent days to analyze (default: 1)
            
        Returns:
            Dictionary containing:
                - alert_active: Boolean indicating if alert is active
                - alert_message: Alert message if active, None otherwise
                - negative_percentage: Percentage of negative sentiment
                - threshold: Threshold percentage (40%)
                - total_feedback: Total number of feedback records analyzed
                - negative_count: Number of negative feedback records
                - stats: Full sentiment statistics
        """
        try:
            # Analyze recent feedback from database
            stats = self.analyze_recent_feedback(days=days)
            
            negative_pct = stats.get('negative_pct', 0.0)
            total = stats.get('total', 0)
            threshold_pct = self.negative_threshold * 100
            
            # Check if negative sentiment exceeds threshold
            alert_active = negative_pct > threshold_pct and total > 0
            
            if alert_active:
                negative_count = stats.get('negative', 0)
                alert_message = (
                    f"Negative sentiment is {negative_pct:.1f}% "
                    f"(threshold: {threshold_pct:.1f}%). "
                    f"Total negative feedback: {negative_count} out of {total} total feedback."
                )
            else:
                alert_message = None
            
            return {
                "alert_active": alert_active,
                "alert_message": alert_message,
                "negative_percentage": round(negative_pct, 2),
                "threshold": threshold_pct,
                "total_feedback": total,
                "negative_count": stats.get('negative', 0),
                "positive_count": stats.get('positive', 0),
                "neutral_count": stats.get('neutral', 0),
                "stats": stats
            }
            
        except Exception as e:
            logger.error(f"Error getting current alert status: {e}", exc_info=True)
            # Return safe default on error
            return {
                "alert_active": False,
                "alert_message": None,
                "negative_percentage": 0.0,
                "threshold": threshold_pct,
                "total_feedback": 0,
                "negative_count": 0,
                "positive_count": 0,
                "neutral_count": 0,
                "error": str(e)
            }


def main():
    """
    Main function for schedulable alert checking.
    Can be run as a standalone script or scheduled task (cron, task scheduler, etc.)
    
    Usage:
        python alerts.py [days] [threshold]
        
    Examples:
        python alerts.py              # Check last 1 day with default 40% threshold
        python alerts.py 7            # Check last 7 days
        python alerts.py 1 0.35       # Check last 1 day with 35% threshold
    """
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Check for negative sentiment alerts in recent feedback"
    )
    parser.add_argument(
        'days',
        type=int,
        nargs='?',
        default=1,
        help='Number of recent days to analyze (default: 1)'
    )
    parser.add_argument(
        'threshold',
        type=float,
        nargs='?',
        default=0.4,
        help='Negative sentiment threshold as decimal (default: 0.4 = 40%%)'
    )
    
    args = parser.parse_args()
    
    try:
        # Initialize database and alert manager
        db = Database()
        alert_manager = AlertManager(db, negative_threshold=args.threshold)
        
        logger.info(f"Starting alert check (days={args.days}, threshold={args.threshold*100:.1f}%)")
        
        # Run periodic checks
        alerts = alert_manager.run_periodic_checks(days=args.days)
        
        if alerts:
            logger.warning(f"Alert check completed: {len(alerts)} alert(s) triggered")
            sys.exit(1)  # Exit with error code for scheduling systems
        else:
            logger.info("Alert check completed: No alerts triggered")
            sys.exit(0)  # Exit successfully
            
    except Exception as e:
        logger.error(f"Fatal error in alert check: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
