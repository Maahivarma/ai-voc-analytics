"""
FastAPI backend for Voice of Customer Analytics.
Provides RESTful API endpoints for sentiment analysis and feedback management.

Endpoints:
- POST /analyze: Analyze customer feedback and store results
- GET /feedback: Retrieve all stored feedback
- GET /health: Health check endpoint
"""

from fastapi import FastAPI, HTTPException, status, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, validator
from typing import List, Optional, Dict
import uvicorn
from datetime import datetime
import logging

from backend.database import Database
from backend.sentiment import SentimentAnalyzer
from backend.topics import TopicModeler
from backend.alerts import AlertManager


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Voice of Customer Analytics API",
    description="AI-powered sentiment analysis for customer feedback",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware for cross-origin requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize services
try:
    db = Database()
    sentiment_analyzer = SentimentAnalyzer()
    topic_modeler = None  # Will be initialized on demand
    alert_manager = AlertManager(db, negative_threshold=0.4)  # 40% threshold
    logger.info("Services initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize services: {e}")
    raise


# Pydantic Models for Request/Response

class FeedbackRequest(BaseModel):
    """Request model for feedback analysis."""
    text: str = Field(
        ..., 
        description="Customer feedback text to analyze",
        min_length=1,
        max_length=10000,
        example="I love this product! It works perfectly."
    )
    source: Optional[str] = Field(
        None, 
        description="Source of feedback (e.g., Email, Survey, Review)",
        max_length=100,
        example="Email"
    )
    
    @validator('text')
    def validate_text(cls, v):
        """Validate that text is not empty or only whitespace."""
        if not v or not v.strip():
            raise ValueError('Feedback text cannot be empty or only whitespace')
        return v.strip()


class FeedbackResponse(BaseModel):
    """Response model for analyzed feedback."""
    id: int = Field(..., description="Unique feedback ID")
    text: str = Field(..., description="Original feedback text")
    source: Optional[str] = Field(None, description="Source of feedback")
    sentiment_label: str = Field(..., description="Sentiment label (positive/negative/neutral)")
    sentiment_score: float = Field(..., description="Sentiment score from -1 to 1")
    confidence_score: Optional[float] = Field(None, description="Confidence score from 0 to 1")
    timestamp: str = Field(..., description="Timestamp when feedback was stored")
    
    class Config:
        schema_extra = {
            "example": {
                "id": 1,
                "text": "I love this product!",
                "source": "Email",
                "sentiment_label": "positive",
                "sentiment_score": 0.95,
                "confidence_score": 0.98,
                "timestamp": "2024-01-15T10:30:00"
            }
        }


class FeedbackListResponse(BaseModel):
    """Response model for feedback list."""
    total: int = Field(..., description="Total number of feedback records")
    feedback: List[Dict] = Field(..., description="List of feedback records")


class BatchFeedbackRequest(BaseModel):
    texts: List[str] = Field(..., description="List of feedback texts")
    source: Optional[str] = Field(None, description="Source of feedback")


class TopicAnalysisRequest(BaseModel):
    texts: List[str] = Field(..., description="List of texts for topic modeling")
    min_topic_size: Optional[int] = Field(5, description="Minimum topic size")


class AlertResponse(BaseModel):
    id: int
    alert_type: str
    message: str
    severity: str
    feedback_id: Optional[int]
    resolved: bool
    created_at: str


# Exception Handlers

@app.exception_handler(ValueError)
async def value_error_handler(request, exc):
    """Handle validation errors."""
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={"error": "Validation Error", "detail": str(exc)}
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """Handle general exceptions."""
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"error": "Internal Server Error", "detail": "An unexpected error occurred"}
    )


# API Endpoints

@app.get("/", tags=["Root"])
async def root():
    """
    Root endpoint providing API information.
    """
    return {
        "message": "Voice of Customer Analytics API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "analyze": "POST /analyze",
            "feedback": "GET /feedback"
        },
        "documentation": "/docs"
    }


@app.get("/health", tags=["Health"], status_code=status.HTTP_200_OK)
async def health():
    """
    Health check endpoint.
    Verifies that all services are operational.
    
    Returns:
        Health status of the API and its services
    """
    try:
        # Check database connection
        db_status = "connected"
        try:
            db.get_feedback_count()
        except Exception as e:
            logger.warning(f"Database health check failed: {e}")
            db_status = "disconnected"
        
        # Check sentiment analyzer
        analyzer_status = "ready"
        try:
            if sentiment_analyzer.classifier is None:
                analyzer_status = "not_initialized"
        except Exception as e:
            logger.warning(f"Sentiment analyzer health check failed: {e}")
            analyzer_status = "error"
        
        overall_status = "healthy" if db_status == "connected" and analyzer_status == "ready" else "degraded"
        
        return {
            "status": overall_status,
            "timestamp": datetime.now().isoformat(),
            "services": {
                "database": db_status,
                "sentiment_analyzer": analyzer_status
            }
        }
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "status": "unhealthy",
                "timestamp": datetime.now().isoformat(),
                "error": str(e)
            }
        )


@app.post(
    "/analyze",
    response_model=FeedbackResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Analysis"],
    summary="Analyze customer feedback",
    description="Accepts customer feedback text, performs sentiment analysis, stores the result in the database, and returns the sentiment label and score."
)
async def analyze_feedback(request: FeedbackRequest):
    """
    Analyze customer feedback sentiment and store results.
    
    This endpoint:
    1. Accepts customer feedback text
    2. Performs sentiment analysis using AI models
    3. Stores the result in the database
    4. Returns sentiment label and score
    
    Args:
        request: FeedbackRequest containing text and optional source
        
    Returns:
        FeedbackResponse with analysis results
        
    Raises:
        HTTPException: If analysis or storage fails
    """
    try:
        # Validate input
        if not request.text or len(request.text.strip()) == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Feedback text cannot be empty"
            )
        
        logger.info(f"Analyzing feedback: {request.text[:50]}...")
        
        # Perform sentiment analysis
        try:
            sentiment_result = sentiment_analyzer.analyze(request.text)
        except Exception as e:
            logger.error(f"Sentiment analysis failed: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to analyze sentiment: {str(e)}"
            )
        
        # Validate sentiment result
        if not sentiment_result or "label" not in sentiment_result:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Invalid sentiment analysis result"
            )
        
        # Store in database
        try:
            # Get sentiment label (should be lowercase: "positive", "negative", or "neutral")
            stored_label = sentiment_result["label"]
            stored_score = sentiment_result["score"]
            stored_confidence = sentiment_result.get("confidence", 0.0)
            
            # Debug: Log what we're storing
            logger.info(f"Storing sentiment - label: '{stored_label}', score: {stored_score:.4f}, confidence: {stored_confidence:.4f}")
            
            feedback_id = db.insert_feedback(
                text=request.text,
                source=request.source,
                sentiment_label=stored_label,  # Store exactly as returned (lowercase)
                sentiment_score=stored_score,
                confidence_score=stored_confidence,
                language_code=sentiment_result.get("language_code"),
                language_name=sentiment_result.get("language_name")
            )
            logger.info(f"Feedback stored with ID: {feedback_id}, sentiment_label: '{stored_label}'")
        except ValueError as e:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(e)
            )
        except Exception as e:
            logger.error(f"Database error: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to store feedback: {str(e)}"
            )
        
        # Retrieve stored feedback
        try:
            feedback_list = db.get_feedback(feedback_id=feedback_id)
            if not feedback_list:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Feedback with ID {feedback_id} not found after insertion"
                )
            feedback = feedback_list[0]
        except Exception as e:
            logger.error(f"Error retrieving stored feedback: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to retrieve stored feedback: {str(e)}"
            )
        
        # Return response
        return FeedbackResponse(
            id=feedback["id"],
            text=feedback["text"],
            source=feedback.get("source"),
            sentiment_label=feedback["sentiment_label"],
            sentiment_score=feedback["sentiment_score"],
            confidence_score=feedback.get("confidence_score"),
            timestamp=feedback["created_at"]
        )
        
    except HTTPException:
        # Re-raise HTTP exceptions
        raise
    except Exception as e:
        logger.error(f"Unexpected error in analyze_feedback: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An unexpected error occurred: {str(e)}"
        )


@app.post("/analyze/batch")
async def analyze_batch_feedback(request: BatchFeedbackRequest):
    """
    Analyze sentiment for multiple feedback texts.
    """
    try:
        results = []
        
        for text in request.texts:
            sentiment_result = sentiment_analyzer.analyze(text)
            
            feedback_id = db.insert_feedback(
                text=text,
                source=request.source,
                sentiment_label=sentiment_result["label"],
                sentiment_score=sentiment_result["score"],
                confidence_score=sentiment_result.get("confidence", 0.0),
                language_code=sentiment_result.get("language_code"),
                language_name=sentiment_result.get("language_name")
            )
            
            results.append({
                "id": feedback_id,
                "text": text,
                "sentiment_label": sentiment_result["label"],
                "sentiment_score": sentiment_result["score"]
            })
        
        return {
            "total": len(results),
            "results": results
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error analyzing batch: {str(e)}")


@app.post("/topics/analyze")
async def analyze_topics(request: TopicAnalysisRequest):
    """
    Perform topic modeling on a collection of texts.
    """
    global topic_modeler
    
    try:
        if topic_modeler is None:
            topic_modeler = TopicModeler(min_topic_size=request.min_topic_size or 5)
        
        # Fit the model
        topic_results = topic_modeler.fit(request.texts)
        
        # Get topic assignments for each text
        topic_assignments = topic_modeler.get_topics_for_texts(request.texts)
        
        return {
            "n_topics": topic_results["n_topics"],
            "topic_info": topic_results["topic_info"],
            "assignments": topic_assignments
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error analyzing topics: {str(e)}")


@app.get("/topics")
async def get_topics(
    limit: int = Query(100, ge=1, le=1000, description="Maximum number of feedback records to analyze"),
    min_feedback: int = Query(3, ge=3, description="Minimum number of feedback records required")
):
    """
    Get customer issue topics by analyzing feedback from database.
    
    Fetches feedback texts from the database, performs topic modeling,
    and returns detected topics with keywords.
    
    Args:
        limit: Maximum number of feedback records to analyze (default: 100)
        min_feedback: Minimum number of feedback records required (default: 3)
        
    Returns:
        Dictionary containing:
            - topics: List of detected topics with keywords
            - total_topics: Number of topics found
            - total_feedback: Number of feedback records analyzed
            - method: Topic modeling method used ("tfidf")
    """
    try:
        # Fetch feedback from database
        feedback_list = db.get_feedback(limit=limit)
        
        if not feedback_list:
            return {
                "topics": [],
                "total_topics": 0,
                "total_feedback": 0,
                "message": "No feedback data available in database"
            }
        
        # Extract text from feedback
        feedback_texts = [f.get("text", "").strip() for f in feedback_list if f.get("text")]
        feedback_texts = [text for text in feedback_texts if text]  # Filter empty texts
        
        if len(feedback_texts) < min_feedback:
            return {
                "topics": [],
                "total_topics": 0,
                "total_feedback": len(feedback_texts),
                "message": f"Insufficient feedback data. Need at least {min_feedback} feedback records, found {len(feedback_texts)}"
            }
        
        logger.info(f"Performing topic modeling on {len(feedback_texts)} feedback texts...")
        
        # Initialize topic modeler if needed
        global topic_modeler
        if topic_modeler is None:
            topic_modeler = TopicModeler()
        
        # Perform topic modeling
        topic_results = topic_modeler.fit(feedback_texts)
        
        if topic_results.get("n_topics", 0) == 0:
            return {
                "topics": [],
                "total_topics": 0,
                "total_feedback": len(feedback_texts),
                "message": topic_results.get("message", "No topics detected"),
                "method": topic_results.get("method", "unknown")
            }
        
        # Format topics for response
        topics_list = []
        topic_info = topic_results.get("topic_info", {})
        
        for topic_id, topic_data in sorted(topic_info.items(), key=lambda x: x[1].get("count", 0), reverse=True):
            topics_list.append({
                "topic_id": topic_data.get("topic_id"),
                "name": topic_data.get("name", f"Topic {topic_id}"),
                "summary": topic_data.get("summary", ""),
                "keywords": topic_data.get("keywords", []),
                "top_keywords": topic_data.get("top_keywords", []),
                "count": topic_data.get("count", 0),
                "sample_texts": topic_data.get("sample_texts", [])
            })
        
        return {
            "topics": topics_list,
            "total_topics": len(topics_list),
            "total_feedback": len(feedback_texts),
            "method": topic_results.get("method", "unknown")
        }
        
    except Exception as e:
        logger.error(f"Error getting topics: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error performing topic modeling: {str(e)}"
        )


@app.get(
    "/feedback",
    response_model=FeedbackListResponse,
    status_code=status.HTTP_200_OK,
    tags=["Feedback"],
    summary="Get all stored feedback",
    description="Retrieves all stored feedback records from the database with optional pagination."
)
async def get_feedback(
    limit: int = Query(100, ge=1, le=1000, description="Maximum number of records to return"),
    offset: int = Query(0, ge=0, description="Number of records to skip"),
    sentiment_label: Optional[str] = Query(None, description="Filter by sentiment label (positive/negative/neutral)")
):
    """
    Retrieve all stored feedback from the database.
    
    Supports pagination and optional filtering by sentiment label.
    
    Args:
        limit: Maximum number of records to return (1-1000, default: 100)
        offset: Number of records to skip for pagination (default: 0)
        sentiment_label: Optional filter by sentiment label
        
    Returns:
        FeedbackListResponse containing total count and list of feedback records
        
    Raises:
        HTTPException: If retrieval fails
    """
    try:
        # Validate parameters
        if limit < 1 or limit > 1000:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Limit must be between 1 and 1000"
            )
        
        if offset < 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Offset must be non-negative"
            )
        
        if sentiment_label and sentiment_label not in ["positive", "negative", "neutral"]:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Sentiment label must be one of: positive, negative, neutral"
            )
        
        # Retrieve feedback from database
        try:
            if sentiment_label:
                feedback = db.get_feedback(
                    sentiment_label=sentiment_label,
                    limit=limit,
                    offset=offset
                )
            else:
                feedback = db.get_feedback(limit=limit, offset=offset)
            
            total_count = db.get_feedback_count(sentiment_label=sentiment_label) if sentiment_label else db.get_feedback_count()
            
        except Exception as e:
            logger.error(f"Database error retrieving feedback: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to retrieve feedback: {str(e)}"
            )
        
        return FeedbackListResponse(
            total=total_count,
            feedback=feedback
        )
        
    except HTTPException:
        # Re-raise HTTP exceptions
        raise
    except Exception as e:
        logger.error(f"Unexpected error in get_feedback: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An unexpected error occurred: {str(e)}"
        )


@app.get("/feedback/{feedback_id}")
async def get_feedback_by_id(feedback_id: int):
    """Get specific feedback by ID."""
    try:
        feedback = db.get_feedback(feedback_id=feedback_id)
        if not feedback:
            raise HTTPException(status_code=404, detail="Feedback not found")
        
        # Get topics for this feedback
        topics = db.get_topics_for_feedback(feedback_id)
        
        return {
            "feedback": feedback[0],
            "topics": topics
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting feedback: {str(e)}")


@app.get("/stats")
async def get_stats(days: int = 30):
    """Get sentiment statistics."""
    try:
        stats = db.get_sentiment_stats(days=days)
        return {
            "period_days": days,
            "statistics": stats
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting stats: {str(e)}")


@app.get("/alerts/status", tags=["Alerts"], status_code=status.HTTP_200_OK)
async def get_alert_status(
    days: int = Query(1, ge=1, le=30, description="Number of recent days to analyze")
):
    """
    Get current negative sentiment alert status.
    
    Analyzes recent feedback from the database and returns whether an alert is active
    based on the negative sentiment threshold (40%).
    
    Args:
        days: Number of recent days to analyze (default: 1, max: 30)
        
    Returns:
        Dictionary containing:
            - alert_active: Boolean indicating if alert is active
            - alert_message: Alert message if active, None otherwise
            - negative_percentage: Percentage of negative sentiment
            - threshold: Threshold percentage (40%)
            - total_feedback: Total number of feedback records analyzed
            - negative_count: Number of negative feedback records
    """
    try:
        alert_status = alert_manager.get_current_alert_status(days=days)
        
        return {
            "alert_active": alert_status.get("alert_active", False),
            "alert_message": alert_status.get("alert_message"),
            "negative_percentage": alert_status.get("negative_percentage", 0.0),
            "threshold": alert_status.get("threshold", 40.0),
            "total_feedback": alert_status.get("total_feedback", 0),
            "negative_count": alert_status.get("negative_count", 0),
            "positive_count": alert_status.get("positive_count", 0),
            "neutral_count": alert_status.get("neutral_count", 0)
        }
        
    except Exception as e:
        logger.error(f"Error getting alert status: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error getting alert status: {str(e)}"
        )


@app.get("/alerts", tags=["Alerts"], status_code=status.HTTP_200_OK)
async def get_alerts(
    days: int = Query(1, ge=1, le=30, description="Number of recent days to analyze")
):
    """
    Get current negative sentiment alert status.
    
    Analyzes recent feedback from the database and returns whether an alert is active
    based on the negative sentiment threshold (40%).
    
    Args:
        days: Number of recent days to analyze (default: 1, max: 30)
        
    Returns:
        Dictionary containing:
            - alert_active: Boolean indicating if alert is active
            - alert_message: Alert message if active, None otherwise
            - negative_percentage: Percentage of negative sentiment
            - threshold: Threshold percentage (40%)
            - total_feedback: Total number of feedback records analyzed
            - negative_count: Number of negative feedback records
    """
    try:
        alert_status = alert_manager.get_current_alert_status(days=days)
        
        return {
            "alert_active": alert_status.get("alert_active", False),
            "alert_message": alert_status.get("alert_message"),
            "negative_percentage": alert_status.get("negative_percentage", 0.0),
            "threshold": alert_status.get("threshold", 40.0),
            "total_feedback": alert_status.get("total_feedback", 0),
            "negative_count": alert_status.get("negative_count", 0)
        }
        
    except Exception as e:
        logger.error(f"Error getting alerts: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error getting alert status: {str(e)}"
        )


@app.get("/alerts/history", response_model=List[AlertResponse])
async def get_alerts_history(unresolved_only: bool = True):
    """Get alerts from database."""
    try:
        alerts = db.get_alerts(unresolved_only=unresolved_only)
        return [
            AlertResponse(
                id=alert["id"],
                alert_type=alert["alert_type"],
                message=alert["message"],
                severity=alert["severity"],
                feedback_id=alert.get("feedback_id"),
                resolved=bool(alert["resolved"]),
                created_at=alert["created_at"]
            )
            for alert in alerts
        ]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting alerts: {str(e)}")


@app.post("/alerts/{alert_id}/resolve")
async def resolve_alert(alert_id: int):
    """Mark an alert as resolved."""
    try:
        db.resolve_alert(alert_id)
        return {"message": "Alert resolved", "alert_id": alert_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error resolving alert: {str(e)}")


@app.get("/alerts/summary")
async def get_alert_summary():
    """Get alert summary."""
    try:
        summary = alert_manager.get_alert_summary()
        return summary
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting alert summary: {str(e)}")


@app.post("/alerts/check")
async def run_alert_checks(days: int = 1):
    """Run periodic alert checks."""
    try:
        alerts_created = alert_manager.run_periodic_checks(days=days)
        return {
            "message": "Alert checks completed",
            "alerts_created": len(alerts_created),
            "alert_ids": alerts_created
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error running alert checks: {str(e)}")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
