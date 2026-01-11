"""
Sentiment analysis module using HuggingFace Transformers.
Windows-stable implementation using DistilBERT model.

Model: distilbert-base-uncased-finetuned-sst-2-english
Outputs: POSITIVE, NEGATIVE
Neutral logic: confidence < 0.60 → "neutral", else map POSITIVE→"positive", NEGATIVE→"negative"
"""

from typing import Dict, List, Optional, Union
from transformers import pipeline
import torch
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SentimentAnalyzer:
    """
    Sentiment analysis using HuggingFace DistilBERT model.
    
    Uses distilbert-base-uncased-finetuned-sst-2-english which returns:
    - POSITIVE: Positive sentiment
    - NEGATIVE: Negative sentiment
    
    Neutral sentiment is derived when confidence < 0.60
    """
    
    def __init__(self, model_name: Optional[str] = None, confidence_threshold: float = 0.60):
        """
        Initialize sentiment analyzer with HuggingFace pipeline.
        
        Args:
            model_name: HuggingFace model identifier (defaults to distilbert-base-uncased-finetuned-sst-2-english)
            confidence_threshold: Minimum confidence to classify as positive/negative (default: 0.60)
        """
        self.model_name = model_name or "distilbert-base-uncased-finetuned-sst-2-english"
        self.confidence_threshold = confidence_threshold
        self.device = 0 if torch.cuda.is_available() else -1
        self.classifier = None
        self._load_model()
    
    def _load_model(self):
        """Load the sentiment analysis model using HuggingFace pipeline."""
        try:
            logger.info(f"Loading sentiment model: {self.model_name}")
            self.classifier = pipeline(
                task="sentiment-analysis",
                model=self.model_name,
                device=self.device
            )
            logger.info(f"Model {self.model_name} loaded successfully")
            
            # Test model output format
            try:
                test_result = self.classifier("test")
                logger.info(f"Model test output: {test_result}")
            except Exception as e:
                logger.warning(f"Could not test model: {e}")
                
        except Exception as e:
            logger.error(f"Error loading model {self.model_name}: {e}", exc_info=True)
            raise RuntimeError(f"Failed to load sentiment analysis model: {e}")
    
    def analyze(self, text: str) -> Dict[str, Union[str, float]]:
        """
        Analyze sentiment of customer feedback text.
        
        Args:
            text: Input text to analyze
            
        Returns:
            Dictionary containing:
                - label: "positive", "negative", or "neutral" (lowercase)
                - score: Sentiment score from -1 (very negative) to 1 (very positive)
                - confidence: Confidence score from 0 to 1
        """
        # Handle empty or invalid input
        if not isinstance(text, str):
            logger.warning(f"Invalid input type: {type(text)}, expected str")
            return self._default_result()
        
        if not text or not text.strip():
            logger.debug("Empty or whitespace-only input received")
            return self._default_result()
        
        # Ensure classifier is loaded
        if self.classifier is None:
            logger.error("Classifier not initialized")
            return self._default_result()
        
        try:
            # Truncate very long texts
            max_length = 512
            original_length = len(text)
            if original_length > max_length:
                text = text[:max_length]
                logger.warning(f"Text truncated from {original_length} to {max_length} characters")
            
            # Call HuggingFace pipeline
            results = self.classifier(text)
            
            # Extract sentiment from results
            # Pipeline returns: [{'label': 'POSITIVE', 'score': 0.9998}] or [{'label': 'NEGATIVE', 'score': 0.9998}]
            if isinstance(results, list) and len(results) > 0:
                result = results[0]
            elif isinstance(results, dict):
                result = results
            else:
                logger.error(f"Unexpected result format: {type(results)}, value: {results}")
                return self._default_result()
            
            raw_label = result.get('label', '').upper()
            confidence = float(result.get('score', 0.0))
            
            # Apply neutral logic: if confidence < threshold, return neutral
            if confidence < self.confidence_threshold:
                sentiment_label = "neutral"
                score = 0.0
            else:
                # Map POSITIVE → "positive", NEGATIVE → "negative"
                if raw_label == "POSITIVE":
                    sentiment_label = "positive"
                    score = confidence  # Positive: +confidence (0 to 1)
                elif raw_label == "NEGATIVE":
                    sentiment_label = "negative"
                    score = -confidence  # Negative: -confidence (-1 to 0)
                else:
                    logger.warning(f"Unknown label '{raw_label}', defaulting to neutral")
                    sentiment_label = "neutral"
                    score = 0.0
            
            logger.info(f"Sentiment analysis: label='{sentiment_label}', score={score:.4f}, confidence={confidence:.4f}")
            
            return {
                "label": sentiment_label,  # lowercase: "positive", "negative", or "neutral"
                "score": round(score, 4),
                "confidence": round(confidence, 4)
            }
            
        except Exception as e:
            logger.error(f"Error analyzing sentiment for text '{text[:50]}...': {e}", exc_info=True)
            return self._default_result()
    
    def _default_result(self) -> Dict[str, Union[str, float]]:
        """Return default neutral result."""
        logger.debug("Returning default neutral result")
        return {
            "label": "neutral",  # lowercase
            "score": 0.0,
            "confidence": 0.0
        }
    
    def analyze_batch(self, texts: List[str]) -> List[Dict[str, Union[str, float]]]:
        """
        Analyze sentiment for multiple texts.
        
        Args:
            texts: List of texts to analyze
            
        Returns:
            List of sentiment analysis results
        """
        if not isinstance(texts, list):
            logger.warning(f"Invalid input type for batch analysis: {type(texts)}")
            return []
        
        results = []
        for i, text in enumerate(texts):
            try:
                result = self.analyze(text)
                results.append(result)
            except Exception as e:
                logger.error(f"Error analyzing text at index {i}: {e}")
                results.append(self._default_result())
        
        return results
    
    def get_sentiment_distribution(self, texts: List[str]) -> Dict:
        """
        Get sentiment distribution for a list of texts.
        
        Args:
            texts: List of texts to analyze
            
        Returns:
            Dictionary with sentiment counts, percentages, and average score
        """
        results = self.analyze_batch(texts)
        
        total = len(results)
        positive = sum(1 for r in results if r.get('label') == 'positive')
        negative = sum(1 for r in results if r.get('label') == 'negative')
        neutral = sum(1 for r in results if r.get('label') == 'neutral')
        
        avg_score = sum(r.get('score', 0) for r in results) / total if total > 0 else 0.0
        
        return {
            "total": total,
            "positive": positive,
            "negative": negative,
            "neutral": neutral,
            "positive_pct": (positive / total * 100) if total > 0 else 0.0,
            "negative_pct": (negative / total * 100) if total > 0 else 0.0,
            "neutral_pct": (neutral / total * 100) if total > 0 else 0.0,
            "avg_score": avg_score
        }
