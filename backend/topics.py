"""
Topic modeling module using TF-IDF based keyword extraction.
Automatically detects customer issue topics from feedback texts.
Works on Windows without compilation issues.

Features:
- Accept list of feedback texts
- Extract topics using TF-IDF and clustering
- Return topic IDs and keywords
- Handle small datasets gracefully
"""

from typing import List, Dict, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Import TF-IDF dependencies (scikit-learn - works on Windows)
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.cluster import KMeans
    import numpy as np
    TFIDF_AVAILABLE = True
except ImportError as e:
    logger.error(f"TF-IDF dependencies not available: {e}")
    TFIDF_AVAILABLE = False


class TopicModeler:
    """
    Topic modeling using TF-IDF for customer feedback analysis.
    
    Features:
    - Accept list of feedback texts
    - Automatically detect customer issue topics
    - Return topic IDs and keywords
    - Handle small datasets gracefully
    """
    
    def __init__(self, min_topic_size: Optional[int] = None, n_topics: Optional[int] = None):
        """
        Initialize topic modeler.
        
        Args:
            min_topic_size: Minimum size of topics (not used in TF-IDF, kept for compatibility)
            n_topics: Number of topics to extract (None for automatic)
        """
        self.min_topic_size = min_topic_size
        self.n_topics = n_topics
        self.vectorizer = None
        self.kmeans = None
        self.is_fitted = False
        self.topic_info_cache = {}
    
    def _calculate_n_topics(self, num_texts: int) -> int:
        """
        Calculate adaptive number of topics based on dataset size.
        
        Args:
            num_texts: Number of texts in the dataset
            
        Returns:
            Number of topics to extract
        """
        if self.n_topics is not None:
            return min(self.n_topics, num_texts)
        
        # Adaptive topic count
        if num_texts < 5:
            return 1
        elif num_texts < 10:
            return 2
        elif num_texts < 30:
            return min(3, num_texts // 3)
        elif num_texts < 100:
            return min(5, max(3, num_texts // 10))
        else:
            return min(10, max(5, num_texts // 15))
    
    def _generate_topic_summary(self, topic_id: int, keywords: List[str], sample_texts: List[str]) -> str:
        """
        Generate a readable summary/name for a topic based on keywords.
        
        Args:
            topic_id: Topic ID
            keywords: Top keywords for the topic
            sample_texts: Sample texts belonging to this topic
            
        Returns:
            Readable topic summary/name
        """
        if not keywords:
            return f"Topic {topic_id}"
        
        # Use top 3 keywords to create a summary
        top_keywords = keywords[:3]
        keyword_str = " & ".join([kw.capitalize() for kw in top_keywords])
        
        # If we have sample texts, try to extract common phrases
        if sample_texts and len(sample_texts) > 0:
            # Look for common issue-related words
            issue_indicators = [
                'problem', 'issue', 'error', 'bug', 'broken', 'not working',
                'slow', 'difficult', 'confusing', 'disappointed', 'refund',
                'cancel', 'poor', 'terrible', 'bad', 'awful'
            ]
            
            # Check if any issue indicators appear in sample texts
            for text in sample_texts[:3]:
                text_lower = text.lower()
                for indicator in issue_indicators:
                    if indicator in text_lower:
                        return f"{indicator.capitalize()} - {keyword_str}"
        
        return keyword_str
    
    def extract_topics(self, texts: List[str]) -> Dict:
        """
        Extract topics from a collection of feedback texts using TF-IDF.
        
        Args:
            texts: List of feedback texts to extract topics from
            
        Returns:
            Dictionary with topic information including:
                - topics: List of topic assignments for each text
                - topic_info: Dictionary with topic IDs, summaries, keywords, and counts
                - n_topics: Number of topics found
                - total_texts: Total number of texts analyzed
                - method: Method used ("tfidf")
        """
        if not TFIDF_AVAILABLE:
            logger.error("TF-IDF dependencies not available")
            return {
                "topics": [],
                "topic_info": {},
                "n_topics": 0,
                "total_texts": 0,
                "method": "tfidf",
                "error": "TF-IDF dependencies not available",
                "message": "Topic modeling dependencies not available"
            }
        
        if not texts:
            logger.warning("Empty text list provided")
            return {
                "topics": [],
                "topic_info": {},
                "n_topics": 0,
                "total_texts": 0,
                "method": "tfidf",
                "message": "No texts provided for topic modeling"
            }
        
        # Filter out empty texts
        texts = [text.strip() for text in texts if text and text.strip()]
        
        if not texts:
            logger.warning("No valid texts after filtering")
            return {
                "topics": [],
                "topic_info": {},
                "n_topics": 0,
                "total_texts": 0,
                "method": "tfidf",
                "message": "No valid texts found"
            }
        
        num_texts = len(texts)
        
        # Handle very small datasets
        if num_texts < 3:
            logger.warning(f"Dataset too small ({num_texts} texts). Need at least 3 texts.")
            return {
                "topics": [-1] * num_texts,
                "topic_info": {},
                "n_topics": 0,
                "total_texts": num_texts,
                "method": "tfidf",
                "message": f"Dataset too small ({num_texts} texts). Need at least 3 texts for topic modeling."
            }
        
        try:
            logger.info(f"Extracting topics from {num_texts} texts using TF-IDF...")
            
            # Calculate number of topics
            n_topics = self._calculate_n_topics(num_texts)
            logger.info(f"Using {n_topics} topics for {num_texts} texts")
            
            # Vectorize texts using TF-IDF
            self.vectorizer = TfidfVectorizer(
                max_features=100,
                stop_words='english',
                ngram_range=(1, 2),
                min_df=1,
                max_df=0.95
            )
            
            tfidf_matrix = self.vectorizer.fit_transform(texts)
            feature_names = self.vectorizer.get_feature_names_out()
            
            # Cluster using KMeans
            self.kmeans = KMeans(n_clusters=n_topics, random_state=42, n_init=10)
            topic_assignments = self.kmeans.fit_predict(tfidf_matrix)
            
            # Build topic info dictionary
            topics_dict = {}
            topic_texts_map = {}
            
            # Group texts by topic
            for topic_id, text in zip(topic_assignments, texts):
                if topic_id not in topic_texts_map:
                    topic_texts_map[topic_id] = []
                if len(topic_texts_map[topic_id]) < 3:
                    topic_texts_map[topic_id].append(text)
            
            # Extract keywords for each topic
            for topic_id in range(n_topics):
                # Get cluster center
                cluster_center = self.kmeans.cluster_centers_[topic_id]
                
                # Get top words for this topic (highest TF-IDF scores)
                top_indices = cluster_center.argsort()[-10:][::-1]
                keywords = [feature_names[idx] for idx in top_indices if cluster_center[idx] > 0]
                
                # Count texts in this topic
                count = sum(1 for t in topic_assignments if t == topic_id)
                
                if count > 0:
                    sample_texts = topic_texts_map.get(topic_id, [])
                    summary = self._generate_topic_summary(topic_id, keywords, sample_texts)
                    
                    topics_dict[topic_id] = {
                        "topic_id": topic_id,
                        "count": count,
                        "name": f"Topic {topic_id}",
                        "summary": summary,
                        "keywords": keywords[:10],
                        "top_keywords": keywords[:5],
                        "sample_texts": sample_texts[:2]
                    }
            
            logger.info(f"Found {len(topics_dict)} topics from {num_texts} texts")
            self.is_fitted = True
            self.topic_info_cache = topics_dict
            
            return {
                "topics": topic_assignments.tolist(),
                "probabilities": None,
                "topic_info": topics_dict,
                "n_topics": len(topics_dict),
                "total_texts": num_texts,
                "method": "tfidf"
            }
            
        except Exception as e:
            logger.error(f"Error extracting topics: {e}", exc_info=True)
            return {
                "topics": [],
                "topic_info": {},
                "n_topics": 0,
                "total_texts": num_texts,
                "method": "tfidf",
                "error": str(e),
                "message": f"Error during topic extraction: {str(e)}"
            }
    
    def fit(self, texts: List[str]) -> Dict:
        """
        Fit the topic model on a collection of feedback texts.
        Alias for extract_topics for backward compatibility.
        
        Args:
            texts: List of feedback texts to model topics from
            
        Returns:
            Dictionary with topic information (same as extract_topics)
        """
        return self.extract_topics(texts)
    
    def get_topic_info(self) -> Dict:
        """
        Get information about all topics with readable summaries.
        
        Returns:
            Dictionary mapping topic_id to topic information including:
                - count: Number of texts in this topic
                - name: Topic name
                - summary: Readable topic summary
                - keywords: List of top keywords
        """
        if not self.is_fitted:
            return {}
        
        return self.topic_info_cache.copy()
    
    def get_topics_for_texts(self, texts: List[str]) -> List[Dict]:
        """
        Get topic assignments for a list of texts with readable summaries.
        
        Args:
            texts: List of texts
            
        Returns:
            List of topic assignments with summaries
        """
        if not self.is_fitted or self.vectorizer is None or self.kmeans is None:
            return [{
                "topic_id": -1,
                "topic_name": "No model",
                "topic_summary": "Model not fitted",
                "probability": 0.0
            } for _ in texts]
        
        try:
            # Transform texts using fitted vectorizer
            tfidf_matrix = self.vectorizer.transform(texts)
            topic_assignments = self.kmeans.predict(tfidf_matrix)
            
            results = []
            topic_info = self.get_topic_info()
            
            for topic_id in topic_assignments:
                if topic_id in topic_info:
                    topic_data = topic_info[topic_id]
                    topic_name = topic_data.get("name", f"Topic {topic_id}")
                    topic_summary = topic_data.get("summary", topic_name)
                else:
                    topic_name = f"Topic {topic_id}"
                    topic_summary = "No clear topic assignment"
                
                results.append({
                    "topic_id": int(topic_id),
                    "topic_name": topic_name,
                    "topic_summary": topic_summary,
                    "probability": 1.0  # KMeans doesn't provide probabilities
                })
            
            return results
            
        except Exception as e:
            logger.error(f"Error getting topics for texts: {e}")
            return [{
                "topic_id": -1,
                "topic_name": "Error",
                "topic_summary": f"Error: {str(e)}",
                "probability": 0.0
            } for _ in texts]
