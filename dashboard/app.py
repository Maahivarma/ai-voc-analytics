"""
Streamlit dashboard for Voice of Customer Analytics.
Business-friendly dashboard displaying feedback analytics and sentiment insights.

Features:
- Display total feedback count
- Show sentiment distribution chart
- Display recent feedback table
- Highlight negative sentiment alerts
- Clean, business-friendly UI
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import requests
import json
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuration
API_BASE_URL = "http://localhost:8000"

# Page configuration
st.set_page_config(
    page_title="Voice of Customer Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for business-friendly UI
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        margin-bottom: 1.5rem;
        padding-bottom: 0.5rem;
        border-bottom: 3px solid #1f77b4;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1.5rem;
        border-radius: 8px;
        margin: 0.5rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .alert-high {
        background-color: #ffebee;
        border-left: 5px solid #f44336;
        padding: 1.2rem;
        margin: 1rem 0;
        border-radius: 4px;
        box-shadow: 0 2px 4px rgba(244, 67, 54, 0.2);
    }
    .alert-medium {
        background-color: #fff3e0;
        border-left: 5px solid #ff9800;
        padding: 1.2rem;
        margin: 1rem 0;
        border-radius: 4px;
    }
    .negative-feedback {
        background-color: #ffebee !important;
        border-left: 4px solid #f44336;
    }
    .positive-feedback {
        background-color: #e8f5e9 !important;
    }
    .neutral-feedback {
        background-color: #fff9c4 !important;
    }
    .stDataFrame {
        border-radius: 8px;
        overflow: hidden;
    }
    </style>
""", unsafe_allow_html=True)


def check_api_status() -> bool:
    """Check if API is available."""
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=2)
        return response.status_code == 200
    except:
        return False


@st.cache_data(ttl=60)
def fetch_data(endpoint: str):
    """Fetch data from API with caching."""
    try:
        response = requests.get(f"{API_BASE_URL}{endpoint}", timeout=5)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        logger.error(f"Error fetching data: {e}")
        return None


def post_data(endpoint: str, data: dict, raise_on_error: bool = False):
    """
    Post data to API with enhanced error handling.
    
    Args:
        endpoint: API endpoint path
        data: Request payload as dictionary
        raise_on_error: If True, raises exceptions. If False, returns None on error (backward compatible)
    
    Returns:
        JSON response on success, None on error (if raise_on_error=False), or raises exception (if raise_on_error=True)
    """
    try:
        response = requests.post(f"{API_BASE_URL}{endpoint}", json=data, timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.ConnectionError as e:
        logger.error(f"Connection error: Cannot connect to {API_BASE_URL}")
        if raise_on_error:
            raise
        return None
    except requests.exceptions.Timeout as e:
        logger.error(f"Timeout error: Request to {API_BASE_URL}{endpoint} timed out")
        if raise_on_error:
            raise
        return None
    except requests.exceptions.HTTPError as e:
        logger.error(f"HTTP error {e.response.status_code}: {e.response.text}")
        if raise_on_error:
            try:
                error_detail = e.response.json().get("detail", str(e))
                raise requests.exceptions.RequestException(f"API Error: {error_detail}")
            except:
                raise requests.exceptions.RequestException(f"HTTP {e.response.status_code}: {str(e)}")
        return None
    except requests.exceptions.RequestException as e:
        logger.error(f"Request error: {e}")
        if raise_on_error:
            raise
        return None


def main():
    """Main dashboard application."""
    
    # Header
    st.markdown('<div class="main-header">📊 Voice of Customer Analytics</div>', 
                unsafe_allow_html=True)
    
    # Sidebar with refresh and settings
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # API Status
        st.subheader("Connection Status")
        api_status = check_api_status()
        if api_status:
            st.success("✅ API Connected")
        else:
            st.error("❌ API Offline")
            st.info("Make sure the FastAPI server is running on port 8000")
            st.stop()
        
        st.divider()
        
        # Refresh button
        if st.button("🔄 Refresh Data", type="primary", use_container_width=True):
            st.cache_data.clear()
            st.rerun()
        
        st.divider()
        
        # Time period selector
        st.subheader("Time Period")
        days = st.selectbox(
            "Select period",
            [1, 7, 30, 90],
            index=2,
            format_func=lambda x: f"Last {x} days"
        )
        
        st.divider()
        
        # Footer
        st.markdown("---")
        st.caption("Voice of Customer Analytics Dashboard")
        st.caption(f"Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    
    # Main dashboard
    show_dashboard(days)


def show_dashboard(days: int = 30):
    """
    Main dashboard view with business-friendly UI.
    
    Features:
    - Direct feedback input and analysis
    - Display total feedback count
    - Show sentiment distribution chart
    - Display recent feedback table
    - Highlight negative sentiment alerts
    """
    
    # ========== ALERTS SECTION ==========
    st.subheader("🚨 Alerts")
    
    # Fetch alert status from API
    alert_status_data = fetch_data("/alerts?days=1")
    
    if alert_status_data:
        alert_active = alert_status_data.get("alert_active", False)
        alert_message = alert_status_data.get("alert_message")
        negative_percentage = alert_status_data.get("negative_percentage", 0.0)
        threshold = alert_status_data.get("threshold", 40.0)
        total_feedback = alert_status_data.get("total_feedback", 0)
        negative_count = alert_status_data.get("negative_count", 0)
        
        if alert_active:
            # Display red warning banner
            st.markdown(f"""
            <div style="background-color: #ffebee; border-left: 5px solid #f44336; padding: 1.5rem; 
                        margin: 1rem 0; border-radius: 8px; box-shadow: 0 2px 4px rgba(244, 67, 54, 0.2);">
                <h3 style="margin: 0 0 0.5rem 0; color: #c62828;">⚠️ Alert: High Negative Sentiment Detected</h3>
                <p style="margin: 0.5rem 0; color: #424242; font-size: 1.1rem;"><strong>{alert_message}</strong></p>
                <p style="margin: 0.5rem 0; color: #666;">
                    Negative Sentiment: <strong style="color: #c62828;">{negative_percentage:.1f}%</strong> 
                    (Threshold: {threshold:.1f}%) | 
                    Total Feedback: {total_feedback} | 
                    Negative Feedback: <strong style="color: #c62828;">{negative_count}</strong>
                </p>
                <p style="margin: 0.5rem 0 0 0; color: #666; font-style: italic;">
                    Action Required: Review recent customer feedback and take appropriate action.
                </p>
            </div>
            """, unsafe_allow_html=True)
        else:
            # Display green "All clear" status
            st.markdown(f"""
            <div style="background-color: #e8f5e9; border-left: 5px solid #4caf50; padding: 1.5rem; 
                        margin: 1rem 0; border-radius: 8px; box-shadow: 0 2px 4px rgba(76, 175, 80, 0.2);">
                <h3 style="margin: 0 0 0.5rem 0; color: #2e7d32;">✅ All Clear</h3>
                <p style="margin: 0.5rem 0; color: #424242; font-size: 1.1rem;">
                    <strong>No alerts active.</strong> Negative sentiment is within acceptable limits.
                </p>
                <p style="margin: 0.5rem 0; color: #666;">
                    Negative Sentiment: <strong style="color: #2e7d32;">{negative_percentage:.1f}%</strong> 
                    (Threshold: {threshold:.1f}%) | 
                    Total Feedback: {total_feedback} | 
                    Negative Feedback: {negative_count}
                </p>
            </div>
            """, unsafe_allow_html=True)
    else:
        # API connection error
        st.warning("⚠️ Unable to fetch alert status from API. Please check the connection.")
    
    st.divider()
    
    # ========== FEEDBACK INPUT SECTION ==========
    st.subheader("💬 Analyze Customer Feedback")
    
    with st.container():
        # Text area for customer feedback input
        feedback_text = st.text_area(
            "Enter Customer Feedback",
            height=120,
            placeholder="Type or paste customer feedback here...",
            help="Enter customer feedback text to analyze sentiment",
            key="feedback_input"
        )
        
        # Optional source input
        col1, col2 = st.columns([3, 1])
        with col1:
            source = st.text_input(
                "Source (optional)",
                placeholder="e.g., Email, Survey, Review",
                help="Optional source identifier for the feedback"
            )
        with col2:
            st.write("")  # Spacing for alignment
        
        # Analyze button
        analyze_button = st.button("Analyze Feedback", type="primary", use_container_width=True)
        
        # Handle analyze button
        if analyze_button:
            if not feedback_text or not feedback_text.strip():
                st.warning("⚠️ Please enter some feedback text to analyze.")
            else:
                with st.spinner("🔄 Analyzing sentiment..."):
                    # Prepare request data
                    request_data = {
                        "text": feedback_text.strip(),
                        "source": source.strip() if source else None
                    }
                    
                    # Call API with error handling
                    try:
                        result = post_data("/analyze", request_data, raise_on_error=True)
                        
                        if result:
                            st.success("✅ Analysis complete!")
                            
                            # Display results immediately
                            st.markdown("---")
                            st.markdown("### 📊 Analysis Results")
                            
                            # Create columns for displaying sentiment and confidence
                            col1, col2 = st.columns(2)
                            
                            with col1:
                                sentiment_label = result.get("sentiment_label", "unknown")
                                # Use exact lowercase match - no .upper() conversion
                                
                                # Color code based on sentiment (exact lowercase match)
                                if sentiment_label == "positive":
                                    display_label = "POSITIVE"  # Only for display
                                    st.markdown(f"""
                                    <div style="background-color: #e8f5e9; padding: 1.5rem; border-radius: 8px; 
                                                border-left: 5px solid #4caf50; box-shadow: 0 2px 4px rgba(76, 175, 80, 0.2);">
                                        <h3 style="margin: 0 0 0.5rem 0; color: #2e7d32;">Sentiment: {display_label}</h3>
                                        <p style="margin: 0; color: #666;">Positive feedback detected</p>
                                    </div>
                                    """, unsafe_allow_html=True)
                                elif sentiment_label == "negative":
                                    display_label = "NEGATIVE"  # Only for display
                                    st.markdown(f"""
                                    <div style="background-color: #ffebee; padding: 1.5rem; border-radius: 8px; 
                                                border-left: 5px solid #f44336; box-shadow: 0 2px 4px rgba(244, 67, 54, 0.2);">
                                        <h3 style="margin: 0 0 0.5rem 0; color: #c62828;">Sentiment: {display_label}</h3>
                                        <p style="margin: 0; color: #666;">Negative feedback detected</p>
                                    </div>
                                    """, unsafe_allow_html=True)
                                else:  # neutral or unknown
                                    display_label = "NEUTRAL"  # Only for display
                                    st.markdown(f"""
                                    <div style="background-color: #fff9c4; padding: 1.5rem; border-radius: 8px; 
                                                border-left: 5px solid #ff9800; box-shadow: 0 2px 4px rgba(255, 152, 0, 0.2);">
                                        <h3 style="margin: 0 0 0.5rem 0; color: #f57c00;">Sentiment: {display_label}</h3>
                                        <p style="margin: 0; color: #666;">Neutral feedback detected</p>
                                    </div>
                                    """, unsafe_allow_html=True)
                            
                            with col2:
                                confidence = result.get("confidence_score", 0.0)
                                sentiment_score = result.get("sentiment_score", 0.0)
                                
                                st.markdown(f"""
                                <div style="background-color: #f5f5f5; padding: 1.5rem; border-radius: 8px; 
                                            box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);">
                                    <h3 style="margin: 0 0 0.5rem 0; color: #424242;">Confidence Score</h3>
                                    <p style="margin: 0; font-size: 2rem; font-weight: bold; color: #1976d2;">
                                        {confidence:.1%}
                                    </p>
                                    <p style="margin: 0.5rem 0 0 0; color: #666; font-size: 0.9rem;">
                                        Sentiment Score: {sentiment_score:.3f}
                                    </p>
                                </div>
                                """, unsafe_allow_html=True)
                            
                            # Show additional details in expander
                            with st.expander("📋 View Full Details"):
                                st.json(result)
                            
                            # Automatically refresh dashboard metrics and charts
                            st.cache_data.clear()
                            st.info("🔄 Dashboard metrics and charts will refresh automatically...")
                            st.rerun()
                        else:
                            st.error("❌ Failed to analyze feedback. Please check the API connection.")
                    except requests.exceptions.ConnectionError:
                        st.error("❌ Cannot connect to API. Please ensure the FastAPI server is running on port 8000.")
                        st.info("💡 Tip: Start the backend server with: `uvicorn backend.main:app --reload`")
                    except requests.exceptions.Timeout:
                        st.error("⏱️ Request timed out. The server may be slow or overloaded. Please try again.")
                    except requests.exceptions.HTTPError as e:
                        try:
                            error_detail = e.response.json().get("detail", str(e))
                            st.error(f"❌ API Error: {error_detail}")
                        except:
                            st.error(f"❌ HTTP Error {e.response.status_code}: {str(e)}")
                    except requests.exceptions.RequestException as e:
                        st.error(f"❌ Error analyzing feedback: {str(e)}")
                    except Exception as e:
                        logger.error(f"Unexpected error: {e}", exc_info=True)
                        st.error(f"❌ An unexpected error occurred: {str(e)}")
    
    st.divider()
    
    # Fetch statistics
    stats_data = fetch_data(f"/stats?days={days}")
    
    if not stats_data:
        st.error("Unable to fetch data from API. Please check the connection.")
        return
    
    stats = stats_data.get("statistics", {})
    total = stats.get("total", 0)
    
    if total == 0:
        st.info("No feedback data available for the selected period.")
        st.info("Use the API to analyze some feedback first.")
        return
    
    # ========== KEY METRICS SECTION ==========
    st.subheader("📈 Key Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="Total Feedback",
            value=f"{total:,}",
            help="Total number of feedback records in the selected period"
        )
    
    with col2:
        positive = stats.get("positive", 0)
        positive_pct = (positive / total * 100) if total > 0 else 0
        st.metric(
            label="Positive Sentiment",
            value=f"{positive:,}",
            delta=f"{positive_pct:.1f}%",
            delta_color="normal",
            help="Number and percentage of positive feedback"
        )
    
    with col3:
        negative = stats.get("negative", 0)
        negative_pct = (negative / total * 100) if total > 0 else 0
        st.metric(
            label="Negative Sentiment",
            value=f"{negative:,}",
            delta=f"{negative_pct:.1f}%",
            delta_color="inverse",
            help="Number and percentage of negative feedback"
        )
    
    with col4:
        avg_score = stats.get("avg_score", 0.0)
        st.metric(
            label="Average Sentiment Score",
            value=f"{avg_score:.3f}",
            help="Average sentiment score from -1 (very negative) to 1 (very positive)"
        )
    
    st.divider()
    
    # ========== NEGATIVE SENTIMENT ALERTS ==========
    negative_pct = (negative / total * 100) if total > 0 else 0
    if negative_pct >= 40:
        st.markdown(f"""
        <div class="alert-high">
            <h3>⚠️ Alert: High Negative Sentiment Detected</h3>
            <p><strong>Negative sentiment is {negative_pct:.1f}%</strong> (Threshold: 40%)</p>
            <p>Total negative feedback: {negative:,} out of {total:,} total feedback</p>
            <p><em>Action Required: Review recent customer feedback and take appropriate action.</em></p>
        </div>
        """, unsafe_allow_html=True)
        st.divider()
    
    # ========== SENTIMENT DISTRIBUTION CHART ==========
    st.subheader("📊 Sentiment Distribution")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Pie chart
        sentiment_data = {
            "Sentiment": ["Positive", "Negative", "Neutral"],
            "Count": [
                stats.get("positive", 0),
                stats.get("negative", 0),
                stats.get("neutral", 0)
            ],
            "Percentage": [
                round((stats.get("positive", 0) / total * 100) if total > 0 else 0, 1),
                round((stats.get("negative", 0) / total * 100) if total > 0 else 0, 1),
                round((stats.get("neutral", 0) / total * 100) if total > 0 else 0, 1)
            ]
        }
        df_sentiment = pd.DataFrame(sentiment_data)
        
        fig_pie = px.pie(
            df_sentiment,
            values="Count",
            names="Sentiment",
            title="Sentiment Distribution",
            color="Sentiment",
            color_discrete_map={
                "Positive": "#4CAF50",
                "Negative": "#F44336",
                "Neutral": "#FF9800"
            },
            hole=0.4
        )
        fig_pie.update_traces(
            textposition='inside',
            textinfo='percent+label',
            hovertemplate='<b>%{label}</b><br>Count: %{value}<br>Percentage: %{percent}<extra></extra>'
        )
        fig_pie.update_layout(
            height=400,
            showlegend=True,
            font=dict(size=12)
        )
        st.plotly_chart(fig_pie, use_container_width=True)
    
    with col2:
        # Bar chart
        fig_bar = px.bar(
            df_sentiment,
            x="Sentiment",
            y="Count",
            color="Sentiment",
            color_discrete_map={
                "Positive": "#4CAF50",
                "Negative": "#F44336",
                "Neutral": "#FF9800"
            },
            text="Count",
            title="Sentiment Counts"
        )
        fig_bar.update_traces(texttemplate='%{text}', textposition='outside')
        fig_bar.update_layout(
            height=400,
            showlegend=False,
            xaxis_title="",
            yaxis_title="Count",
            font=dict(size=12)
        )
        st.plotly_chart(fig_bar, use_container_width=True)
        
        # Summary stats
        st.markdown("### Summary")
        st.markdown(f"**Positive:** {sentiment_data['Count'][0]} ({sentiment_data['Percentage'][0]}%)")
        st.markdown(f"**Negative:** {sentiment_data['Count'][1]} ({sentiment_data['Percentage'][1]}%)")
        st.markdown(f"**Neutral:** {sentiment_data['Count'][2]} ({sentiment_data['Percentage'][2]}%)")
    
    st.divider()
    
    # ========== RECENT FEEDBACK TABLE ==========
    st.subheader("📋 Recent Feedback")
    
    # Fetch recent feedback
    feedback_data = fetch_data("/feedback?limit=20")
    
    if feedback_data and feedback_data.get("feedback"):
        df_feedback = pd.DataFrame(feedback_data["feedback"])
        
        # Select and rename columns
        display_cols = ["id", "text", "sentiment_label", "sentiment_score", "created_at"]
        available_cols = [col for col in display_cols if col in df_feedback.columns]
        df_display = df_feedback[available_cols].copy()
        
        # Rename columns for display
        column_mapping = {
            "id": "ID",
            "text": "Feedback Text",
            "sentiment_label": "Sentiment",
            "sentiment_score": "Score",
            "created_at": "Date"
        }
        df_display.rename(columns=column_mapping, inplace=True)
        
        # Format date
        if "Date" in df_display.columns:
            df_display["Date"] = pd.to_datetime(df_display["Date"]).dt.strftime("%Y-%m-%d %H:%M")
        
        # Truncate long text
        if "Feedback Text" in df_display.columns:
            df_display["Feedback Text"] = df_display["Feedback Text"].apply(
                lambda x: x[:100] + "..." if len(str(x)) > 100 else x
            )
        
        # Style the dataframe with color coding
        def style_sentiment(row):
            styles = []
            sentiment = row.get("Sentiment", "").lower()
            if sentiment == "negative":
                styles.append("background-color: #ffebee; border-left: 4px solid #f44336;")
            elif sentiment == "positive":
                styles.append("background-color: #e8f5e9; border-left: 4px solid #4caf50;")
            else:
                styles.append("background-color: #fff9c4; border-left: 4px solid #ff9800;")
            return styles
        
        # Display styled dataframe
        st.dataframe(
            df_display,
            use_container_width=True,
            hide_index=True,
            height=400
        )
        
        # Show count
        st.caption(f"Showing {len(df_display)} most recent feedback records")
    else:
        st.info("No feedback data available. Analyze some feedback to see results here.")
    
    st.divider()
    
    # ========== CUSTOMER ISSUE TOPICS SECTION ==========
    st.subheader("🎯 Customer Issue Topics")
    
    # Fetch topics from API
    topics_data = fetch_data("/topics?limit=100")
    
    if topics_data:
        total_topics = topics_data.get("total_topics", 0)
        total_feedback = topics_data.get("total_feedback", 0)
        topics_list = topics_data.get("topics", [])
        method = topics_data.get("method", "unknown")
        
        if total_topics == 0:
            message = topics_data.get("message", "No topics detected")
            st.info(f"ℹ️ {message}")
            if total_feedback < 3:
                st.info("💡 Tip: Analyze at least 3 feedback records to enable topic modeling.")
        else:
            # Display method used (TF-IDF based keyword extraction)
            st.caption(f"📊 Using TF-IDF keyword extraction | Analyzing {total_feedback} feedback records")
            
            # Display topics
            if topics_list:
                for topic in topics_list:
                    topic_id = topic.get("topic_id", 0)
                    topic_name = topic.get("name", f"Topic {topic_id}")
                    summary = topic.get("summary", "")
                    keywords = topic.get("keywords", [])
                    top_keywords = topic.get("top_keywords", [])
                    count = topic.get("count", 0)
                    sample_texts = topic.get("sample_texts", [])
                    
                    # Create expandable section for each topic
                    with st.expander(
                        f"**{topic_name}** - {summary} ({count} feedback{'s' if count != 1 else ''})",
                        expanded=False
                    ):
                        # Display top keywords
                        if top_keywords:
                            st.markdown("**🔑 Top Keywords:**")
                            keyword_str = " • ".join([f"`{kw}`" for kw in top_keywords])
                            st.markdown(keyword_str)
                        
                        # Display all keywords if different from top keywords
                        if keywords and len(keywords) > len(top_keywords):
                            st.markdown("**📝 All Keywords:**")
                            all_keywords_str = " • ".join([f"`{kw}`" for kw in keywords])
                            st.markdown(all_keywords_str)
                        
                        # Display sample texts if available
                        if sample_texts:
                            st.markdown("**💬 Sample Feedback:**")
                            for i, sample_text in enumerate(sample_texts, 1):
                                st.markdown(f"{i}. *\"{sample_text[:200]}{'...' if len(sample_text) > 200 else ''}\"*")
                        
                        # Display count
                        st.caption(f"📊 {count} feedback record{'s' if count != 1 else ''} in this topic")
            else:
                st.info("No topics found in the analyzed feedback.")
    else:
        st.warning("⚠️ Unable to fetch topics from API. Please check the connection.")
        st.info("💡 Make sure the FastAPI server is running and has feedback data.")


def show_analyze_feedback():
    """Feedback analysis page."""
    st.header("Analyze Feedback")
    
    # Input methods
    input_method = st.radio(
        "Input Method",
        ["Single Text", "Batch Upload", "CSV File"]
    )
    
    if input_method == "Single Text":
        text_input = st.text_area(
            "Enter feedback text",
            height=150,
            placeholder="Enter customer feedback here..."
        )
        source = st.text_input("Source (optional)", placeholder="e.g., Email, Survey, Review")
        
        if st.button("Analyze", type="primary"):
            if text_input:
                with st.spinner("Analyzing sentiment..."):
                    result = post_data("/analyze", {
                        "text": text_input,
                        "source": source
                    })
                    
                    if result:
                        st.success("Analysis complete!")
                        
                        col1, col2 = st.columns(2)
                        with col1:
                            # Use exact lowercase match, only uppercase for display
                            sentiment_label = result.get("sentiment_label", "neutral")
                            display_sentiment = sentiment_label.upper() if sentiment_label in ["positive", "negative", "neutral"] else sentiment_label
                            st.metric("Sentiment", display_sentiment)
                        with col2:
                            st.metric("Score", f"{result['sentiment_score']:.3f}")
                        
                        st.json(result)
            else:
                st.warning("Please enter some text to analyze")
    
    elif input_method == "Batch Upload":
        texts_input = st.text_area(
            "Enter multiple feedback texts (one per line)",
            height=200,
            placeholder="Enter feedback texts, one per line..."
        )
        source = st.text_input("Source (optional)")
        
        if st.button("Analyze Batch", type="primary"):
            if texts_input:
                texts = [t.strip() for t in texts_input.split("\n") if t.strip()]
                with st.spinner(f"Analyzing {len(texts)} feedback items..."):
                    result = post_data("/analyze/batch", {
                        "texts": texts,
                        "source": source
                    })
                    
                    if result:
                        st.success(f"Analyzed {result['total']} feedback items!")
                        st.json(result)
            else:
                st.warning("Please enter some texts to analyze")
    
    elif input_method == "CSV File":
        uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])
        
        if uploaded_file:
            df = pd.read_csv(uploaded_file)
            st.dataframe(df.head())
            
            # Select text column
            text_column = st.selectbox("Select text column", df.columns)
            source_column = st.selectbox("Select source column (optional)", [None] + list(df.columns))
            
            if st.button("Analyze CSV", type="primary"):
                texts = df[text_column].dropna().tolist()
                source = df[source_column].tolist() if source_column else None
                
                with st.spinner(f"Analyzing {len(texts)} items from CSV..."):
                    results = []
                    for i, text in enumerate(texts):
                        result = post_data("/analyze", {
                            "text": str(text),
                            "source": str(source[i]) if source else None
                        })
                        if result:
                            results.append(result)
                    
                    if results:
                        st.success(f"Analyzed {len(results)} items!")
                        df_results = pd.DataFrame(results)
                        st.dataframe(df_results)
                        
                        # Download results
                        csv = df_results.to_csv(index=False)
                        st.download_button(
                            label="Download Results",
                            data=csv,
                            file_name=f"analysis_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                            mime="text/csv"
                        )


def show_topic_analysis():
    """Topic analysis page."""
    st.header("Topic Analysis")
    
    st.info("Upload or enter multiple feedback texts to discover topics")
    
    input_method = st.radio(
        "Input Method",
        ["Text Input", "From Database"]
    )
    
    if input_method == "Text Input":
        texts_input = st.text_area(
            "Enter feedback texts (one per line)",
            height=300,
            placeholder="Enter multiple feedback texts, one per line..."
        )
        min_topic_size = st.slider("Minimum Topic Size", 2, 20, 5)
        
        if st.button("Analyze Topics", type="primary"):
            if texts_input:
                texts = [t.strip() for t in texts_input.split("\n") if t.strip()]
                
                if len(texts) < min_topic_size:
                    st.warning(f"Need at least {min_topic_size} texts for topic modeling")
                else:
                    with st.spinner("Analyzing topics (this may take a while)..."):
                        result = post_data("/topics/analyze", {
                            "texts": texts,
                            "min_topic_size": min_topic_size
                        })
                        
                        if result:
                            st.success(f"Found {result['n_topics']} topics!")
                            
                            # Display topic information
                            topic_info = result.get("topic_info", {})
                            for topic_id, topic_data in topic_info.items():
                                with st.expander(f"Topic {topic_id} ({topic_data['count']} items)"):
                                    st.write("**Keywords:**", ", ".join(topic_data.get("words", [])))
                            
                            # Display assignments
                            st.subheader("Topic Assignments")
                            assignments = result.get("assignments", [])
                            df_assignments = pd.DataFrame(assignments)
                            st.dataframe(df_assignments)
    
    elif input_method == "From Database":
        limit = st.slider("Number of feedback items to analyze", 10, 500, 100)
        
        if st.button("Load from Database", type="primary"):
            feedback_data = fetch_data(f"/feedback?limit={limit}")
            
            if feedback_data and feedback_data.get("feedback"):
                texts = [f["text"] for f in feedback_data["feedback"]]
                
                st.info(f"Loaded {len(texts)} feedback items from database")
                
                min_topic_size = st.slider("Minimum Topic Size", 2, 20, 5)
                
                if st.button("Analyze Topics", type="primary"):
                    if len(texts) >= min_topic_size:
                        with st.spinner("Analyzing topics..."):
                            result = post_data("/topics/analyze", {
                                "texts": texts,
                                "min_topic_size": min_topic_size
                            })
                            
                            if result:
                                st.success(f"Found {result['n_topics']} topics!")
                                topic_info = result.get("topic_info", {})
                                for topic_id, topic_data in topic_info.items():
                                    with st.expander(f"Topic {topic_id} ({topic_data['count']} items)"):
                                        st.write("**Keywords:**", ", ".join(topic_data.get("words", [])))


def show_alerts():
    """Alerts page."""
    st.header("Alerts & Monitoring")
    
    # Alert summary
    summary = fetch_data("/alerts/summary")
    
    if summary:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Alerts", summary.get("total", 0))
        with col2:
            st.metric("Unresolved", summary.get("unresolved", 0))
        with col3:
            high_alerts = summary.get("by_severity", {}).get("high", 0)
            st.metric("High Priority", high_alerts)
    
    # Run alert checks
    st.subheader("Alert Checks")
    col1, col2 = st.columns(2)
    with col1:
        days = st.number_input("Check period (days)", 1, 30, 1)
    with col2:
        st.write("")
        st.write("")
        if st.button("Run Alert Checks", type="primary"):
            with st.spinner("Running alert checks..."):
                try:
                    response = requests.post(
                        f"{API_BASE_URL}/alerts/check?days={days}",
                        timeout=10
                    )
                    response.raise_for_status()
                    result = response.json()
                    if result:
                        st.success(f"Created {result.get('alerts_created', 0)} new alerts")
                except requests.exceptions.RequestException as e:
                    st.error(f"Error running alert checks: {e}")
    
    # Display alerts
    st.subheader("Active Alerts")
    unresolved_only = st.checkbox("Show unresolved only", value=True)
    
    alerts_data = fetch_data(f"/alerts?unresolved_only={unresolved_only}")
    
    if alerts_data:
        for alert in alerts_data:
            severity = alert.get("severity", "medium")
            alert_class = "alert-high" if severity == "high" else "alert-medium"
            
            st.markdown(f"""
                <div class="{alert_class}">
                    <strong>{alert['alert_type']}</strong> ({severity.upper()})<br>
                    {alert['message']}<br>
                    <small>Created: {alert['created_at']}</small>
                </div>
            """, unsafe_allow_html=True)
            
            if not alert.get("resolved", False):
                if st.button(f"Resolve Alert {alert['id']}", key=f"resolve_{alert['id']}"):
                    try:
                        response = requests.post(
                            f"{API_BASE_URL}/alerts/{alert['id']}/resolve",
                            timeout=5
                        )
                        response.raise_for_status()
                        result = response.json()
                        if result:
                            st.success("Alert resolved!")
                            st.rerun()
                    except requests.exceptions.RequestException as e:
                        st.error(f"Error resolving alert: {e}")
    else:
        st.info("No alerts found")


def show_settings():
    """Settings page."""
    st.header("Settings")
    
    st.subheader("API Configuration")
    api_url = st.text_input("API Base URL", value=API_BASE_URL)
    
    st.info("Note: API URL changes require page refresh")
    
    st.subheader("About")
    st.write("""
    **Voice of Customer Analytics Dashboard**
    
    This dashboard provides:
    - Real-time sentiment analysis
    - Topic modeling and discovery
    - Alert monitoring
    - Comprehensive analytics
    
    Built with:
    - FastAPI (Backend)
    - Streamlit (Dashboard)
    - HuggingFace Transformers (NLP)
    - BERTopic (Topic Modeling)
    """)


if __name__ == "__main__":
    main()
