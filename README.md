# AI-Based Sentiment & Voice of Customer Analytics

A production-ready AI-powered analytics platform for analyzing customer feedback, sentiment, and discovering insights from voice of customer data.

## 🚀 Features

- **Multilingual Sentiment Analysis**: Real-time sentiment analysis using HuggingFace Transformers
  - Supports English and Indian languages (Hindi, Tamil, Telugu, Bengali, Marathi, Gujarati, Kannada, Malayalam, Punjabi, Odia, Urdu)
  - Automatic language detection
  - Works seamlessly across multiple languages
- **Topic Modeling**: Automatic topic discovery using BERTopic
- **Alert System**: Intelligent alerting for critical feedback and sentiment trends
- **Interactive Dashboard**: Beautiful Streamlit dashboard for visualization and analysis
- **RESTful API**: FastAPI backend with comprehensive endpoints
- **SQLite Database**: Lightweight, portable database for data persistence

## 📁 Project Structure

```
ai-voc-analytics/
├── backend/
│   ├── main.py              # FastAPI application
│   ├── sentiment.py         # Sentiment analysis module
│   ├── topics.py            # Topic modeling module
│   ├── database.py          # Database operations
│   ├── alerts.py            # Alert management
│   └── requirements.txt     # Python dependencies
├── dashboard/
│   └── app.py               # Streamlit dashboard
├── data/
│   └── sample_feedback.csv  # Sample feedback data
└── README.md                # This file
```

## 🛠️ Tech Stack

- **Backend**: FastAPI (Python)
- **NLP**: HuggingFace Transformers
- **Topic Modeling**: BERTopic
- **Database**: SQLite
- **Dashboard**: Streamlit
- **Visualization**: Plotly

## 📦 Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. **Clone or navigate to the project directory**

```bash
cd "AI-Based Sentiment & Voice of Customer Analytics"
```

2. **Create a virtual environment (recommended)**

```bash
python -m venv venv

# On Windows
venv\Scripts\activate

# On Linux/Mac
source venv/bin/activate
```

3. **Install backend dependencies**

```bash
cd backend
pip install -r requirements.txt
```

4. **Install dashboard dependencies**

The dashboard uses Streamlit which should already be in requirements.txt. If not:

```bash
pip install streamlit plotly requests
```

## 🚀 Running the Application

### Option 1: Using VS Code (Recommended)

See **[VS_CODE_SETUP.md](VS_CODE_SETUP.md)** for detailed VS Code setup instructions.

**Quick Start:**
1. Open project in VS Code
2. Create virtual environment: `python -m venv venv`
3. Activate venv: `.\venv\Scripts\Activate.ps1` (Windows) or `source venv/bin/activate` (Linux/Mac)
4. Install dependencies: `pip install -r backend/requirements.txt`
5. Press `F5` and select **"Run All Services"** from debug dropdown

### Option 2: Using Terminal

#### Start the Backend API

1. Navigate to the backend directory:

```bash
cd backend
```

2. Start the FastAPI server:

```bash
python main.py
```

Or using uvicorn directly:

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`

API Documentation (Swagger UI): `http://localhost:8000/docs`

#### Start the Dashboard

1. Open a new terminal window

2. Navigate to the dashboard directory:

```bash
cd dashboard
```

3. Start the Streamlit app:

```bash
streamlit run app.py
```

The dashboard will open in your browser at `http://localhost:8501`

## 📖 Usage

### API Endpoints

#### Health Check
```bash
GET /health
```

#### Analyze Single Feedback
```bash
POST /analyze
Content-Type: application/json

{
  "text": "I love this product!",
  "source": "Email"
}
```

#### Analyze Batch Feedback
```bash
POST /analyze/batch
Content-Type: application/json

{
  "texts": ["Feedback 1", "Feedback 2"],
  "source": "Survey"
}
```

#### Topic Analysis
```bash
POST /topics/analyze
Content-Type: application/json

{
  "texts": ["Multiple feedback texts..."],
  "min_topic_size": 5
}
```

#### Get Statistics
```bash
GET /stats?days=30
```

#### Get Alerts
```bash
GET /alerts?unresolved_only=true
```

### Dashboard Features

1. **Dashboard**: Overview of sentiment statistics and recent feedback
2. **Analyze Feedback**: Analyze single or batch feedback, or upload CSV files
3. **Topic Analysis**: Discover topics in feedback data
4. **Alerts**: Monitor and manage alerts
5. **Settings**: Configure API settings

### Sample Data

The project includes `data/sample_feedback.csv` with sample customer feedback. You can:

1. Use it in the dashboard's CSV upload feature
2. Import it programmatically via the API
3. Use it for testing and development

## 🔧 Configuration

### Database

The SQLite database (`voc_analytics.db`) is automatically created in the backend directory on first run. No additional configuration needed.

### Sentiment Model

The default sentiment model is `cardiffnlp/twitter-xlm-roberta-base-sentiment`, a multilingual model that supports 100+ languages including English and all major Indian languages. If this fails to load, it automatically falls back to alternative multilingual models.

**Multilingual Support:**
- Automatic language detection using `langdetect`
- Supports English and Indian languages (Hindi, Tamil, Telugu, Bengali, Marathi, Gujarati, Kannada, Malayalam, Punjabi, Odia, Urdu)
- Language information included in analysis results

You can modify the model in `backend/sentiment.py`:

```python
sentiment_analyzer = SentimentAnalyzer(
    model_name="your-preferred-multilingual-model",
    enable_language_detection=True
)
```

**Example Usage:**
```python
# English feedback
result = analyzer.analyze("I love this product!")
# Returns: {'label': 'positive', 'score': 0.95, 'language_code': 'en', ...}

# Hindi feedback
result = analyzer.analyze("यह उत्पाद बहुत अच्छा है!")
# Returns: {'label': 'positive', 'score': 0.88, 'language_code': 'hi', ...}

# Tamil feedback
result = analyzer.analyze("இந்த தயாரிப்பு மிகவும் நல்லது!")
# Returns: {'label': 'positive', 'score': 0.85, 'language_code': 'ta', ...}
```

### Alert Thresholds

Alert thresholds can be configured in `backend/alerts.py`:

```python
self.alert_rules = {
    "negative_threshold": 0.3,
    "sentiment_drop_threshold": 0.2,
    "critical_keywords": [...],
    "volume_spike_threshold": 2.0,
}
```

## 🧪 Testing

### Test the API

```bash
# Health check
curl http://localhost:8000/health

# Analyze feedback
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"text": "I love this product!", "source": "Test"}'
```

### Test with Sample Data

1. Start the backend API
2. Open the Streamlit dashboard
3. Navigate to "Analyze Feedback"
4. Select "CSV File" and upload `data/sample_feedback.csv`

## 📊 Database Schema

### feedback
- `id`: Primary key
- `text`: Feedback text
- `source`: Source of feedback
- `timestamp`: Timestamp
- `sentiment_label`: positive/negative/neutral
- `sentiment_score`: Score from -1 to 1
- `created_at`: Creation timestamp

### topics
- `id`: Primary key
- `topic_id`: Topic identifier
- `topic_name`: Topic name
- `feedback_id`: Foreign key to feedback
- `probability`: Assignment probability
- `created_at`: Creation timestamp

### alerts
- `id`: Primary key
- `alert_type`: Type of alert
- `message`: Alert message
- `severity`: low/medium/high
- `feedback_id`: Foreign key to feedback (optional)
- `resolved`: Boolean flag
- `created_at`: Creation timestamp

### analytics_summary
- `id`: Primary key
- `date`: Date
- `total_feedback`: Total count
- `positive_count`, `negative_count`, `neutral_count`: Sentiment counts
- `avg_sentiment_score`: Average score
- `created_at`: Creation timestamp

## 🎯 Production Considerations

### For Production Deployment

1. **Database**: Consider migrating to PostgreSQL or MySQL for better scalability
2. **Caching**: Add Redis for caching sentiment analysis results
3. **Authentication**: Implement API authentication (JWT tokens)
4. **Rate Limiting**: Add rate limiting to API endpoints
5. **Logging**: Enhance logging with structured logging (e.g., Python logging)
6. **Monitoring**: Add monitoring and alerting (e.g., Prometheus, Grafana)
7. **Containerization**: Use Docker for deployment
8. **Environment Variables**: Move configuration to environment variables
9. **Error Handling**: Enhance error handling and retry logic
10. **Testing**: Add unit tests and integration tests

### Performance Optimization

- Use GPU acceleration for sentiment analysis (if available)
- Implement batch processing for large datasets
- Add database indexing for frequently queried fields
- Cache topic models to avoid re-training

## 🤝 Contributing

This is a production-ready template. Feel free to extend it with:

- Additional NLP models
- More visualization options
- Export functionality
- Integration with external services
- Advanced analytics features

## 📝 License

This project is provided as-is for educational and commercial use.

## 🙏 Acknowledgments

- HuggingFace for transformer models
- BERTopic for topic modeling
- FastAPI for the excellent web framework
- Streamlit for rapid dashboard development

## 📞 Support

For issues or questions:
1. Check the API documentation at `/docs` endpoint
2. Review the code comments
3. Check logs for error messages

---

**Built with ❤️ for Voice of Customer Analytics**
