# DataForge: Synthetic Data Generation Platform

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-green.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A comprehensive, production-ready platform for generating high-quality synthetic datasets with advanced quality validation, real-time monitoring, and scalable batch processing.

## 🚀 Key Features

### Core Capabilities
- **Multi-Modal Generation**: Text, reviews, images, and structured data
- **Quality Assurance**: Automated validation with 10+ quality metrics
- **Real-Time Monitoring**: Live dashboards and performance analytics
- **Scalable Processing**: Async batch processing with GPU optimization
- **API-First Design**: RESTful APIs with OpenAPI documentation

### Yelp Review Generation (MVP)
- **97% Sentiment Accuracy** with Phi-2 LLM (2.7B parameters, 4-bit quantized)
- **Stratified Sampling**: 100K Yelp reviews with perfect star distribution
- **Hybrid Generation**: Template + LLM combination for optimal quality
- **RTX 4060 Optimized**: Memory-efficient processing with 8GB VRAM

## 🏗️ Architecture

```
┌─────────────────┐    HTTP     ┌─────────────────┐
│   Streamlit     │────────────▶│     FastAPI     │
│   Dashboard     │             │      API        │
│                 │◄────────────│                 │
│ Real-time UI    │   WebSocket │ Async Endpoints │
└─────────────────┘             └─────────────────┘
         │                               │
         ▼                               ▼
┌─────────────────┐             ┌─────────────────┐
│ Quality         │◄────────────┤  Enhanced Batch │
│ Validator       │             │   Processor     │
│ (10+ Metrics)   │             │                 │
└─────────────────┘             └─────────────────┘
         ▲                               │
         │                               ▼
┌─────────────────┐             ┌─────────────────┐
│ MLflow          │             │   Local LLMs    │
│ Tracking        │             │ (Phi-2, Gemma)  │
└─────────────────┘             └─────────────────┘
```

## 📊 Performance Metrics

| Generator | Sentiment Accuracy | Diversity Score | Quality Score |
|-----------|-------------------|-----------------|---------------|
| **Phi-2 LLM** | **97%** | **235%** | **85.8%** |
| Template | 74% | 70% | 72% |
| Hybrid | 75% | 74% | 80.4% |
| RAG | 69% | 71% | 77.1% |

## 🛠️ Quick Start

### Prerequisites
- Python 3.8+
- RTX 4060 or similar GPU (8GB+ VRAM recommended)
- 16GB+ RAM

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/dataforge-synthetic-reviews.git
   cd dataforge-synthetic-reviews
   ```

2. **Set up virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # Linux/Mac
   # or
   venv\Scripts\activate     # Windows
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

### Running the Platform

#### Option 1: Full Web Platform (Recommended)
```bash
# Start the API server
python -m uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload

# In another terminal, start the dashboard
streamlit run src/dashboard.py
```

#### Option 2: API Only
```bash
# Start FastAPI server with auto-reload
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload

# API Documentation: http://localhost:8000/docs
# Health Check: http://localhost:8000/health
```

#### Option 3: Command Line
```bash
# Generate reviews via command line
python src/enhanced_batch_processor.py
```

## 📖 Usage Examples

### Generate Reviews via API
```python
import requests

# Generate 5 restaurant reviews
response = requests.post("http://localhost:8000/generate/reviews", json={
    "business_type": "restaurant",
    "stars": 4,
    "count": 5,
    "quality_threshold": 0.8
})

reviews = response.json()
print(f"Generated {len(reviews)} reviews")
```

### Batch Processing
```python
# Start batch generation
batch_response = requests.post("http://localhost:8000/batch/process", json={
    "business_type": "restaurant",
    "star_distribution": {"4": 50, "5": 30, "3": 20},
    "total_reviews": 100,
    "quality_threshold": 0.8
})

batch_id = batch_response.json()["batch_id"]

# Check status
status = requests.get(f"http://localhost:8000/batch/{batch_id}/status")
```

## 🔧 Configuration

### Environment Variables
```bash
# API Settings
DATAFORGE_HOST=0.0.0.0
DATAFORGE_PORT=8000
DATAFORGE_DEBUG=false

# Generation Settings
DEFAULT_BATCH_SIZE=10
MAX_BATCH_SIZE=100
QUALITY_THRESHOLD=0.7

# GPU Settings
CUDA_VISIBLE_DEVICES=0
PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512
```

### Model Configuration
The platform uses optimized configurations for RTX 4060:
- **Phi-2**: 2.7B parameters, 4-bit quantization (~4GB VRAM)
- **Gemma-2B**: 2B parameters, 4-bit quantization (~2GB VRAM)
- **Memory Management**: Automatic offloading and batching

## 📈 Quality Validation

The platform validates generated content across multiple dimensions:

- **Sentiment Accuracy**: Star rating alignment
- **Business Context**: Industry-specific terminology
- **Vocabulary Richness**: Lexical diversity
- **Contextual Relevance**: Semantic coherence
- **Realism Score**: Human-like authenticity
- **Length Validation**: Appropriate review length
- **Diversity Metrics**: Content uniqueness

## 🧪 Testing

### Run Integration Tests
```bash
# Full test suite
python integration_test.py

# API health checks
python -m pytest tests/ -v
```

### Performance Testing
```bash
# Load testing
python performance_tests/load_test.py

# Quality validation
python test_quality_integration.py
```

## 📁 Project Structure

```
dataforge-synthetic-reviews/
├── src/
│   ├── api.py                 # FastAPI backend
│   ├── dashboard.py           # Streamlit frontend
│   ├── enhanced_batch_processor.py  # Core generation engine
│   ├── review_quality_validator.py  # Quality assessment
│   ├── yelp_local_llm_generator.py  # Phi-2 integration
│   └── ...
├── data/
│   ├── yelp/                  # Yelp dataset (Git LFS)
│   └── input.csv             # Input data
├── docs/                      # Documentation
├── tests/                     # Test suites
├── requirements.txt           # Dependencies
├── Dockerfile                 # Container config
├── .gitignore                # Git ignore rules
└── README.md                 # This file
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Yelp Open Dataset** for providing the training data
- **Microsoft** for the Phi-2 language model
- **Hugging Face** for the Transformers library
- **FastAPI** and **Streamlit** communities

## 📞 Support

- **Issues**: [GitHub Issues](https://github.com/yourusername/dataforge-synthetic-reviews/issues)
- **Documentation**: [API Docs](http://localhost:8000/docs) (when running)
- **Discussions**: [GitHub Discussions](https://github.com/yourusername/dataforge-synthetic-reviews/discussions)

---

**DataForge** - Transforming synthetic data generation with AI-powered quality and scale.</content>
<parameter name="filePath">c:\Users\GIGABYTE\projects\DataForge - Synthetic data review\README.md