# DataForge Yelp Review Generation Platform

A comprehensive web services platform for generating high-quality synthetic Yelp reviews with real-time monitoring and quality validation.

## Features

- **FastAPI Backend**: RESTful API with async processing for review generation
- **Streamlit Dashboard**: Interactive web interface for real-time monitoring
- **Quality Validation**: Automated review quality assessment
- **Batch Processing**: Concurrent processing with progress tracking
- **Real-time Metrics**: Live dashboards with generation statistics

## Architecture

```
┌─────────────────┐    HTTP     ┌─────────────────┐
│   Streamlit     │────────────▶│     FastAPI     │
│   Dashboard     │             │      API        │
└─────────────────┘             └─────────────────┘
                                   │
                                   ▼
                         ┌─────────────────┐
                         │  Enhanced Batch │
                         │   Processor     │
                         └─────────────────┘
                                   │
                                   ▼
                         ┌─────────────────┐
                         │ Quality         │
                         │ Validator       │
                         └─────────────────┘
```

## Quick Start

### Prerequisites

- Python 3.8+
- Virtual environment (recommended)

### Installation

1. Clone the repository and navigate to the project directory
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Running the API

Start the FastAPI backend server:

```bash
python -m uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
```

The API will be available at: http://localhost:8000

### Running the Dashboard

Start the Streamlit dashboard:

```bash
streamlit run src/dashboard.py
```

The dashboard will be available at: http://localhost:8501

## API Endpoints

### Review Generation

- `POST /generate/reviews` - Generate individual reviews
- `POST /batch/process` - Start batch processing job
- `GET /batch/{batch_id}` - Get batch processing status

### Quality Validation

- `POST /validate/quality` - Validate review quality

### Statistics

- `GET /stats` - Get system statistics

### Documentation

- `GET /docs` - Interactive API documentation (Swagger UI)
- `GET /redoc` - Alternative API documentation

## Dashboard Features

### Pages

1. **Dashboard**: Overview with key metrics and recent activity
2. **Generate Reviews**: Interactive review generation form
3. **Quality Validation**: Review quality assessment tools
4. **Batch Processing**: Monitor and manage batch jobs
5. **Analytics**: Detailed analytics and visualizations
6. **Settings**: Configuration and preferences

### Real-time Features

- Live progress tracking for batch operations
- Real-time quality metrics
- Interactive charts and graphs
- Export capabilities for results

## Configuration

### API Configuration

The API can be configured via environment variables:

- `API_HOST`: Server host (default: 0.0.0.0)
- `API_PORT`: Server port (default: 8000)
- `MAX_CONCURRENT_BATCHES`: Maximum concurrent batch jobs (default: 3)

### Dashboard Configuration

Dashboard settings are managed through the Settings page or can be configured in the code.

## Development

### Project Structure

```
src/
├── api.py                 # FastAPI backend
├── dashboard.py           # Streamlit frontend
├── enhanced_batch_processor.py
├── review_quality_validator.py
└── batch_yelp_generator.py

requirements.txt           # Python dependencies
test_integration.py        # Integration tests
README.md                 # This file
```

### Testing

Run integration tests:

```bash
python test_integration.py
```

### Code Quality

The codebase follows these standards:

- PEP 8 style guidelines
- Type hints for all functions
- Comprehensive error handling
- Docstrings for all modules and functions

## Deployment

### Production Deployment

1. **API Deployment**:

   ```bash
   uvicorn src.api:app --host 0.0.0.0 --port 8000 --workers 4
   ```

2. **Dashboard Deployment**:
   ```bash
   streamlit run src/dashboard.py --server.port 8501 --server.address 0.0.0.0
   ```

### Docker Deployment

Build and run with Docker:

```bash
docker build -t dataforge-platform .
docker run -p 8000:8000 -p 8501:8501 dataforge-platform
```

## Monitoring

The platform provides comprehensive monitoring:

- API response times and error rates
- Batch processing throughput
- Quality validation metrics
- System resource usage

## Contributing

1. Follow the established code style
2. Add tests for new features
3. Update documentation as needed
4. Ensure all lint checks pass

## License

This project is part of the DataForge Yelp review generation platform.
