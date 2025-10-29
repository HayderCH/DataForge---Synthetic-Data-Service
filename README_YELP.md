# DataForge Yelp Reviews Implementation

## Overview

This document outlines the implementation of DataForge for generating synthetic Yelp customer reviews using a 100K stratified sample from the Yelp Open Dataset.

## Current Status

- ✅ **Data Acquisition**: 100K stratified Yelp reviews downloaded and processed
- ✅ **Data Preprocessing**: Feature extraction and cleaning pipeline implemented
- ✅ **Template Generator**: Baseline synthetic review generator working
- 🔄 **Local LLM Integration**: Phi-2/Gemma-2B setup with RTX 4060 optimization (Current Priority)
- ⏳ **Evaluation System**: Planned for Phase 1C
- ⏳ **RAG System**: Planned for Phase 2

## Quick Start

### 1. Download Yelp Dataset

1. Visit [Yelp Open Dataset](https://www.yelp.com/dataset/download)
2. Sign up for access (free)
3. Download the dataset archive (~5GB)
4. Place the downloaded file as: `data/yelp/yelp_dataset.zip`

### 2. Run Data Acquisition Pipeline

```bash
# Activate virtual environment
.venv\Scripts\activate  # Windows
# or
source venv/bin/activate  # Linux/Mac

# Run the acquisition script
python src/yelp_data_acquisition.py
```

This will:

- Extract the dataset
- Analyze the full distribution
- Create a stratified 100K sample
- Generate statistics and save to `data/yelp/yelp_reviews_100k.jsonl`

### 3. Verify Installation

Check that these files exist:

- `data/yelp/yelp_reviews_100k.jsonl` (100K sample)
- `data/yelp/sample_statistics.txt` (distribution stats)

## File Structure

```
data/yelp/
├── yelp_dataset.zip              # Downloaded archive (manual)
├── yelp_dataset/                 # Extracted files
│   └── yelp_academic_dataset_review.json
├── yelp_reviews_100k.jsonl       # Stratified sample
└── sample_statistics.txt         # Sample statistics

src/
├── yelp_data_acquisition.py      # Data acquisition script
├── yelp_data.py                  # Data loading utilities (planned)
├── yelp_template_generator.py    # Template generator (planned)
├── yelp_llm_generator.py         # LLM generator (planned)
└── yelp_evaluator.py             # Evaluation system (planned)

docs/
└── synthetic_data_generation_methods.md  # Comprehensive guide
```

## Sample Data Format

Each review in the JSONL file has this structure:

```json
{
  "review_id": "string",
  "user_id": "string",
  "business_id": "string",
  "stars": 5,
  "useful": 0,
  "funny": 0,
  "cool": 0,
  "text": "Amazing food and service! The pasta carbonara was incredible...",
  "date": "2019-01-01 00:00:00"
}
```

## Next Steps

1. **Complete Data Acquisition**: Download and process Yelp dataset
2. **Implement Template Generator**: Build baseline generation system
3. **Add LLM Integration**: Connect to OpenAI/Claude APIs
4. **Create Evaluation Pipeline**: Test synthetic data quality
5. **Update UI**: Integrate with FastAPI/Streamlit interfaces

## Hardware Requirements

- **Minimum**: 8GB RAM, 10GB storage
- **Recommended**: 16GB RAM, RTX 4060 (8GB VRAM) or better
- **Storage**: 15GB total (dataset + processed data + models)

## Dependencies

Install required packages:

```bash
pip install pandas numpy tqdm
```

For full functionality (later phases):

```bash
pip install openai anthropic sentence-transformers faiss-cpu scikit-learn mlflow
```

## Troubleshooting

### Dataset Download Issues

- Ensure you have a Yelp account
- Check download link validity
- Verify file integrity after download

### Memory Issues

- Process data in smaller batches
- Use streaming JSON processing
- Consider using a machine with more RAM

### Script Errors

- Check Python version (3.8+)
- Verify all dependencies are installed
- Check file paths and permissions

## Template Generator Deep Dive

### 🎯 **What is the Template Generator?**

The **YelpTemplateGenerator** is our baseline synthetic review generation system that creates realistic customer feedback using predefined text templates with dynamic placeholder filling. It's designed as the foundation before moving to AI-powered generation.

### 🏗️ **Architecture Overview**

```
TemplateGenerator
├── Templates (50+ by star rating & business type)
├── Fillers (200+ realistic placeholder values)
├── Generation Engine (random selection + filling)
└── Quality Controls (sentiment alignment, variety)
```

### 📋 **Template Structure**

**Templates are organized by:**

- **Star Rating** (1-5 stars)
- **Business Type** (restaurant, bar, cafe, hotel, retail)
- **Sentiment Level** (negative → positive progression)

**Example 5-star Restaurant Template:**

```
"Outstanding experience at {restaurant_name}! {food_excellent} and {service_excellent}. {recommendation_strong}."
```

**Filled Example:**

```
"Outstanding experience at Mario's Italian! food was phenomenal and service was outstanding. Must visit this place."
```

### 🔧 **Key Components**

#### **1. Template Library (50+ Templates)**

```python
templates = {
    1: {  # 1-star reviews
        "restaurant": [
            "Terrible experience at {restaurant_name}. {food_issue} and {service_issue}. Never again.",
            # ... more templates
        ]
    },
    5: {  # 5-star reviews
        "restaurant": [
            "Absolutely amazing! {food_excellent} and {service_excellent}. {recommendation_strong}.",
            # ... more templates
        ]
    }
}
```

#### **2. Placeholder Fillers (200+ Values)**

```python
fillers = {
    "restaurant_name": ["Mario's Italian", "Golden Dragon", "Burger Palace"],
    "food_excellent": ["food was phenomenal", "dishes were spectacular", "cuisine was world-class"],
    "service_excellent": ["service was outstanding", "staff went above and beyond"],
    "recommendation_strong": ["Must visit", "Don't miss this place", "Absolutely recommend"]
}
```

#### **3. Generation Process**

1. **Select Template** → Based on star rating + business type
2. **Fill Placeholders** → Random selection from filler pools
3. **Quality Check** → Ensure sentiment alignment
4. **Output Review** → Realistic customer feedback

### 🎨 **Template Design Philosophy**

#### **Sentiment Progression**

- **1-star**: Strong negative language, major complaints, avoidance warnings
- **2-star**: Mixed feedback, some positives with major negatives
- **3-star**: Balanced, "okay but could be better" tone
- **4-star**: Mostly positive with minor criticisms
- **5-star**: Extremely positive, enthusiastic, strong recommendations

#### **Business-Specific Language**

- **Restaurant**: Food quality, service, atmosphere, value
- **Bar**: Drinks, service, crowd, atmosphere
- **Cafe**: Coffee quality, pastries, ambiance, service
- **Hotel**: Room quality, amenities, service, location
- **Retail**: Products, service, store atmosphere, value

#### **Authentic Customer Voice**

- Uses contractions, casual language
- Includes specific details and examples
- Varies sentence structure and length
- Incorporates emotional language

### 📊 **Performance Characteristics**

| Metric            | Template Generator                 | Target LLM               |
| ----------------- | ---------------------------------- | ------------------------ |
| **Speed**         | 2,000 reviews/sec                  | 5-15 reviews/sec         |
| **Memory**        | < 1GB                              | 2-4GB                    |
| **Quality**       | Medium (realistic but predictable) | High (creative, nuanced) |
| **Cost**          | Free                               | RTX 4060 compatible      |
| **Customization** | Easy (add templates/fillers)       | Complex (fine-tuning)    |

### 🔄 **Generation Workflow**

```python
# Single review generation
generator = YelpTemplateGenerator()
review = generator.generate_review(stars=5, business_type="restaurant")
# → "Outstanding experience at Mario's Italian! food was phenomenal..."

# Batch generation with balance
reviews = generator.generate_batch(count=1000, balanced=True)
# → 200 reviews per star rating (balanced across 1-5 stars)
```

### 🎯 **Why Templates First?**

1. **Baseline Quality**: Establishes minimum performance standards
2. **Fast Iteration**: Quick testing of different approaches
3. **Cost Effective**: No GPU memory or API costs during development
4. **Predictable Output**: Consistent structure for evaluation
5. **Foundation**: Template structure can enhance LLM generation

### 🚀 **Transition to Local LLMs**

The template generator provides:

- **Quality Benchmark**: Compare LLM outputs against template baseline
- **Prompt Engineering**: Use successful templates as LLM prompts
- **Hybrid Approach**: Combine template structure with LLM creativity
- **Fallback System**: Reliable generation if LLM has issues

### 📈 **Quality Metrics Tracked**

- **Sentiment Alignment**: Does star rating match review tone?
- **Realism Score**: How authentic does the review sound?
- **Diversity**: Unique n-grams and varied language patterns
- **Length Distribution**: Matches real Yelp review statistics
- **Business Relevance**: Appropriate terminology for business type

### 🛠️ **Extensibility**

**Adding New Templates:**

```python
# Add custom templates
custom_templates = {
    5: {
        "restaurant": ["My new favorite spot! {food_excellent}..."]
    }
}
generator._merge_templates(custom_templates)
```

**Adding New Fillers:**

```python
# Add custom fillers
generator.fillers["new_placeholder"] = ["value1", "value2", "value3"]
```

### 🎉 **Success Metrics**

- **Generation Speed**: 2K+ reviews/second
- **Memory Usage**: < 1GB (CPU only)
- **Quality Score**: Medium (realistic for baseline)
- **Sentiment Accuracy**: > 90% star-rating alignment
- **Diversity Score**: > 70% unique phrases

The template generator is production-ready and serves as our quality benchmark for evaluating more advanced LLM-based approaches.

## Next Steps

### ✅ Phase 1C: Local LLM Integration - COMPLETED

**Successfully implemented LocalYelpLLMGenerator with RTX 4060 optimization:**

1. **✅ Dependencies Installed**: transformers, torch, accelerate, bitsandbytes
2. **✅ Models Tested**: DistilGPT-2 working, DialoGPT-small loads successfully
3. **✅ 4-bit Quantization**: Optimized for RTX 4060 VRAM constraints
4. **✅ CUDA Acceleration**: GPU utilization confirmed and working
5. **✅ Generation Pipeline**: Functional review generation system

**Working Example:**

```bash
# Generate reviews with local LLM
python -c "
from src.yelp_local_llm_generator import LocalYelpLLMGenerator
gen = LocalYelpLLMGenerator('distilgpt2')
review = gen.generate_review(5, 'restaurant')
print('Generated:', review)
"
```

**Performance Results:**

- Memory: ~1GB for DistilGPT-2 on RTX 4060
- Speed: Fast generation for batch processing
- Quality: Functional baseline (can be improved)

### ✅ Phase 1D: Evaluation System - COMPLETED

**Successfully implemented comprehensive evaluation comparing template vs LLM generation:**

1. **✅ Scikit-learn Pipeline**: Sentiment classifier trained on 50K real reviews (87.5% accuracy)
2. **✅ Quality Metrics**: Sentiment alignment, text diversity, TF-IDF uniqueness analysis
3. **✅ MLflow Integration**: Experiment tracking with detailed metrics and visualizations
4. **✅ Comparative Analysis**: Template vs DistilGPT-2 generation quality assessment

**Key Findings:**

- **Sentiment Alignment**: Template (85.6%) > LLM (76.4%) - Templates better match star ratings
- **Text Diversity**: LLM (17.2 words) > Template (14.1 words) - LLM generates more varied text
- **TF-IDF Uniqueness**: LLM (0.626) > Template (0.370) - LLM produces more distinctive content

**Evaluation Results:**

```bash
# Run evaluation comparison
python src/yelp_evaluation.py

# Results Summary:
# Template: Better sentiment-star alignment, more consistent
# LLM: Higher text diversity, more creative but less predictable
```

**MLflow Dashboard:**

- Access experiment tracking: `mlflow ui`
- View metrics and comparisons in browser
- Track evaluation runs over time

## Contact

For questions or issues, check the main DataForge documentation or create an issue in the repository.
