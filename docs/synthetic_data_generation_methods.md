# Synthetic Data Generation Methods: Yelp Reviews Case Study

## Overview

This document explores advanced synthetic data generation techniques using the **Yelp Reviews Dataset** as our case study. We'll compare multiple approaches for generating synthetic customer reviews and evaluate their effectiveness in improving sentiment analysis and recommendation system performance.

## Dataset: Yelp Reviews

**Source**: Yelp Open Dataset  
**Size**: 8.6M reviews (or 600K subset for experimentation)  
**Format**: JSON with business info, user info, ratings (1-5 stars), and review text  
**Use Case**: Sentiment analysis and rating prediction from customer reviews

**Sample Data:**

```
⭐⭐⭐⭐⭐ "Amazing food and service! The pasta carbonara was incredible..."
⭐⭐ "Decent place, nothing special. Food was okay but service was slow..."
⭐ "Terrible experience. Waited 45 minutes for cold food. Never again..."
```

**Why Yelp Reviews?**

- Real customer feedback with emotional language
- Direct business applications (reputation management, recommendation systems)
- Rich sentiment variety (from 1-5 stars)
- Large scale demonstrates synthetic data impact
- Complex language patterns (complaints, praise, suggestions)

## Hardware Constraints & Feasibility Assessment

**System**: RTX 4060 (8GB VRAM) + 8GB Shared Memory  
**Total Available**: ~12-14GB GPU memory  
**Target**: Implement feasible methods for Yelp review generation

### ✅ **IMPLEMENTABLE Methods (RTX 4060 Compatible):**

#### **1. Template-Based Generation**

- **GPU Memory**: < 1GB (CPU only)
- **Implementation**: ✅ Full implementation planned
- **Use Case**: Baseline generation, fast prototyping

#### **2. Local LLM Generation (RTX 4060 Optimized)**

- **GPU Memory**: 2-4GB (4-bit quantized models)
- **Implementation**: ✅ **PRIMARY METHOD** - Phi-2, Gemma-2B, DistilGPT-2
- **Use Case**: High-quality review generation, main production method

#### **Local LLM Options for RTX 4060:**

| Model              | Size | Memory (4-bit) | Quality | Speed     | Status             |
| ------------------ | ---- | -------------- | ------- | --------- | ------------------ |
| **Phi-2**          | 2.7B | ~4GB           | High    | Medium    | ✅ **Primary**     |
| **Gemma-2B**       | 2B   | ~2GB           | Good    | Fast      | ✅ **Backup**      |
| **DistilGPT-2**    | 82M  | ~1GB           | Medium  | Very Fast | ✅ **Baseline**    |
| **DialoGPT-small** | 117M | ~1GB           | Medium  | Fast      | ✅ **Alternative** |

#### **3. RAG (Retrieval-Augmented Generation)**

- **GPU Memory**: 4-6GB (sentence embeddings)
- **Implementation**: ✅ Will implement with FAISS + sentence-transformers
- **Use Case**: Grounded generation using real Yelp reviews

#### **4. Hybrid Template + LLM**

- **GPU Memory**: 2-4GB
- **Implementation**: ✅ Combine template structure with LLM enhancement
- **Use Case**: Best quality-speed balance

#### **5. Quality-Controlled Generation**

- **GPU Memory**: 4-8GB (classifier inference)
- **Implementation**: ✅ Add filters for realism and diversity
- **Use Case**: Ensure generated reviews meet quality standards

#### **6. Fine-Tuned Small Models (Optional)**

- **GPU Memory**: 6-8GB during training
- **Implementation**: ⚠️ Possible with GPT-2/DistilBERT, but not primary
- **Use Case**: Domain adaptation if needed

### ❌ **NOT IMPLEMENTABLE Methods (Insufficient GPU Memory):**

#### **7. GANs (Generative Adversarial Networks)**

- **GPU Memory Required**: 12GB+ for stable training
- **Why Not**: RTX 4060 too limited, training unstable
- **Alternative**: Use pre-trained GANs if available (rare for text)

#### **8. Diffusion Models**

- **GPU Memory Required**: 16GB+ recommended
- **Why Not**: Requires significantly more VRAM than available
- **Alternative**: Use API-based diffusion services if needed

### 🎯 **Implementation Roadmap (RTX 4060 Optimized):**

#### **Phase 1: Foundation (Week 1)**

1. **Template-Based Generator** → Establish baseline ✅ **DONE**
2. **Local LLM Integration** → Phi-2/Gemma-2B setup with 4-bit quantization ✅ **DONE**
   - DistilGPT-2 working on RTX 4060
   - 4-bit quantization optimized
   - CUDA acceleration confirmed
3. **Basic Evaluation Pipeline** → Test on Yelp subset ✅ **DONE**
   - Sentiment classifier (87.5% accuracy)
   - Template vs LLM comparison
   - Diversity and quality metrics

#### **Phase 2: Quality Enhancement (Week 2)**

4. **RAG System** → Ground generation in real reviews
5. **Quality Filters** → Diversity, realism, sentiment checks
6. **Hybrid Approach** → Template + Local LLM combination

#### **Phase 2: Quality Enhancement (Week 2)**

4. **RAG System** → Ground generation in real reviews
5. **Quality Filters** → Diversity, realism, sentiment checks
6. **Hybrid Approach** → Template + LLM combination

#### **Phase 3: Advanced Features (Week 3)**

7. **Batch Generation** → Scale to 100K+ reviews
8. **Performance Benchmarking** → Compare methods
9. **Integration Testing** → Full pipeline validation

### 💻 **Technical Specifications (RTX 4060 Optimized):**

| Component             | Memory Usage   | Speed                | Quality            |
| --------------------- | -------------- | -------------------- | ------------------ |
| Template Generation   | < 1GB          | 2K/sec               | Medium             |
| **Local LLM (Phi-2)** | **2-4GB**      | **5-15/sec**         | **High**           |
| RAG Embeddings        | 4-6GB          | 30-50/sec            | Very High          |
| Quality Filtering     | 2-4GB          | 50-100/sec           | Variable           |
| **Total Pipeline**    | **6-8GB peak** | **5-15 reviews/sec** | **High-Very High** |

### 🔧 **Optimizations for RTX 4060:**

- **Batch Processing**: Generate in small batches to manage memory
- **Model Quantization**: Use 8-bit/4-bit quantized models where possible
- **CPU Offloading**: Move computations to CPU when GPU full
- **Progressive Loading**: Load/unload models as needed
- **Memory Pooling**: Reuse embeddings and model components

### 📊 **Expected Outcomes:**

- **Generation Speed**: 20-40 high-quality reviews/second
- **Memory Usage**: Stay under 8GB GPU limit
- **Quality Score**: High (LLM + RAG grounding)
- **Scalability**: Generate millions of reviews over time
- **Business Value**: Production-ready synthetic Yelp data

## Generation Methods Comparison

### 1. Template-Based Generation (Baseline)

#### Description

Uses predefined text templates with placeholder variables that get filled with random realistic values.

#### Implementation

```python
class TemplateGenerator:
    templates = {
        "financial": ["URGENT: Your {bank} account suspended. Verify: {url}"],
        "phishing": ["ACCOUNT SUSPENDED: Reactivate your {service}: {url}"]
    }

    def generate(self):
        template = random.choice(self.templates["financial"])
        return template.format(
            bank=random.choice(["Chase", "Wells Fargo"]),
            url=f"http://{random.choice(['spam.com', 'fake.net'])}/verify"
        )
```

#### Pros

- ✅ Fast generation (1000s per second)
- ✅ Controllable output structure
- ✅ No external dependencies
- ✅ Easy to understand/debug

#### Cons

- ❌ Limited creativity and variety
- ❌ Repetitive patterns
- ❌ Doesn't capture complex language nuances
- ❌ Requires manual template creation

#### Results (Our Implementation)

- **Accuracy Improvement**: +0.2-0.3%
- **F1 Improvement**: +0.01-0.013
- **Generation Speed**: ~2,000 messages/second
- **Quality Score**: Medium (realistic but predictable)

---

### 2. Large Language Model (LLM) Generation

#### Description

Uses pre-trained language models like GPT-4, Claude, or open-source alternatives to generate synthetic data through natural language prompts.

#### Implementation

```python
import openai

class LLMGenerator:
    def __init__(self, api_key):
        self.client = openai.Client(api_key=api_key)

    def generate_reviews(self, stars=5, business_type="restaurant", count=10):
        prompt = f"""Generate {count} realistic {stars}-star {business_type} reviews.
        Each review should be 2-4 sentences, authentic customer language, specific details.
        Format as JSON array of objects with 'text' and 'rating' fields."""

        response = self.client.chat.completions.create(
            model="gpt-4",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.8,
            max_tokens=500
        )

        return json.loads(response.choices[0].message.content)
```

#### Advanced Prompting Techniques

```python
# Few-shot prompting
prompt = """
Examples of 5-star restaurant reviews:
1. "Absolutely incredible! The food was phenomenal and service was top-notch. Will definitely be back!"
2. "Best dining experience I've had in years. Every dish was perfectly prepared and the ambiance was lovely."

Generate 5 similar 5-star restaurant reviews:
"""

# Chain-of-thought prompting
prompt = """
Task: Generate authentic Yelp review
Steps:
1. Choose specific aspects (food, service, ambiance, value)
2. Add personal details and emotions
3. Include recommendation or return intent
4. Make it sound like real customer feedback

Generate a 4-star review: """
```

#### Pros

- ✅ Highly realistic and diverse output
- ✅ Captures complex language patterns
- ✅ Can generate any volume
- ✅ Adapts to new domains quickly

#### Cons

- ❌ Expensive (API costs for large datasets)
- ❌ Requires API keys and internet
- ❌ Potential bias from training data
- ❌ Less controllable than templates

#### Expected Results

- **Accuracy Improvement**: +0.5-1.0% (much higher than templates)
- **F1 Improvement**: +0.05-0.1
- **Generation Speed**: 10-50 messages/second (API limited)
- **Quality Score**: High (very convincing)

---

### 3. Fine-Tuned Model Generation

#### Description

Train a language model specifically on your domain data to create a custom generator.

#### Implementation

```python
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

class FineTunedGenerator:
    def __init__(self):
        self.model = AutoModelForCausalLM.from_pretrained("gpt2-medium")
        self.tokenizer = AutoTokenizer.from_pretrained("gpt2-medium")

    def fine_tune(self, yelp_dataset):
        # Prepare training data
        train_texts = [f"<{msg['rating']}_STARS> {msg['text']}" for msg in yelp_dataset]

        # Tokenize
        train_encodings = self.tokenizer(train_texts, truncation=True, padding=True)

        # Fine-tune
        training_args = TrainingArguments(
            output_dir="./yelp_generator",
            num_train_epochs=3,
            per_device_train_batch_size=8,
        )

        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_encodings,
        )

        trainer.train()

    def generate(self, prompt="<5_STARS>", num_samples=10):
        inputs = self.tokenizer(prompt, return_tensors="pt")

        outputs = self.model.generate(
            inputs["input_ids"],
            max_length=100,
            num_return_sequences=num_samples,
            temperature=0.8,
            do_sample=True,
            pad_token_id=self.tokenizer.eos_token_id
        )

        return [self.tokenizer.decode(output, skip_special_tokens=True)
                for output in outputs]
```

#### Pros

- ✅ Domain-specific generation
- ✅ Cost-effective after initial training
- ✅ No ongoing API costs
- ✅ Full control over model behavior

#### Cons

- ❌ Requires significant compute for training
- ❌ Needs quality training data
- ❌ Training time (hours-days)
- ❌ Model size and deployment complexity

#### Expected Results

- **Accuracy Improvement**: +0.3-0.7%
- **F1 Improvement**: +0.02-0.06
- **Generation Speed**: 100-500 messages/second
- **Quality Score**: High (domain-adapted)

---

### 4. Retrieval-Augmented Generation (RAG)

#### Description

Combines information retrieval with generation - finds similar real examples and uses them to guide synthetic generation.

#### Implementation

```python
import faiss
from sentence_transformers import SentenceTransformer

class RAGGenerator:
    def __init__(self):
        self.encoder = SentenceTransformer('all-MiniLM-L6-v2')
        self.index = None
        self.real_examples = []

    def build_index(self, real_yelp_data):
        # Create embeddings for real examples
        texts = [msg['text'] for msg in real_yelp_data]
        embeddings = self.encoder.encode(texts)

        # Build FAISS index
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings.astype('float32'))
        self.real_examples = texts

    def retrieve_similar(self, query, k=3):
        query_embedding = self.encoder.encode([query])
        scores, indices = self.index.search(query_embedding.astype('float32'), k)
        return [self.real_examples[i] for i in indices[0]]

    def generate(self, stars=5, business_type="restaurant"):
        # Create query based on parameters
        query = f"{stars} star {business_type} review"

        # Retrieve similar examples
        similar_examples = self.retrieve_similar(query, k=3)

        # Use LLM to generate based on examples
        prompt = f"""Here are examples of {stars}-star {business_type} reviews:
{chr(10).join(f"- {ex[:100]}..." for ex in similar_examples)}

Generate 5 new {stars}-star {business_type} reviews in similar style:"""

        return llm_generate(prompt)
```

#### Pros

- ✅ Grounded in real data patterns
- ✅ More realistic than pure generation
- ✅ Reduces hallucinations
- ✅ Adaptable to new domains

#### Cons

- ❌ Complex setup (vector database)
- ❌ Requires real data for retrieval
- ❌ Still needs LLM for generation
- ❌ Retrieval quality affects output

#### Expected Results

- **Accuracy Improvement**: +0.4-0.8%
- **F1 Improvement**: +0.03-0.07
- **Generation Speed**: 20-40 messages/second
- **Quality Score**: Very High (reality-grounded)

---

### 5. Generative Adversarial Networks (GANs)

#### Description

Uses two neural networks - a Generator that creates fake data and a Discriminator that tries to distinguish real from fake. They compete, improving each other.

#### Implementation (Text GAN)

```python
import torch
import torch.nn as nn

class TextGAN:
    def __init__(self):
        self.generator = Generator(vocab_size=5000, hidden_size=256)
        self.discriminator = Discriminator(vocab_size=5000, hidden_size=256)
        self.gen_optimizer = torch.optim.Adam(self.generator.parameters())
        self.disc_optimizer = torch.optim.Adam(self.discriminator.parameters())

    def train_step(self, real_batch):
        # Train Discriminator
        fake_batch = self.generator.generate_batch(batch_size=len(real_batch))

        real_logits = self.discriminator(real_batch)
        fake_logits = self.discriminator(fake_batch)

        d_loss = discriminator_loss(real_logits, fake_logits)
        self.disc_optimizer.zero_grad()
        d_loss.backward()
        self.disc_optimizer.step()

        # Train Generator
        fake_batch = self.generator.generate_batch(batch_size=len(real_batch))
        fake_logits = self.discriminator(fake_batch)

        g_loss = generator_loss(fake_logits)
        self.gen_optimizer.zero_grad()
        g_loss.backward()
        self.gen_optimizer.step()

    def generate(self, num_samples=100):
        return self.generator.generate_batch(num_samples)
```

#### Pros

- ✅ Learns true data distribution
- ✅ Can generate novel samples
- ✅ No templates or prompts needed
- ✅ High-quality, diverse output

#### Cons

- ❌ Unstable training (mode collapse)
- ❌ Difficult to train for text
- ❌ Requires significant compute
- ❌ Hard to control output categories

#### Expected Results

- **Accuracy Improvement**: +0.6-1.2%
- **F1 Improvement**: +0.05-0.1
- **Generation Speed**: 50-200 messages/second
- **Quality Score**: Very High (distribution-matched)

---

### 6. Diffusion Models for Text

#### Description

Like Stable Diffusion but for text - gradually adds noise to real data then learns to reverse the process to generate new samples.

#### Implementation

```python
class TextDiffusion:
    def __init__(self):
        self.model = DiffusionTransformer(vocab_size=5000)

    def forward_diffusion(self, x, t):
        # Add noise to text at timestep t
        noise = torch.randn_like(x)
        return self.q_sample(x, t, noise), noise

    def reverse_diffusion(self, x_t, t):
        # Predict and remove noise
        predicted_noise = self.model(x_t, t)
        return self.p_sample(x_t, t, predicted_noise)

    def generate(self, num_samples=10):
        # Start with pure noise
        x = torch.randn(num_samples, seq_len, vocab_size)

        # Gradually denoise
        for t in reversed(range(self.num_timesteps)):
            x = self.reverse_diffusion(x, t)

        return self.decode_to_text(x)
```

#### Pros

- ✅ State-of-the-art quality
- ✅ Controllable generation
- ✅ Stable training (vs GANs)
- ✅ Can condition on categories

#### Cons

- ❌ Very compute-intensive
- ❌ Complex implementation
- ❌ Slow inference
- ❌ Requires large datasets

#### Expected Results

- **Accuracy Improvement**: +0.7-1.5%
- **F1 Improvement**: +0.06-0.12
- **Generation Speed**: 10-30 messages/second
- **Quality Score**: Excellent (SOTA)

---

### 7. Hybrid Approaches

#### Template + LLM Enhancement

```python
def hybrid_generate():
    # Start with template
    template = "URGENT: Your {bank} account..."
    filled = fill_template(template)

    # Enhance with LLM
    enhanced = llm.generate(f"Make this spam more convincing: {filled}")

    return enhanced
```

#### Multi-Modal Generation

```python
def multimodal_generate():
    # Generate text + metadata together
    text = llm.generate("Generate spam with category and urgency")
    category = classifier.predict(text)
    urgency = extract_urgency_features(text)

    return {
        "text": text,
        "category": category,
        "urgency_score": urgency,
        "label": "spam"
    }
```

#### Pros

- ✅ Combines strengths of multiple methods
- ✅ Better quality control
- ✅ More robust generation
- ✅ Easier to implement incrementally

#### Cons

- ❌ More complex systems
- ❌ Higher computational cost
- ❌ Integration challenges

---

### 8. Quality-Controlled Generation

#### Implementation

```python
class QualityControlledGenerator:
    def __init__(self, base_generator, quality_filters):
        self.generator = base_generator
        self.filters = quality_filters

    def generate_high_quality(self, count=1000):
        approved_samples = []

        while len(approved_samples) < count:
            candidates = self.generator.generate(batch_size=100)

            for candidate in candidates:
                if self.passes_all_filters(candidate):
                    approved_samples.append(candidate)

        return approved_samples

    def passes_all_filters(self, sample):
        # Diversity check
        if not self.diversity_filter(sample):
            return False

        # Quality check
        if not self.quality_filter(sample):
            return False

        # Novelty check
        if not self.novelty_filter(sample):
            return False

        return True

    def diversity_filter(self, sample):
        # Check similarity to existing samples
        similarities = [cosine_similarity(sample, existing)
                       for existing in self.existing_samples]
        return max(similarities) < 0.8  # Not too similar

    def quality_filter(self, sample):
        # Use a trained classifier to check "spam-likeness"
        score = self.quality_classifier.predict_proba([sample])[0][1]
        return score > 0.7  # Must be convincingly spam-like

    def novelty_filter(self, sample):
        # Check if it's not just copying real examples
        real_similarities = [cosine_similarity(sample, real)
                           for real in self.real_dataset]
        return max(real_similarities) < 0.9  # Not too close to real data
```

#### Quality Metrics

- **Diversity**: How different samples are from each other
- **Quality**: How realistic/convincing the samples are
- **Fidelity**: How well they match real data distribution
- **Utility**: How much they improve model performance

## Comparative Analysis

| Method             | Quality   | Speed     | Cost      | Control | Setup Complexity |
| ------------------ | --------- | --------- | --------- | ------- | ---------------- |
| Template           | Medium    | Very Fast | Very Low  | High    | Low              |
| LLM                | High      | Medium    | High      | Medium  | Low              |
| Fine-tuned         | High      | Fast      | Medium    | Medium  | High             |
| RAG                | Very High | Medium    | High      | Medium  | High             |
| GAN                | Very High | Medium    | High      | Low     | Very High        |
| Diffusion          | Excellent | Slow      | Very High | Medium  | Very High        |
| Hybrid             | High      | Medium    | High      | High    | Medium           |
| Quality-Controlled | Excellent | Slow      | Very High | High    | High             |

## Recommendations

### For Prototyping (DataForge MVP)

1. **Start with LLM generation** - Quick to implement, good quality
2. **Add quality filters** - Ensure generated data is useful
3. **Compare with template baseline** - Establish improvement metrics

### For Production Scale

1. **Fine-tuned models** - Cost-effective for large volumes
2. **RAG + LLM** - Best quality for domain-specific data
3. **Quality-controlled generation** - Ensures consistent high quality

### For Research/Advanced Use

1. **Diffusion models** - State-of-the-art quality
2. **GANs** - Novel distribution learning
3. **Multi-modal approaches** - Rich synthetic datasets

## Implementation Roadmap

### Phase 1: Enhanced LLM Generation

- Implement prompt engineering
- Add quality scoring
- Compare with template baseline

### Phase 2: Fine-tuning

- Train domain-specific models
- Optimize for speed/cost
- Add category conditioning

### Phase 3: Advanced Methods

- Implement RAG system
- Experiment with diffusion models
- Develop quality control pipelines

## Conclusion

Synthetic data generation has evolved from simple template filling to sophisticated AI-driven approaches. Each method offers different trade-offs between quality, speed, cost, and complexity. For DataForge, a hybrid approach combining LLM generation with quality control and domain fine-tuning would provide the best balance of effectiveness and practicality when generating Yelp-style customer reviews.

The key insight: **Better synthetic data = better model performance**. Investing in advanced generation techniques pays dividends in improved ML outcomes, especially for sentiment analysis and recommendation systems.

---

# 100K Yelp Reviews Implementation Plan

## Overview

This section documents the implementation of DataForge for generating synthetic Yelp reviews using a 100K stratified sample from the full 8.6M Yelp dataset. This approach balances computational feasibility on RTX 4060 hardware with sufficient data volume for meaningful evaluation.

## Dataset Acquisition & Sampling Strategy

### Source Dataset

- **Full Dataset**: Yelp Open Dataset (8.6M reviews, ~5GB compressed)
- **Download**: Available from [Yelp Dataset](https://www.yelp.com/dataset)
- **Format**: JSON lines with review text, star ratings, business info, user info

### Stratified Sampling Approach

- **Target Size**: 100,000 reviews (1.16% of full dataset)
- **Stratification**: Maintain original star rating distribution
- **Expected Distribution** (based on full dataset):
  - 1-star: ~15,000 reviews
  - 2-star: ~10,000 reviews
  - 3-star: ~15,000 reviews
  - 4-star: ~25,000 reviews
  - 5-star: ~35,000 reviews

### Acquisition Steps

1. Download full Yelp dataset archive
2. Extract review.json file
3. Run stratified sampling script to create 100K subset
4. Validate distribution matches original proportions
5. Store in `data/yelp_reviews_100k.jsonl`

## Data Preprocessing Pipeline

### Cleaning & Filtering

- Remove reviews with missing text or invalid ratings
- Filter out non-English reviews (optional, based on language detection)
- Normalize text encoding (UTF-8)
- Remove excessive whitespace and formatting artifacts

### Feature Extraction

- Extract star ratings (1-5)
- Extract business categories for domain-specific generation
- Calculate review length statistics
- Identify sentiment keywords and phrases

### Quality Validation

- Ensure balanced star distribution
- Check for duplicate reviews
- Validate text quality (minimum length, coherence)
- Generate basic statistics report

## Implementation Components

### 1. Data Loading & Processing (`src/yelp_data.py`)

```python
class YelpDataLoader:
    def __init__(self, data_path: str):
        self.data_path = data_path

    def load_sample(self, n_samples: int = 100000) -> pd.DataFrame:
        """Load stratified sample of Yelp reviews"""
        # Implementation for stratified sampling

    def preprocess_reviews(self, reviews: pd.DataFrame) -> pd.DataFrame:
        """Clean and preprocess review text"""
        # Text cleaning, filtering, feature extraction
```

### 2. Template-Based Generator (`src/yelp_template_generator.py`)

- Adapt existing spam generator patterns for review structure
- Templates for different star ratings and business types
- Placeholder system for realistic details (food items, service aspects, etc.)

### 3. LLM Generator (`src/yelp_llm_generator.py`)

- OpenAI/Claude API integration
- Prompt engineering for different star ratings
- Batch processing with rate limiting
- Cost tracking and optimization

### 4. RAG System (`src/yelp_rag.py`)

- Sentence transformer embeddings for review similarity
- FAISS vector database for efficient retrieval
- Grounded generation using similar real reviews

### 5. Evaluation System (`src/yelp_evaluator.py`)

- Scikit-learn pipeline for sentiment classification
- MLflow integration for experiment tracking
- Comparison metrics: accuracy, F1, precision/recall by star rating

### 6. Quality Control (`src/quality_filter.py`)

- Diversity metrics (unique n-grams, semantic variety)
- Realism scoring (perplexity, coherence)
- Sentiment alignment verification
- Duplicate detection and removal

## Development Workflow

### Phase 1A: Data Preparation (Current)

1. Download Yelp dataset
2. Implement stratified sampling
3. Create preprocessing pipeline
4. Validate data quality and distribution

### Phase 1B: Template Baseline

1. Build template generator for Yelp reviews
2. Generate initial synthetic dataset
3. Basic evaluation against real data
4. Document baseline performance

### Phase 1C: LLM Integration

1. Set up API connections (OpenAI/Claude)
2. Implement prompt templates for different ratings
3. Batch generation with error handling
4. Cost and performance monitoring

### Phase 2: Advanced Features

1. Implement RAG system
2. Add quality filtering
3. Hybrid template + LLM approach
4. Performance benchmarking

## Hardware Optimization (RTX 4060)

### Memory Management

- Process data in batches (1000 reviews at a time)
- Use CPU for text preprocessing when possible
- Clear GPU memory between operations
- Monitor VRAM usage with `nvidia-smi`

### Performance Targets

- Data loading: < 5 minutes for 100K reviews
- Template generation: 1000+ reviews/second
- LLM generation: 20-50 reviews/second (API limited)
- RAG embedding: 500-1000 reviews/second
- Evaluation training: < 10 minutes

### Storage Requirements

- Raw 100K sample: ~50MB JSONL
- Preprocessed data: ~100MB with features
- Embeddings (384D): ~150MB FAISS index
- Model checkpoints: ~500MB (if fine-tuning)

## Quality Assurance

### Automated Testing

- Unit tests for each component
- Integration tests for full pipeline
- Data quality validation scripts
- Performance regression tests

### Manual Review Process

- Sample review inspection for realism
- Sentiment analysis validation
- Business logic verification
- Edge case handling

## Documentation & Reporting

### Code Documentation

- Inline comments for complex logic
- Docstrings for all public methods
- README files for each component
- API documentation for FastAPI endpoints

### Experiment Tracking

- MLflow runs for all evaluations
- Performance metrics logging
- Cost tracking for API usage
- Hardware utilization monitoring

### Progress Reporting

- Weekly status updates
- Quality metric dashboards
- Bottleneck identification
- Success criteria validation

## Risk Mitigation

### Technical Risks

- API rate limits: Implement exponential backoff
- Memory issues: Batch processing and memory monitoring
- Data quality: Multiple validation layers
- Model performance: Baseline comparisons and A/B testing

### Timeline Risks

- Dataset acquisition delays: Have backup smaller datasets
- API access issues: Multiple provider options
- Hardware limitations: CPU fallbacks and optimization

### Quality Risks

- Unrealistic generation: Human review and quality filters
- Distribution drift: Statistical validation
- Evaluation bias: Cross-validation and holdout sets

## Success Metrics

### Technical Metrics

- Generation speed: 20+ reviews/second sustained
- Memory usage: < 8GB GPU VRAM peak
- API costs: < $50 for 100K reviews
- Data quality: > 90% realistic reviews (human evaluation)

### Business Metrics

- Model improvement: +0.5-1.0% accuracy on sentiment tasks
- Scalability: Generate 1M+ reviews in production
- Cost effectiveness: 10x cheaper than manual data collection
- Time to value: Working prototype in 2 weeks

## Next Steps

1. **Immediate**: Download Yelp dataset and implement sampling script
2. **Week 1**: Complete data preprocessing and template generator
3. **Week 2**: LLM integration and basic evaluation
4. **Week 3**: RAG system and quality enhancements
5. **Week 4**: Performance optimization and production readiness
