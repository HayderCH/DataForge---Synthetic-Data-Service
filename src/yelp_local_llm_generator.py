#!/usr/bin/env python3
"""
Local LLM Generator for Yelp Reviews

Uses quantized models that can run on RTX 4060 (8GB VRAM + 8GB shared memory).
Optimized for ~12-14GB total GPU memory with 4-bit quantization.

Supported Models (RTX 4060 Compatible):
- microsoft/phi-2 (2.7B) - Best quality, ~4GB in 4-bit
- google/gemma-2b - Good quality, ~2GB in 4-bit
- distilgpt2 - Fast baseline, ~1GB
- microsoft/DialoGPT-small - Conversational, ~1GB

Requirements:
- transformers
- torch
- accelerate
- bitsandbytes (for 4-bit quantization)
"""

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    pipeline,
)
import json
from typing import List, Dict, Optional, Union
from pathlib import Path
import logging
import random
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class OptimizedLocalYelpLLMGenerator:
    """
    Optimized Local LLM generator with GPU batching and model caching.

    Features:
    - Persistent model loading (no reloads)
    - GPU batch processing for multiple prompts
    - Memory optimization for RTX 4060
    - Performance monitoring
    """

    # Class-level model cache
    _model_cache = {}
    _tokenizer_cache = {}
    _pipeline_cache = {}

    def __init__(
        self,
        model_name: str = "phi-2",
        device: str = "auto",
        max_memory: Dict[str, str] = None,
        enable_caching: bool = True,
        dynamic_batch_sizing: bool = True,
    ):
        """
        Initialize the optimized generator.

        Args:
            model_name: Model to use (phi-2, gemma-2b, distilgpt2, dialogpt-small)
            device: Device to run on (auto, cuda, cpu)
            max_memory: Memory limits per device
            enable_caching: Whether to use class-level model caching
            dynamic_batch_sizing: Whether to dynamically adjust batch size based on VRAM
        """
        self.model_name = model_name
        self.enable_caching = enable_caching
        self.dynamic_batch_sizing = dynamic_batch_sizing

        # RTX 4060 optimized memory settings
        if max_memory is None:
            max_memory = {
                0: "8GB",  # RTX 4060 VRAM
                "cpu": "8GB",  # System RAM for offloading
            }

        self.max_memory = max_memory

        # Set device
        if device == "auto":
            self.device = 0 if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        # Memory optimization settings
        self.memory_preallocated = False
        self.optimal_batch_size = 8  # Default, will be updated dynamically

        # Performance tracking
        self.generation_count = 0
        self.total_generation_time = 0.0
        self.average_generation_time = 0.0

        # Lazy initialization
        self._initialized = False

    def _get_available_vram_gb(self) -> float:
        """Get available VRAM in GB."""
        if not torch.cuda.is_available():
            return 0.0

        try:
            # Get total and used memory
            total_memory = torch.cuda.get_device_properties(0).total_memory
            reserved_memory = torch.cuda.memory_reserved(0)
            allocated_memory = torch.cuda.memory_allocated(0)

            # Available memory (leave some buffer)
            available_memory = total_memory - max(reserved_memory, allocated_memory)
            available_gb = available_memory / (1024**3)

            # Reserve 1GB buffer for stability
            return max(0.0, available_gb - 1.0)
        except Exception as e:
            logger.warning(f"Could not get VRAM info: {e}")
            return 6.0  # Conservative default for RTX 4060

    def _calculate_optimal_batch_size(self, max_new_tokens: int = 120) -> int:
        """
        Calculate optimal batch size based on available VRAM and model requirements.

        Args:
            max_new_tokens: Maximum tokens to generate per prompt

        Returns:
            Optimal batch size for current memory conditions
        """
        if not self.dynamic_batch_sizing:
            return 16  # Default conservative size

        available_vram_gb = self._get_available_vram_gb()

        # Estimate memory per prompt (rough calculation for Phi-2)
        # Base model: ~4GB in 4-bit
        # Per token generation: ~0.5-1GB additional for KV cache
        # Per prompt: ~50-100MB for input processing

        # Conservative estimate: ~200MB per prompt for generation
        memory_per_prompt_mb = 200

        # Calculate max batch size based on available memory
        max_batch_by_memory = int((available_vram_gb * 1024) / memory_per_prompt_mb)

        # Apply constraints
        optimal_batch = min(
            max_batch_by_memory,
            64,  # Hard upper limit for stability
            max(1, int(available_vram_gb * 8)),  # Scale with available VRAM
        )

        logger.info(
            f"📊 VRAM: {available_vram_gb:.1f}GB available, "
            f"Optimal batch size: {optimal_batch}"
        )

        return optimal_batch

    def _preallocate_memory(self):
        """Pre-allocate memory for consistent performance."""
        if self.memory_preallocated or not torch.cuda.is_available():
            return

        try:
            # Warm up GPU memory
            logger.info("🔥 Pre-allocating GPU memory for optimal performance...")

            # Allocate a small tensor to initialize CUDA context
            test_tensor = torch.zeros((1, 1), device=self.device)
            del test_tensor

            # Clear any cached allocations
            torch.cuda.empty_cache()

            # Pre-allocate some memory for stability
            if hasattr(self, "pipeline") and self.pipeline.model:
                # Move model to GPU if not already there
                self.pipeline.model.to(self.device)

                # Do a small forward pass to initialize kernels
                with torch.no_grad():
                    dummy_input = torch.randint(
                        0, self.tokenizer.vocab_size, (1, 10), device=self.device
                    )
                    self.pipeline.model(dummy_input)

            self.memory_preallocated = True
            logger.info("✅ Memory pre-allocation complete")

        except Exception as e:
            logger.warning(f"Memory pre-allocation failed: {e}")
            self.memory_preallocated = False

    def _initialize_model(self):
        """Initialize model with caching."""
        if self._initialized:
            return

        cache_key = f"{self.model_name}_{self.device}"

        try:
            if self.enable_caching and cache_key in self._model_cache:
                logger.info(f"🔄 Using cached {self.model_name} model")
                self.tokenizer = self._tokenizer_cache[cache_key]
                self.pipeline = self._pipeline_cache[cache_key]
            else:
                logger.info(f"🚀 Loading {self.model_name} with 4-bit quantization...")

                # 4-bit quantization config for RTX 4060
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                )

                # Load tokenizer
                self.tokenizer = AutoTokenizer.from_pretrained(
                    self.model_name, trust_remote_code=True
                )

                # Add padding token if missing
                if self.tokenizer.pad_token is None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token

                # Load model with quantization
                model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    quantization_config=quantization_config,
                    device_map="auto",
                    max_memory=self.max_memory,
                    trust_remote_code=True,
                    torch_dtype=torch.float16,
                )

                # Create optimized pipeline for batching
                self.pipeline = pipeline(
                    "text-generation",
                    model=model,
                    tokenizer=self.tokenizer,
                    max_new_tokens=150,
                    temperature=0.7,
                    top_p=0.9,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id,
                    return_full_text=False,
                    batch_size=8,  # Enable batching
                )

                # Cache the model if enabled
                if self.enable_caching:
                    self._model_cache[cache_key] = model
                    self._tokenizer_cache[cache_key] = self.tokenizer
                    self._pipeline_cache[cache_key] = self.pipeline
                    logger.info(f"💾 Cached {self.model_name} model for future use")

                # Pre-allocate memory for optimal performance
                self._preallocate_memory()

                # Calculate optimal batch size for current memory conditions
                self.optimal_batch_size = self._calculate_optimal_batch_size()

                logger.info(
                    f"✅ {self.model_name} loaded and optimized (batch_size: {self.optimal_batch_size})"
                )

            self._initialized = True

        except Exception as e:
            logger.error(f"❌ Failed to initialize {self.model_name}: {e}")
            raise

    def generate_batch_gpu(
        self,
        prompts: List[str],
        max_new_tokens: int = 120,
        batch_size: int = None,
    ) -> List[str]:
        """
        Generate reviews using direct GPU batching with dynamic memory optimization.

        Args:
            prompts: List of prompts to generate from
            max_new_tokens: Maximum tokens per generation
            batch_size: Batch size for GPU processing (None = auto-calculate)

        Returns:
            List of generated review texts
        """
        self._initialize_model()

        # Use dynamic batch sizing if not specified
        if batch_size is None:
            batch_size = self.optimal_batch_size

        # Adjust batch size based on prompt count
        effective_batch_size = min(batch_size, len(prompts))

        start_time = time.time()
        results = []

        try:
            # Use direct model access for better batching performance
            model = self.pipeline.model
            tokenizer = self.tokenizer

            # Process prompts in optimized batches
            logger.info(
                f"🚀 Processing {len(prompts)} prompts in GPU batches "
                f"(size: {effective_batch_size})"
            )

            for i in range(0, len(prompts), effective_batch_size):
                batch_prompts = prompts[i : i + effective_batch_size]

                # Tokenize batch
                inputs = tokenizer(
                    batch_prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=512,
                ).to(self.device)

                # Generate batch
                with torch.no_grad():
                    generated_ids = model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        temperature=0.7,
                        top_p=0.9,
                        do_sample=True,
                        pad_token_id=tokenizer.eos_token_id,
                        num_return_sequences=1,
                        use_cache=True,
                    )

                # Decode batch
                batch_texts = tokenizer.batch_decode(
                    generated_ids[:, inputs["input_ids"].shape[1] :],
                    skip_special_tokens=True,
                )

                # Clean and collect results
                for text in batch_texts:
                    cleaned_text = self._clean_generated_text(text)
                    results.append(cleaned_text)

            # Update performance metrics
            generation_time = time.time() - start_time
            self.generation_count += len(prompts)
            self.total_generation_time += generation_time
            self.average_generation_time = (
                self.total_generation_time / self.generation_count
            )

            logger.info(
                f"⚡ GPU batched {len(prompts)} reviews in {generation_time:.2f}s "
                f"({len(prompts)/generation_time:.2f} reviews/sec, batch_size: {effective_batch_size})"
            )

            return results

        except Exception as e:
            logger.error(f"GPU batch generation failed: {e}")
            # Fallback to individual generation
            return self._generate_fallback(prompts, max_new_tokens)

    def get_memory_stats(self) -> Dict[str, float]:
        """Get current memory usage statistics."""
        stats = {
            "available_vram_gb": self._get_available_vram_gb(),
            "optimal_batch_size": self.optimal_batch_size,
            "memory_preallocated": self.memory_preallocated,
        }

        if torch.cuda.is_available():
            stats.update(
                {
                    "total_vram_gb": torch.cuda.get_device_properties(0).total_memory
                    / (1024**3),
                    "reserved_vram_gb": torch.cuda.memory_reserved(0) / (1024**3),
                    "allocated_vram_gb": torch.cuda.memory_allocated(0) / (1024**3),
                }
            )

        return stats

    def get_performance_stats(self) -> Dict[str, float]:
        """Get performance and memory statistics."""
        stats = {
            "generation_count": self.generation_count,
            "total_generation_time": self.total_generation_time,
            "average_generation_time": self.average_generation_time,
            "average_reviews_per_second": (
                self.generation_count / self.total_generation_time
                if self.total_generation_time > 0
                else 0.0
            ),
            "optimal_batch_size": self.optimal_batch_size,
            "memory_preallocated": self.memory_preallocated,
            "available_vram_gb": self._get_available_vram_gb(),
        }

        if torch.cuda.is_available():
            stats.update(
                {
                    "total_vram_gb": torch.cuda.get_device_properties(0).total_memory
                    / (1024**3),
                    "reserved_vram_gb": torch.cuda.memory_reserved(0) / (1024**3),
                    "allocated_vram_gb": torch.cuda.memory_allocated(0) / (1024**3),
                }
            )

        return stats

    def _generate_fallback(self, prompts: List[str], max_new_tokens: int) -> List[str]:
        """Fallback generation for individual prompts."""
        results = []
        for prompt in prompts:
            try:
                outputs = self.pipeline(
                    prompt,
                    max_new_tokens=max_new_tokens,
                    num_return_sequences=1,
                    truncation=True,
                )
                review_text = outputs[0]["generated_text"].strip()
                review_text = self._clean_generated_text(review_text)
                results.append(review_text)
            except Exception as e:
                logger.warning(f"Failed to generate for prompt: {e}")
                results.append("Error generating review.")

        return results

    def _clean_generated_text(self, text: str) -> str:
        """Clean up the generated text to make it more review-like."""
        # Remove common artifacts
        text = text.strip()

        # Remove incomplete sentences at the end
        sentences = text.split(".")
        if len(sentences) > 1 and len(sentences[-1].strip()) < 10:
            sentences = sentences[:-1]
            text = ".".join(sentences) + "."

        # Capitalize first letter
        if text:
            text = text[0].upper() + text[1:]

        # Ensure it ends with punctuation
        if text and not text.endswith((".", "!", "?")):
            text += "."

        return text

    def get_performance_stats(self) -> Dict[str, float]:
        """Get current performance statistics."""
        return {
            "total_generations": self.generation_count,
            "total_time_seconds": self.total_generation_time,
            "average_time_per_review": self.average_generation_time,
            "reviews_per_second": (
                self.generation_count / self.total_generation_time
                if self.total_generation_time > 0
                else 0
            ),
        }

    @classmethod
    def clear_cache(cls):
        """Clear the model cache to free memory."""
        cls._model_cache.clear()
        cls._tokenizer_cache.clear()
        cls._pipeline_cache.clear()

        # Force garbage collection
        import gc

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        logger.info("🧹 Model cache cleared")


class LocalYelpLLMGenerator:
    """
    Local LLM generator optimized for RTX 4060 hardware constraints.

    Uses 4-bit quantization to fit models within 8GB VRAM limit.
    """

    # RTX 4060 Compatible Models (tested for ~12-14GB total memory)
    SUPPORTED_MODELS = {
        "phi-2": {
            "model_id": "microsoft/phi-2",
            "size": "2.7B",
            "memory_4bit": "~4GB",
            "quality": "High",
            "speed": "Medium",
            "description": "Best quality for review generation",
        },
        "gemma-2b": {
            "model_id": "google/gemma-2b",
            "size": "2B",
            "memory_4bit": "~2GB",
            "quality": "Good",
            "speed": "Fast",
            "description": "Balanced quality and speed",
        },
        "distilgpt2": {
            "model_id": "distilgpt2",
            "size": "82M",
            "memory_4bit": "~1GB",
            "quality": "Medium",
            "speed": "Very Fast",
            "description": "Fast baseline, good for testing",
        },
        "dialogpt-small": {
            "model_id": "microsoft/DialoGPT-small",
            "size": "117M",
            "memory_4bit": "~1GB",
            "quality": "Medium",
            "speed": "Fast",
            "description": "Conversational style, good for reviews",
        },
    }


class LegacyLocalYelpLLMGenerator:
    """
    Legacy Local LLM generator optimized for RTX 4060 hardware constraints.

    Uses 4-bit quantization to fit models within 8GB VRAM limit.
    """

    # RTX 4060 Compatible Models (tested for ~12-14GB total memory)
    SUPPORTED_MODELS = {
        "phi-2": {
            "model_id": "microsoft/phi-2",
            "size": "2.7B",
            "memory_4bit": "~4GB",
            "quality": "High",
            "speed": "Medium",
            "description": "Best quality for review generation",
        },
        "gemma-2b": {
            "model_id": "google/gemma-2b",
            "size": "2B",
            "memory_4bit": "~2GB",
            "quality": "Good",
            "speed": "Fast",
            "description": "Balanced quality and speed",
        },
        "distilgpt2": {
            "model_id": "distilgpt2",
            "size": "82M",
            "memory_4bit": "~1GB",
            "quality": "Medium",
            "speed": "Very Fast",
            "description": "Fast baseline, good for testing",
        },
        "dialogpt-small": {
            "model_id": "microsoft/DialoGPT-small",
            "size": "117M",
            "memory_4bit": "~1GB",
            "quality": "Medium",
            "speed": "Fast",
            "description": "Conversational style, good for reviews",
        },
    }

    def __init__(
        self,
        model_name: str = "phi-2",
        device: str = "auto",
        max_memory: Dict[str, str] = None,
    ):
        """
        Initialize the local LLM generator.

        Args:
            model_name: Model to use (phi-2, gemma-2b, distilgpt2, dialogpt-small)
            device: Device to run on (auto, cuda, cpu)
            max_memory: Memory limits per device
        """
        if model_name not in self.SUPPORTED_MODELS:
            raise ValueError(
                f"Unsupported model: {model_name}. "
                f"Available: {list(self.SUPPORTED_MODELS.keys())}"
            )

        self.model_name = model_name
        self.model_info = self.SUPPORTED_MODELS[model_name]
        self.model_id = self.model_info["model_id"]

        # RTX 4060 optimized memory settings
        if max_memory is None:
            max_memory = {
                0: "8GB",  # RTX 4060 VRAM (use integer for device)
                "cpu": "8GB",  # System RAM for offloading
            }

        self.max_memory = max_memory

        # Set device
        if device == "auto":
            self.device = 0 if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        # Initialize model attributes (lazy loading for multiprocessing compatibility)
        self.tokenizer = None
        self.pipeline = None
        self._model_loaded = False

    def load_model(self):
        """Load the quantized model for RTX 4060."""
        try:
            logger.info(f"Loading {self.model_name} with 4-bit quantization...")

            # 4-bit quantization config for RTX 4060
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )

            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_id, trust_remote_code=True
            )

            # Add padding token if missing (common with smaller models)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            # Load model with quantization
            model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                quantization_config=quantization_config,
                device_map="auto",  # Let accelerate handle device placement
                max_memory=self.max_memory,
                trust_remote_code=True,
                torch_dtype=torch.float16,
            )

            # Create text generation pipeline
            self.pipeline = pipeline(
                "text-generation",
                model=model,
                tokenizer=self.tokenizer,
                max_new_tokens=150,  # Limit for review length
                temperature=0.7,  # Creativity balance
                top_p=0.9,  # Nucleus sampling
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
            )

            logger.info(f"✅ {self.model_name} loaded successfully")
            logger.info(f"Memory usage: ~{self.model_info['memory_4bit']}")

            # Mark model as loaded
            self._model_loaded = True

        except Exception as e:
            logger.error(f"❌ Failed to load {self.model_name}: {e}")
            logger.info("💡 Troubleshooting:")
            logger.info("   1. Ensure you have enough RAM (~16GB recommended)")
            logger.info("   2. Try a smaller model: distilgpt2 or gemma-2b")
            logger.info("   3. Check GPU memory: nvidia-smi")
            raise

    def generate_review(
        self, stars: int, business_type: str = "restaurant", max_length: int = 120
    ) -> str:
        """
        Generate a single Yelp review using the local LLM.

        Args:
            stars: Star rating (1-5)
            business_type: Type of business
            max_length: Maximum review length

        Returns:
            Generated review text
        """
        # Lazy load model if not already loaded (multiprocessing compatible)
        if not self._model_loaded:
            self.load_model()

        # Create prompt based on star rating
        prompt = self._create_prompt(stars, business_type)

        try:
            # Generate review
            outputs = self.pipeline(
                prompt,
                max_new_tokens=max_length,
                num_return_sequences=1,
                truncation=True,
                return_full_text=False,
            )

            review_text = outputs[0]["generated_text"].strip()

            # Clean up the generated text
            review_text = self._clean_generated_text(review_text)

            return review_text

        except Exception as e:
            logger.error(f"Generation failed: {e}")
            return f"Error generating review: {e}"

    def _create_prompt(self, stars: int, business_type: str) -> str:
        """Create a targeted prompt for the specific star rating and business type."""

        # Star rating descriptors
        star_descriptors = {
            1: "terrible, awful, horrible experience with major problems",
            2: "poor, disappointing experience with significant issues",
            3: "mediocre, average experience with some good and bad aspects",
            4: "good, positive experience with minor issues",
            5: "excellent, amazing, outstanding experience with everything perfect",
        }

        # Business type context
        business_contexts = {
            "restaurant": "a restaurant meal including food quality, service, atmosphere, and value",
            "bar": "a bar or pub experience including drinks, service, atmosphere, and crowd",
            "cafe": "a cafe experience including coffee/tea, pastries, service, and ambiance",
            "hotel": "a hotel stay including room quality, service, amenities, and overall experience",
            "retail": "a shopping experience including products, service, store atmosphere, and value",
        }

        business_context = business_contexts.get(business_type, "a business experience")

        prompt = f"""Write a realistic {stars}-star Yelp review for {business_context}.

The review should be:
- Authentic customer language ({star_descriptors[stars]})
- 2-4 sentences long
- Specific details about the experience
- Natural writing style

Review:"""

        return prompt

    def _clean_generated_text(self, text: str) -> str:
        """Clean up the generated text to make it more review-like."""

        # Remove common artifacts
        text = text.strip()

        # Remove incomplete sentences at the end
        sentences = text.split(".")
        if len(sentences) > 1 and len(sentences[-1].strip()) < 10:
            sentences = sentences[:-1]
            text = ".".join(sentences) + "."

        # Capitalize first letter
        if text:
            text = text[0].upper() + text[1:]

        # Ensure it ends with punctuation
        if text and not text.endswith((".", "!", "?")):
            text += "."

        return text

    def generate_batch(
        self,
        count: int,
        stars: Optional[int] = None,
        business_type: str = "restaurant",
        balanced: bool = True,
    ) -> List[Dict]:
        """
        Generate a batch of reviews.

        Args:
            count: Number of reviews to generate
            stars: Fixed star rating (if None, random/balanced)
            business_type: Business type for all reviews
            balanced: Balance across star ratings if stars=None

        Returns:
            List of review dictionaries
        """
        reviews = []

        if balanced and stars is None:
            # Generate balanced across star ratings
            stars_per_rating = count // 5
            extra = count % 5

            star_counts = {}
            for s in range(1, 6):
                star_counts[s] = stars_per_rating
            # Add extras to higher ratings (more common)
            for s in range(5, 5 - extra, -1):
                star_counts[s] += 1

            for star_rating, star_count in star_counts.items():
                logger.info(f"Generating {star_count} {star_rating}-star reviews...")
                for _ in range(star_count):
                    review_text = self.generate_review(star_rating, business_type)
                    reviews.append(
                        {
                            "text": review_text,
                            "stars": star_rating,
                            "business_type": business_type,
                            "generator": f"local-{self.model_name}",
                        }
                    )
        else:
            # Generate with fixed or random stars
            target_stars = stars or random.randint(1, 5)
            logger.info(f"Generating {count} {target_stars}-star reviews...")

            for _ in range(count):
                star_rating = stars if stars else random.randint(1, 5)
                review_text = self.generate_review(star_rating, business_type)
                reviews.append(
                    {
                        "text": review_text,
                        "stars": star_rating,
                        "business_type": business_type,
                        "generator": f"local-{self.model_name}",
                    }
                )

        # Shuffle to mix star ratings
        random.shuffle(reviews)

        logger.info(f"✅ Generated {len(reviews)} reviews with {self.model_name}")
        return reviews

    def save_reviews(self, reviews: List[Dict], filepath: str):
        """Save generated reviews to JSONL file."""
        filepath = Path(filepath)
        filepath.parent.mkdir(exist_ok=True)

        with open(filepath, "w", encoding="utf-8") as f:
            for review in reviews:
                json.dump(review, f, ensure_ascii=False)
                f.write("\n")

        logger.info(f"💾 Saved {len(reviews)} reviews to {filepath}")

    def get_model_info(self) -> Dict:
        """Get information about the current model."""
        return {
            "model_name": self.model_name,
            "model_id": self.model_id,
            "size": self.model_info["size"],
            "memory_usage": self.model_info["memory_4bit"],
            "quality": self.model_info["quality"],
            "speed": self.model_info["speed"],
            "description": self.model_info["description"],
        }


def test_models():
    """Test which models can load on the current system."""
    print("🧪 Testing RTX 4060 Compatible Models")
    print("=" * 50)

    for model_name in LocalYelpLLMGenerator.SUPPORTED_MODELS.keys():
        try:
            print(f"\n🧪 Testing {model_name}...")
            generator = LocalYelpLLMGenerator(model_name)
            generator.load_model()

            # Quick test generation
            test_review = generator.generate_review(5, "restaurant", max_length=50)
            print(f"✅ {model_name}: Working")
            print(f"   Sample: {test_review[:80]}...")

        except Exception as e:
            print(f"❌ {model_name}: Failed - {str(e)[:100]}")


if __name__ == "__main__":
    # Test model loading
    test_models()

    # Example usage with best model
    print("\n🚀 Example Generation with Phi-2")
    print("=" * 40)

    try:
        generator = LocalYelpLLMGenerator("phi-2")
        reviews = generator.generate_batch(count=3, balanced=True)

        for i, review in enumerate(reviews, 1):
            print(f"{i}. {review['stars']}⭐: {review['text'][:100]}...")

        # Save example
        generator.save_reviews(reviews, "data/synthetic/yelp_local_llm_reviews.jsonl")

    except Exception as e:
        print(f"❌ Phi-2 generation failed: {e}")
        print("💡 Try a smaller model like 'gemma-2b' or 'distilgpt2'")
