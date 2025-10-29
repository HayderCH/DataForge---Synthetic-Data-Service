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

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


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
