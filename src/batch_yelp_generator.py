"""
DataForge Batch Yelp Generator

Batch processing orchestrator for Yelp review generation with performance optimization.
Supports concurrent generation, progress tracking, and memory management for RTX 4060.
"""

import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Dict, List, Optional, Any
import psutil
import torch
import gc

from src.yelp_template_generator import YelpTemplateGenerator
from src.yelp_local_llm_generator import LocalYelpLLMGenerator
from src.yelp_rag_generator import YelpRAGGenerator
from src.hybrid_yelp_generator import HybridYelpGenerator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class BatchConfig:
    """Configuration for batch generation."""

    generator_type: str  # "template", "llm", "hybrid", "rag"
    model_name: str = "phi-2"  # For LLM-based generators
    batch_size: int = 100
    max_concurrent: int = 2  # RTX 4060 optimization
    memory_limit_gb: float = 6.0  # Leave 2GB for system
    progress_callback: Optional[callable] = None


@dataclass
class BatchResult:
    """Result of batch generation."""

    total_generated: int
    total_time: float
    avg_time_per_review: float
    memory_peak_gb: float
    success_rate: float
    reviews: List[Dict[str, Any]]
    # Quality metrics
    quality_summary: Optional[Dict[str, Any]] = None
    # Regeneration statistics
    regeneration_stats: Optional[Dict[str, Any]] = None


class BatchYelpGenerator:
    """
    Orchestrator for batch Yelp review generation with performance optimization.
    """

    def __init__(self, config: BatchConfig):
        self.config = config
        self.generator = None
        self.executor = ThreadPoolExecutor(max_workers=config.max_concurrent)
        self._memory_monitor = MemoryMonitor()

    def _initialize_generator(self):
        """Initialize the appropriate generator based on config."""
        logger.info(f"Initializing {self.config.generator_type} generator...")

        if self.config.generator_type == "template":
            self.generator = YelpTemplateGenerator()
        elif self.config.generator_type == "llm":
            self.generator = LocalYelpLLMGenerator(self.config.model_name)
        elif self.config.generator_type == "hybrid":
            self.generator = HybridYelpGenerator()
        elif self.config.generator_type == "rag":
            self.generator = YelpRAGGenerator()
        else:
            raise ValueError(f"Unknown generator type: {self.config.generator_type}")

        logger.info("✅ Generator initialized successfully")

    async def generate_batch_async(
        self, stars: List[int], counts: List[int]
    ) -> BatchResult:
        """
        Generate a batch of reviews asynchronously.

        Args:
            stars: List of star ratings (1-5)
            counts: Number of reviews to generate for each star rating

        Returns:
            BatchResult with generation statistics
        """
        if not self.generator:
            self._initialize_generator()

        start_time = time.time()
        total_reviews = sum(counts)
        generated_reviews = []

        logger.info(f"🚀 Starting batch generation: {total_reviews} reviews")
        logger.info(f"   Generator: {self.config.generator_type}")
        logger.info(f"   Concurrent workers: {self.config.max_concurrent}")

        # Create generation tasks
        tasks = []
        for star, count in zip(stars, counts):
            # Split into batches for memory management
            for i in range(0, count, self.config.batch_size):
                batch_count = min(self.config.batch_size, count - i)
                task = self._generate_star_batch_async(star, batch_count)
                tasks.append(task)

        # Execute tasks with concurrency control
        semaphore = asyncio.Semaphore(self.config.max_concurrent)

        async def execute_with_semaphore(task):
            async with semaphore:
                return await task

        # Process tasks
        completed = 0
        for coro in asyncio.as_completed(
            [execute_with_semaphore(task) for task in tasks]
        ):
            batch_reviews = await coro
            generated_reviews.extend(batch_reviews)
            completed += len(batch_reviews)

            if self.config.progress_callback:
                progress = completed / total_reviews
                self.config.progress_callback(
                    progress, f"Generated {completed}/{total_reviews} reviews"
                )

            # Memory management
            if self._memory_monitor.get_memory_usage() > self.config.memory_limit_gb:
                logger.warning("Memory limit reached, forcing garbage collection")
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        # Calculate statistics
        total_time = time.time() - start_time
        memory_peak = self._memory_monitor.memory_peak

        result = BatchResult(
            total_generated=len(generated_reviews),
            total_time=total_time,
            avg_time_per_review=(
                total_time / len(generated_reviews) if generated_reviews else 0
            ),
            memory_peak_gb=memory_peak,
            success_rate=len(generated_reviews) / total_reviews,
            reviews=generated_reviews,
        )

        logger.info("✅ Batch generation completed!")
        logger.info(f"   Total time: {total_time:.2f}s")
        logger.info(f"   Avg time/review: {result.avg_time_per_review:.3f}s")
        logger.info(f"   Peak memory: {memory_peak:.2f}GB")
        logger.info(f"   Success rate: {result.success_rate:.1%}")

        return result

    async def _generate_star_batch_async(
        self, stars: int, count: int
    ) -> List[Dict[str, Any]]:
        """Generate a batch of reviews for a specific star rating."""
        loop = asyncio.get_event_loop()

        def generate_sync():
            reviews = []
            for _ in range(count):
                review = self.generator.generate_review(stars)
                reviews.append(
                    {
                        "stars": stars,
                        "text": review,
                        "business_type": "restaurant",  # Default for now
                    }
                )
            return reviews

        # Run generation in thread pool to avoid blocking
        reviews = await loop.run_in_executor(self.executor, generate_sync)
        return reviews

    def generate_batch_sync(self, stars: List[int], counts: List[int]) -> BatchResult:
        """Synchronous wrapper for batch generation."""
        return asyncio.run(self.generate_batch_async(stars, counts))


class MemoryMonitor:
    """Monitor memory usage during generation."""

    def __init__(self):
        self.memory_peak = 0.0
        self.process = psutil.Process()

    def get_memory_usage(self) -> float:
        """Get current memory usage in GB."""
        memory_gb = self.process.memory_info().rss / (1024**3)
        self.memory_peak = max(self.memory_peak, memory_gb)
        return memory_gb


# Convenience functions for common use cases
def generate_template_batch(
    stars: List[int], counts: List[int], batch_size: int = 100
) -> BatchResult:
    """Generate batch using template generator."""
    config = BatchConfig(generator_type="template", batch_size=batch_size)
    generator = BatchYelpGenerator(config)
    return generator.generate_batch_sync(stars, counts)


def generate_llm_batch(
    stars: List[int], counts: List[int], model_name: str = "phi-2", batch_size: int = 50
) -> BatchResult:
    """Generate batch using LLM generator."""
    config = BatchConfig(
        generator_type="llm",
        model_name=model_name,
        batch_size=batch_size,
        max_concurrent=1,
    )
    generator = BatchYelpGenerator(config)
    return generator.generate_batch_sync(stars, counts)


def generate_hybrid_batch(
    stars: List[int], counts: List[int], batch_size: int = 50
) -> BatchResult:
    """Generate batch using hybrid generator."""
    config = BatchConfig(generator_type="hybrid", batch_size=batch_size)
    generator = BatchYelpGenerator(config)
    return generator.generate_batch_sync(stars, counts)


def generate_rag_batch(
    stars: List[int], counts: List[int], batch_size: int = 50
) -> BatchResult:
    """Generate batch using RAG generator."""
    config = BatchConfig(generator_type="rag", batch_size=batch_size)
    generator = BatchYelpGenerator(config)
    return generator.generate_batch_sync(stars, counts)


# Async wrapper functions for API usage
async def generate_template_batch_async(
    stars: List[int], counts: List[int], batch_size: int = 100
) -> BatchResult:
    """Generate batch using template generator (async wrapper)."""
    config = BatchConfig(generator_type="template", batch_size=batch_size)
    generator = BatchYelpGenerator(config)
    return await generator.generate_batch_async(stars, counts)


async def generate_llm_batch_async(
    stars: List[int], counts: List[int], model_name: str = "phi-2", batch_size: int = 50
) -> BatchResult:
    """Generate batch using LLM generator (async wrapper)."""
    config = BatchConfig(
        generator_type="llm",
        model_name=model_name,
        batch_size=batch_size,
        max_concurrent=1,
    )
    generator = BatchYelpGenerator(config)
    return await generator.generate_batch_async(stars, counts)


async def generate_hybrid_batch_async(
    stars: List[int], counts: List[int], batch_size: int = 50
) -> BatchResult:
    """Generate batch using hybrid generator (async wrapper)."""
    config = BatchConfig(generator_type="hybrid", batch_size=batch_size)
    generator = BatchYelpGenerator(config)
    return await generator.generate_batch_async(stars, counts)


async def generate_rag_batch_async(
    stars: List[int], counts: List[int], batch_size: int = 50
) -> BatchResult:
    """Generate batch using RAG generator (async wrapper)."""
    config = BatchConfig(generator_type="rag", batch_size=batch_size)
    generator = BatchYelpGenerator(config)
    return await generator.generate_batch_async(stars, counts)


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)

    # Generate 100 reviews per star rating using Phi-2
    stars = [1, 2, 3, 4, 5]
    counts = [100, 100, 100, 100, 100]

    print("🚀 Testing batch generation with Phi-2 LLM...")

    def progress_callback(progress, message):
        print(f"📊 {progress:.1%} - {message}")

    config = BatchConfig(
        generator_type="llm",
        model_name="phi-2",
        batch_size=20,
        max_concurrent=1,
        progress_callback=progress_callback,
    )

    generator = BatchYelpGenerator(config)
    result = generator.generate_batch_sync(stars, counts)

    print("\n✅ Batch generation completed!")
    print(f"   Generated: {result.total_generated} reviews")
    print(f"   Total time: {result.total_time:.2f}s")
    print(f"   Avg time/review: {result.avg_time_per_review:.3f}s")
    print(f"   Peak memory: {result.memory_peak_gb:.2f}GB")
    print(f"   Success rate: {result.success_rate:.1%}")
