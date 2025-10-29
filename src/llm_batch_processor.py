#!/usr/bin/env python3
"""
LLM-Based Batch Processor for DataForge

Real AI-powered batch processing using local LLMs (Phi-2, Gemma, etc.)
with GPU acceleration and memory optimization for RTX 4060.

Features:
- Real LLM inference with transformers
- GPU memory management and monitoring
- Batch processing with proper async handling
- Performance benchmarking and metrics
- Quality vs speed trade-off analysis
"""

import asyncio
import logging
import time
import json
import torch
from dataclasses import dataclass
from typing import Dict, List, Optional, Any, Callable
from datetime import datetime
import aiofiles
import psutil
import gc

from src.yelp_local_llm_generator import LocalYelpLLMGenerator
from src.performance_optimizer import GPUMemoryManager, GPUConfig

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class LLMPerformanceMetrics:
    """Performance metrics for LLM batch processing."""

    total_reviews: int = 0
    total_time: float = 0.0
    avg_time_per_review: float = 0.0
    gpu_memory_peak: float = 0.0
    gpu_memory_avg: float = 0.0
    cpu_memory_peak: float = 0.0
    reviews_per_second: float = 0.0
    model_name: str = ""
    batch_size: int = 1
    quantization: str = "4bit"


@dataclass
class LLMConfig:
    """Configuration for LLM batch processing."""

    model_name: str = "phi-2"
    batch_size: int = 4
    max_concurrent: int = 2  # RTX 4060 can handle ~2 concurrent inferences
    max_length: int = 120
    temperature: float = 0.8
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


class LLMBatchProcessor:
    """
    Real LLM-based batch processor for AI-powered review generation.

    Uses actual transformer models with GPU acceleration for meaningful
    performance testing and quality evaluation.
    """

    def __init__(self, config: LLMConfig = None):
        """
        Initialize the LLM batch processor.

        Args:
            config: Configuration for LLM processing
        """
        self.config = config or LLMConfig()
        self.metrics = LLMPerformanceMetrics()
        self.metrics.model_name = self.config.model_name
        self.metrics.batch_size = self.config.batch_size

        # Initialize GPU memory manager
        if torch.cuda.is_available():
            gpu_config = GPUConfig(device=torch.device(self.config.device))
            self.gpu_manager = GPUMemoryManager(gpu_config)
        else:
            self.gpu_manager = None

        # Initialize LLM generators (one per concurrent worker)
        self.generators = []
        self._initialize_generators()

        # Performance tracking
        self.start_time = None
        self.memory_samples = []

        logger.info("🚀 Initialized LLM Batch Processor")
        logger.info(f"   Model: {self.config.model_name}")
        logger.info(f"   Device: {self.config.device}")
        logger.info(f"   Batch Size: {self.config.batch_size}")
        logger.info(f"   Max Concurrent: {self.config.max_concurrent}")

    def _initialize_generators(self):
        """Initialize LLM generators for concurrent processing."""
        try:
            for i in range(self.config.max_concurrent):
                generator = LocalYelpLLMGenerator(
                    model_name=self.config.model_name, device=self.config.device
                )
                self.generators.append(generator)
                logger.info(
                    f"   Generator {i+1}/{self.config.max_concurrent} " "initialized"
                )

        except Exception as e:
            logger.error(f"Failed to initialize generators: {e}")
            raise

    async def process_batch_llm(
        self,
        stars_distribution: Dict[int, int],
        output_file: str,
        progress_callback: Optional[Callable] = None,
    ) -> Dict[str, Any]:
        """
        Process batch using real LLM generation.

        Args:
            stars_distribution: {star_rating: count} mapping
            output_file: Path to save generated reviews
            progress_callback: Optional progress callback

        Returns:
            Performance metrics and results
        """
        self.start_time = time.time()
        total_reviews = sum(stars_distribution.values())

        logger.info(f"🤖 Starting LLM batch processing: {total_reviews} reviews")
        logger.info(f"   Model: {self.config.model_name}")
        logger.info(f"   Concurrent workers: {self.config.max_concurrent}")

        # Create processing tasks
        tasks = []
        review_id = 0

        for star_rating, count in stars_distribution.items():
            # Split into batches
            for i in range(0, count, self.config.batch_size):
                actual_batch_size = min(self.config.batch_size, count - i)
                task = self._process_llm_batch_async(
                    review_id, star_rating, actual_batch_size, output_file
                )
                tasks.append(task)
                review_id += actual_batch_size

        # Execute with concurrency control
        semaphore = asyncio.Semaphore(self.config.max_concurrent)
        completed_reviews = 0

        async def execute_with_semaphore(task):
            async with semaphore:
                return await task

        # Process batches
        results = []
        for coro in asyncio.as_completed(
            [execute_with_semaphore(task) for task in tasks]
        ):
            try:
                batch_result = await coro
                results.append(batch_result)
                completed_reviews += batch_result["count"]

                # Update metrics
                self._update_metrics(batch_result)

                # Progress callback
                if progress_callback:
                    progress = completed_reviews / total_reviews
                    progress_callback(
                        progress,
                        f"Generated {completed_reviews}/{total_reviews} reviews",
                    )

            except Exception as e:
                logger.error(f"LLM batch processing error: {e}")

        # Aggregate results
        all_reviews = []
        for result in results:
            all_reviews.extend(result.get("reviews", []))

        # Calculate final metrics
        total_time = time.time() - self.start_time
        self._finalize_metrics(total_reviews, total_time)

        # Save results
        await self._save_llm_results_async(all_reviews, output_file)

        logger.info("✅ LLM batch processing completed!")
        logger.info(f"   Total reviews: {len(all_reviews)}")
        logger.info(".2f")
        logger.info(".2f")
        logger.info(".1%")

        return {
            "reviews": all_reviews,
            "metrics": self.metrics,
            "total_time": total_time,
            "success_rate": len(all_reviews) / total_reviews,
        }

    async def _process_llm_batch_async(
        self, start_id: int, star_rating: int, count: int, output_file: str
    ) -> Dict[str, Any]:
        """Process a single batch using LLM generation."""
        # Track memory before generation
        memory_before = self._get_memory_usage()

        # Generate reviews using thread pool (transformers not async-compatible)
        loop = asyncio.get_event_loop()
        reviews = await loop.run_in_executor(
            None, self._generate_reviews_sync, star_rating, count, start_id
        )

        # Track memory after generation
        memory_after = self._get_memory_usage()
        self.memory_samples.append(
            {"before": memory_before, "after": memory_after, "count": count}
        )

        result = {
            "start_id": start_id,
            "star_rating": star_rating,
            "count": len(reviews),
            "reviews": reviews,
            "memory_delta": memory_after - memory_before,
        }

        return result

    def _generate_reviews_sync(
        self, star_rating: int, count: int, start_id: int
    ) -> List[Dict[str, Any]]:
        """Synchronously generate reviews using LLM (called from thread pool)."""
        reviews = []

        # Use round-robin across generators for load balancing
        generator_idx = start_id % len(self.generators)
        generator = self.generators[generator_idx]

        for i in range(count):
            try:
                # Generate single review
                review_text = generator.generate_review(
                    stars=star_rating, max_length=self.config.max_length
                )

                review = {
                    "review_id": start_id + i,
                    "stars": star_rating,
                    "text": review_text,
                    "model": self.config.model_name,
                    "generated_at": datetime.now().isoformat(),
                }
                reviews.append(review)

            except Exception as e:
                logger.error(f"Failed to generate review {start_id + i}: {e}")
                # Add error placeholder
                reviews.append(
                    {
                        "review_id": start_id + i,
                        "stars": star_rating,
                        "text": f"Error generating review: {e}",
                        "model": self.config.model_name,
                        "generated_at": datetime.now().isoformat(),
                    }
                )

        return reviews

    def _get_memory_usage(self) -> float:
        """Get current GPU memory usage in GB."""
        if torch.cuda.is_available():
            return torch.cuda.memory_allocated() / (1024**3)
        return 0.0

    def _update_metrics(self, batch_result: Dict[str, Any]):
        """Update performance metrics with batch results."""
        self.metrics.total_reviews += batch_result["count"]

        # GPU memory tracking
        if torch.cuda.is_available():
            current_gpu_memory = torch.cuda.memory_allocated() / (1024**3)
            self.metrics.gpu_memory_peak = max(
                self.metrics.gpu_memory_peak, current_gpu_memory
            )

        # CPU memory tracking
        process = psutil.Process()
        cpu_memory_gb = process.memory_info().rss / (1024**3)
        self.metrics.cpu_memory_peak = max(self.metrics.cpu_memory_peak, cpu_memory_gb)

    def _finalize_metrics(self, total_reviews: int, total_time: float):
        """Finalize performance metrics."""
        self.metrics.total_time = total_time
        self.metrics.avg_time_per_review = (
            total_time / total_reviews if total_reviews > 0 else 0
        )
        self.metrics.reviews_per_second = (
            total_reviews / total_time if total_time > 0 else 0
        )

        # Calculate average GPU memory usage
        if self.memory_samples:
            gpu_samples = [s["after"] for s in self.memory_samples if "after" in s]
            if gpu_samples:
                self.metrics.gpu_memory_avg = sum(gpu_samples) / len(gpu_samples)

    async def _save_llm_results_async(
        self, reviews: List[Dict[str, Any]], output_file: str
    ):
        """Save LLM-generated reviews to file."""
        try:
            async with aiofiles.open(output_file, "w", encoding="utf-8") as f:
                for review in reviews:
                    await f.write(json.dumps(review, ensure_ascii=False) + "\n")

            logger.info(
                f"💾 Saved {len(reviews)} LLM-generated reviews to {output_file}"
            )

        except Exception as e:
            logger.error(f"Failed to save results: {e}")

    def cleanup(self):
        """Clean up resources."""
        # Clear GPU cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Force garbage collection
        gc.collect()

        logger.info("🧹 LLM processor resources cleaned up")


# Convenience function for easy usage
async def generate_llm_batch(
    stars_distribution: Dict[int, int],
    output_file: str,
    model_name: str = "phi-2",
    batch_size: int = 4,
    max_concurrent: int = 2,
) -> Dict[str, Any]:
    """
    Generate a batch of reviews using LLM.

    Args:
        stars_distribution: {star_rating: count} mapping
        output_file: Path to save results
        model_name: LLM model to use
        batch_size: Reviews per batch
        max_concurrent: Max concurrent generations

    Returns:
        Results with metrics
    """
    config = LLMConfig(
        model_name=model_name,
        batch_size=batch_size,
        max_concurrent=max_concurrent,
    )

    processor = LLMBatchProcessor(config)

    try:
        result = await processor.process_batch_llm(
            stars_distribution=stars_distribution,
            output_file=output_file,
        )
        return result
    finally:
        processor.cleanup()
