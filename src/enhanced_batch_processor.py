#!/usr/bin/env python3
"""
Enhanced Batch Processor for DataForge

Scalable batch processing system for large dataset generation with:
- Distributed processing across multiple workers
- Dynamic memory management and GPU optimization
- Progress tracking and checkpointing
- Fault tolerance and recovery
- Performance monitoring and analytics

NOW USING REAL LLM GENERATION (Phi-2) INSTEAD OF TEMPLATES
- Performance: ~0.35 reviews/sec (realistic AI generation)
- Quality: High coherence and sentiment accuracy
- Memory: Optimized for RTX 4060 (8GB VRAM)
"""

import asyncio
import logging
import time
import json
import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Dict, List, Optional, Any, Callable
import torch
import gc
from datetime import datetime, timedelta
import aiofiles
import multiprocessing as mp

from src.batch_yelp_generator import (
    BatchConfig,
    BatchResult,
    MemoryMonitor,
    BatchYelpGenerator,
)
from src.review_quality_validator import ReviewQualityValidator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def generate_batch_reviews_optimized(
    star_rating: int, count: int, batch_id: str, business_type: str = "restaurant"
) -> List[Dict[str, Any]]:
    """
    Optimized synchronous function to generate a batch of reviews using GPU batching.
    This function maintains a persistent model instance for maximum performance.
    """
    from src.yelp_local_llm_generator import OptimizedLocalYelpLLMGenerator
    import torch

    # Global model instance for persistence across calls
    if not hasattr(generate_batch_reviews_optimized, "_generator"):
        generate_batch_reviews_optimized._generator = OptimizedLocalYelpLLMGenerator(
            model_name="microsoft/phi-2", enable_caching=True
        )

    generator = generate_batch_reviews_optimized._generator
    reviews = []

    try:
        # Create prompts for all reviews in this batch
        prompts = []
        for _ in range(count):
            # Create prompt using the same logic as the original
            star_descriptors = {
                1: "terrible, awful, horrible experience with major problems",
                2: "poor, disappointing experience with significant issues",
                3: "mediocre, average experience with some good and bad aspects",
                4: "good, positive experience with minor issues",
                5: "excellent, amazing, outstanding experience with everything perfect",
            }

            business_contexts = {
                "restaurant": "a restaurant meal including food quality, service, atmosphere, and value",
                "bar": "a bar or pub experience including drinks, service, atmosphere, and crowd",
                "cafe": "a cafe experience including coffee/tea, pastries, service, and ambiance",
                "hotel": "a hotel stay including room quality, service, amenities, and overall experience",
                "retail": "a shopping experience including products, service, store atmosphere, and value",
            }

            business_context = business_contexts.get(
                business_type, "a business experience"
            )

            prompt = f"""Write a realistic {star_rating}-star Yelp review for {business_context}.

The review should be:
- Authentic customer language ({star_descriptors[star_rating]})
- 2-4 sentences long
- Specific details about the experience
- Natural writing style

Review:"""

            prompts.append(prompt)

        # Generate all reviews in one GPU batch operation
        logger.info(
            f"🚀 GPU batching {count} {star_rating}-star reviews for {business_type}"
        )

        start_time = time.time()
        generated_texts = generator.generate_batch_gpu(
            prompts=prompts,
            max_new_tokens=120,
            batch_size=None,  # Use dynamic batch sizing
        )
        generation_time = time.time() - start_time

        logger.info(
            f"⚡ Generated {count} reviews in {generation_time:.2f}s "
            f"({count/generation_time:.2f} reviews/sec)"
        )

        # Convert to expected format
        for i, review_text in enumerate(generated_texts):
            reviews.append(
                {
                    "stars": star_rating,
                    "text": review_text,
                    "business_type": business_type,
                    "generated_at": datetime.now().isoformat(),
                    "batch_id": batch_id,
                    "generator": "llm_phi2_optimized",
                    "model": "microsoft/phi-2",
                    "generation_time": generation_time / count,  # Per-review time
                }
            )

        logger.info(f"✅ GPU batched {len(reviews)} {star_rating}-star reviews")

    except Exception as e:
        logger.warning(f"GPU batch generation failed for {star_rating} stars: {e}")
        # Fallback to original function
        return generate_batch_reviews_sync(star_rating, count, batch_id)

    # Memory cleanup (less aggressive since we're caching)
    if torch.cuda.is_available() and len(reviews) % 10 == 0:  # Clean every 10 batches
        torch.cuda.empty_cache()

    return reviews


def generate_batch_reviews_sync(
    star_rating: int, count: int, batch_id: str
) -> List[Dict[str, Any]]:
    """
    Synchronous function to generate a batch of reviews using real LLM.
    This is a module-level function that can be pickled for multiprocessing.
    Optimized for performance: loads model once and uses batch generation.
    """
    from src.yelp_local_llm_generator import LocalYelpLLMGenerator
    import torch

    reviews = []

    try:
        # Initialize LLM generator with Phi-2 (load model once per worker)
        generator = LocalYelpLLMGenerator(model_name="phi-2")

        # Generate all reviews for this star rating in one batch
        logger.info(f"Generating {count} {star_rating}-star reviews with Phi-2...")

        # Use batch generation for better performance
        batch_reviews = generator.generate_batch(
            count=count,
            stars=star_rating,  # Fixed star rating for this batch
            business_type="restaurant",
            balanced=False,  # Don't balance across ratings
        )

        # Convert to expected format
        for review in batch_reviews:
            reviews.append(
                {
                    "stars": star_rating,
                    "text": review["text"],
                    "business_type": "restaurant",
                    "generated_at": datetime.now().isoformat(),
                    "batch_id": batch_id,
                    "generator": "llm_phi2_batch",
                    "model": "microsoft/phi-2",
                }
            )

        logger.info(f"✅ Generated {len(reviews)} {star_rating}-star reviews")

    except Exception as e:
        logger.warning(f"Batch generation failed for {star_rating} stars: {e}")
        # Fallback to individual generation if batch fails
        try:
            generator = LocalYelpLLMGenerator(model_name="phi-2")

            for i in range(count):
                try:
                    # Generate single review using LLM
                    review_text = generator.generate_review(star_rating)

                    reviews.append(
                        {
                            "stars": star_rating,
                            "text": review_text,
                            "business_type": "restaurant",
                            "generated_at": datetime.now().isoformat(),
                            "batch_id": batch_id,
                            "generator": "llm_phi2_fallback",
                            "model": "microsoft/phi-2",
                        }
                    )

                except Exception as single_error:
                    logger.warning(
                        f"Failed to generate review {i} for batch {batch_id}: {single_error}"
                    )
                    # Fallback to template if LLM fails
                    try:
                        from src.yelp_template_generator import YelpTemplateGenerator

                        template_gen = YelpTemplateGenerator()
                        fallback_review = template_gen.generate_review(star_rating)

                        reviews.append(
                            {
                                "stars": star_rating,
                                "text": fallback_review,
                                "business_type": "restaurant",
                                "generated_at": datetime.now().isoformat(),
                                "batch_id": batch_id,
                                "generator": "template_fallback",
                                "error": str(single_error),
                            }
                        )
                    except Exception as fallback_error:
                        logger.error(
                            f"Fallback generation also failed: {fallback_error}"
                        )
                        continue

        except Exception as fallback_error:
            logger.error(f"All generation methods failed: {fallback_error}")

    # Memory cleanup
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return reviews


@dataclass
class ScalingConfig:
    """Configuration for large-scale batch processing."""

    # Processing scale
    max_workers: int = mp.cpu_count()  # Use all CPU cores
    gpu_batch_size: int = 32  # Optimal for RTX 4060
    memory_threshold_gb: float = 7.0  # RTX 4060 has 8GB
    checkpoint_interval: int = 1000  # Save progress every N reviews

    # Performance optimization
    enable_gpu_acceleration: bool = True
    dynamic_batching: bool = True
    memory_preallocation: bool = True

    # Fault tolerance
    max_retries: int = 3
    recovery_enabled: bool = True
    checkpoint_file: str = "data/batch_checkpoint.json"

    # Monitoring
    enable_monitoring: bool = True
    metrics_interval: int = 10  # Log metrics every N seconds

    # Quality filtering and regeneration
    enable_quality_filtering: bool = True
    min_quality_grade: str = "C"  # Minimum grade: A, B, C, D, F
    min_quality_score: float = 0.6  # Minimum quality score (0-1)
    max_regeneration_attempts: int = 2  # Max attempts to regenerate
    regeneration_batch_size: int = 5  # Regenerate in small batches


@dataclass
class ProcessingMetrics:
    """Real-time processing metrics."""

    start_time: datetime
    reviews_processed: int = 0
    reviews_per_second: float = 0.0
    memory_usage_gb: float = 0.0
    gpu_memory_gb: float = 0.0
    active_workers: int = 0
    failed_batches: int = 0
    estimated_completion: Optional[datetime] = None


class EnhancedBatchProcessor:
    """
    Enhanced batch processor for large-scale synthetic data generation.

    Features:
    - Distributed processing across CPU cores
    - GPU-accelerated generation with memory optimization
    - Checkpointing and fault recovery
    - Real-time monitoring and progress tracking
    - Dynamic batch sizing based on memory availability
    """

    def __init__(self, config: BatchConfig, scaling_config: ScalingConfig):
        self.config = config
        self.scaling = scaling_config

        # Initialize components
        self.memory_monitor = MemoryMonitor()
        self.metrics = ProcessingMetrics(start_time=datetime.now())

        # Processing pools
        self.process_pool = ProcessPoolExecutor(max_workers=self.scaling.max_workers)
        self.thread_pool = ThreadPoolExecutor(max_workers=self.config.max_concurrent)

        # Checkpointing
        self.checkpoint_data = {}
        self._load_checkpoint()

        # GPU setup
        if self.scaling.enable_gpu_acceleration and torch.cuda.is_available():
            self.device = torch.device("cuda")
            torch.cuda.set_per_process_memory_fraction(0.8)  # Reserve 20% for system
            logger.info("✅ GPU acceleration enabled")
        else:
            self.device = torch.device("cpu")
            logger.info("⚠️ GPU acceleration disabled or unavailable")

    def _load_checkpoint(self):
        """Load checkpoint data for recovery."""
        if os.path.exists(self.scaling.checkpoint_file):
            try:
                with open(self.scaling.checkpoint_file, "r") as f:
                    self.checkpoint_data = json.load(f)
                logger.info(
                    f"📁 Loaded checkpoint: {len(self.checkpoint_data)} completed batches"
                )
            except Exception as e:
                logger.warning(f"Failed to load checkpoint: {e}")

    def _save_checkpoint(self, batch_id: str, data: Dict[str, Any]):
        """Save progress checkpoint."""
        self.checkpoint_data[batch_id] = {
            "data": data,
            "timestamp": datetime.now().isoformat(),
            "reviews_processed": self.metrics.reviews_processed,
        }

        with open(self.scaling.checkpoint_file, "w") as f:
            json.dump(self.checkpoint_data, f, indent=2)

    async def process_large_dataset(
        self,
        stars_distribution: Dict[int, int],
        output_file: str,
        progress_callback: Optional[Callable] = None,
    ) -> BatchResult:
        """
        Process large dataset with distributed generation.

        Args:
            stars_distribution: {star_rating: count} mapping
            output_file: Path to save generated reviews
            progress_callback: Optional progress callback function

        Returns:
            BatchResult with comprehensive statistics
        """
        start_time = time.time()
        total_reviews = sum(stars_distribution.values())

        logger.info(
            f"🚀 Starting large-scale batch processing: {total_reviews} reviews"
        )
        logger.info(f"   Workers: {self.scaling.max_workers}")
        logger.info(f"   GPU: {self.device}")
        logger.info(
            f"   Checkpointing: {'enabled' if self.scaling.recovery_enabled else 'disabled'}"
        )

        # Create processing tasks
        tasks = []
        batch_id = 0

        for star_rating, count in stars_distribution.items():
            # Split into optimal batch sizes
            batch_size = self._calculate_optimal_batch_size(star_rating, count)

            for i in range(0, count, batch_size):
                actual_batch_size = min(batch_size, count - i)
                task = self._process_batch_async(
                    batch_id, star_rating, actual_batch_size, output_file
                )
                tasks.append(task)
                batch_id += 1

        # Execute with monitoring
        results = []
        completed_batches = 0

        # Start monitoring task
        monitor_task = None
        if self.scaling.enable_monitoring:
            monitor_task = asyncio.create_task(self._monitor_progress(total_reviews))

        # Process batches with controlled concurrency
        semaphore = asyncio.Semaphore(self.scaling.max_workers)

        async def execute_with_semaphore(task):
            async with semaphore:
                return await task

        # Create semaphore-wrapped tasks
        semaphore_tasks = [execute_with_semaphore(task) for task in tasks]

        # Process all tasks
        for coro in asyncio.as_completed(semaphore_tasks):
            try:
                batch_result = await coro
                results.append(batch_result)
                completed_batches += 1

                # Update metrics
                self.metrics.reviews_processed += batch_result["count"]
                # Note: active_workers count is approximate since we use as_completed
                self.metrics.active_workers = max(
                    0, len(tasks) - completed_batches - self.metrics.failed_batches
                )

                # Checkpoint periodically
                if completed_batches % self.scaling.checkpoint_interval == 0:
                    self._save_checkpoint(f"batch_{completed_batches}", batch_result)

                # Progress callback
                if progress_callback:
                    progress = completed_batches / len(tasks)
                    progress_callback(
                        progress, f"Processed {completed_batches}/{len(tasks)} batches"
                    )

            except Exception as e:
                logger.error(f"Batch processing error: {e}")
                self.metrics.failed_batches += 1

        # Cleanup monitoring task
        if monitor_task and not monitor_task.done():
            monitor_task.cancel()
            try:
                await monitor_task
            except asyncio.CancelledError:
                pass

        # Aggregate results
        all_reviews = []
        for result in results:
            all_reviews.extend(result.get("reviews", []))

        # Quality validation
        logger.info("🔍 Performing quality validation on generated reviews...")
        quality_validator = ReviewQualityValidator()
        quality_results = quality_validator.validate_reviews(all_reviews, "restaurant")
        quality_summary = quality_validator.get_quality_summary(quality_results)

        # Log quality summary
        logger.info(
            f"📊 Quality Summary: Avg Score "
            f"{quality_summary['average_quality_score']:.2f}"
        )
        logger.info(f"   Grade Distribution: {quality_summary['grade_distribution']}")
        logger.info(
            f"   Sentiment Alignment: "
            f"{quality_summary['average_sentiment_alignment']:.2f}"
        )
        logger.info(
            f"   Business Relevance: " f"{quality_summary['average_realism_score']:.2f}"
        )

        # Add quality metrics to reviews
        for i, review in enumerate(all_reviews):
            if i < len(quality_results):
                review["quality_score"] = quality_results[i].overall_quality_score
                review["quality_grade"] = quality_results[i].quality_grade
                review["quality_issues"] = quality_results[i].issues

        # Quality-based filtering and regeneration
        regeneration_stats = None
        if self.scaling.enable_quality_filtering:
            all_reviews, regeneration_stats = await self._filter_and_regenerate_reviews(
                all_reviews, stars_distribution, total_reviews
            )

            # Update quality summary after regeneration
            if regeneration_stats["regenerated_count"] > 0:
                logger.info("🔄 Re-running quality validation after regeneration...")
                quality_results = quality_validator.validate_reviews(
                    all_reviews, "restaurant"
                )
                quality_summary = quality_validator.get_quality_summary(quality_results)

                # Update quality metrics in reviews
                for i, review in enumerate(all_reviews):
                    if i < len(quality_results):
                        review["quality_score"] = quality_results[
                            i
                        ].overall_quality_score
                        review["quality_grade"] = quality_results[i].quality_grade
                        review["quality_issues"] = quality_results[i].issues

                logger.info("📊 Updated Quality Summary after regeneration:")
                logger.info(
                    f"   Average Score: {quality_summary['average_quality_score']:.2f}"
                )
                logger.info(
                    f"   Grade Distribution: {quality_summary['grade_distribution']}"
                )

        # Calculate final statistics
        total_time = time.time() - start_time

        final_result = BatchResult(
            total_generated=len(all_reviews),
            total_time=total_time,
            avg_time_per_review=total_time / len(all_reviews) if all_reviews else 0,
            memory_peak_gb=self.memory_monitor.memory_peak,
            success_rate=len(all_reviews) / total_reviews,
            reviews=all_reviews,
            quality_summary=quality_summary,
            regeneration_stats=regeneration_stats,
        )

        # Save final results
        await self._save_results_async(all_reviews, output_file)

        logger.info("✅ Large-scale batch processing completed!")
        logger.info(f"   Total reviews: {len(all_reviews)}")
        logger.info(f"   Processing time: {total_time:.2f}s")
        logger.info(f"   Throughput: {len(all_reviews)/total_time:.2f} reviews/sec")
        logger.info(f"   Success rate: {final_result.success_rate:.1%}")

        return final_result

    def _calculate_optimal_batch_size(self, star_rating: int, total_count: int) -> int:
        """Calculate optimal batch size based on memory and performance."""
        if not self.scaling.dynamic_batching:
            return self.config.batch_size

        # Base batch size on memory availability
        available_memory = (
            self.scaling.memory_threshold_gb - self.memory_monitor.get_memory_usage()
        )

        # Estimate memory per review (rough heuristic)
        memory_per_review = 0.001  # GB per review (adjust based on testing)

        max_batch_by_memory = int(available_memory / memory_per_review)

        # GPU batch size optimization
        if self.device.type == "cuda":
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / (
                1024**3
            )  # GB
            max_batch_by_gpu = int(gpu_memory * 0.1)  # Conservative: 10% of GPU memory
            optimal_batch = min(max_batch_by_memory, max_batch_by_gpu, total_count)
        else:
            optimal_batch = min(max_batch_by_memory, total_count)

        # Ensure reasonable bounds
        return max(1, min(optimal_batch, self.config.batch_size * 2))

    async def _process_batch_async(
        self, batch_id: str, star_rating: int, count: int, output_file: str
    ) -> Dict[str, Any]:
        """Process a single batch asynchronously."""
        # Check if batch already completed (recovery)
        if (
            self.scaling.recovery_enabled
            and f"batch_{batch_id}" in self.checkpoint_data
        ):
            logger.info(f"⏭️ Skipping completed batch {batch_id}")
            return self.checkpoint_data[f"batch_{batch_id}"]["data"]

        # Generate reviews using process pool for true parallelism
        # Use asyncio.run_in_executor directly instead of getting event loop
        reviews = await asyncio.get_running_loop().run_in_executor(
            self.process_pool, generate_batch_reviews_sync, star_rating, count, batch_id
        )

        result = {
            "batch_id": batch_id,
            "star_rating": star_rating,
            "count": len(reviews),
            "reviews": reviews,
        }

        return result

    async def _monitor_progress(self, total_reviews: int):
        """Monitor processing progress and log metrics."""
        while True:
            await asyncio.sleep(self.scaling.metrics_interval)

            # Update metrics
            self.metrics.memory_usage_gb = self.memory_monitor.get_memory_usage()

            if torch.cuda.is_available():
                self.metrics.gpu_memory_gb = torch.cuda.memory_allocated() / (1024**3)

            # Calculate throughput
            elapsed = (datetime.now() - self.metrics.start_time).total_seconds()
            if elapsed > 0:
                self.metrics.reviews_per_second = (
                    self.metrics.reviews_processed / elapsed
                )

            # Estimate completion
            if self.metrics.reviews_per_second > 0:
                remaining = total_reviews - self.metrics.reviews_processed
                eta_seconds = remaining / self.metrics.reviews_per_second
                self.metrics.estimated_completion = datetime.now() + timedelta(
                    seconds=eta_seconds
                )

            # Log metrics
            logger.info("📊 Processing Metrics:")
            logger.info(
                f"   Reviews processed: {self.metrics.reviews_processed}/{total_reviews}"
            )
            logger.info(
                f"   Throughput: {self.metrics.reviews_per_second:.2f} reviews/sec"
            )
            logger.info(f"   Memory usage: {self.metrics.memory_usage_gb:.2f}GB")
            logger.info(f"   GPU memory: {self.metrics.gpu_memory_gb:.2f}GB")
            logger.info(f"   Active workers: {self.metrics.active_workers}")
            logger.info(f"   Failed batches: {self.metrics.failed_batches}")

            if self.metrics.estimated_completion:
                logger.info(
                    f"   ETA: {self.metrics.estimated_completion.strftime('%H:%M:%S')}"
                )

    async def _filter_and_regenerate_reviews(
        self,
        reviews: List[Dict[str, Any]],
        stars_distribution: Dict[int, int],
        total_target: int,
    ) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Filter low-quality reviews and regenerate replacements.

        Args:
            reviews: List of reviews with quality metrics
            stars_distribution: Target distribution {star_rating: count}
            total_target: Total target number of reviews

        Returns:
            Tuple of (filtered_reviews, regeneration_stats)
        """
        if not self.scaling.enable_quality_filtering:
            return reviews, {"regenerated_count": 0, "filtered_count": 0}

        logger.info("🔍 Applying quality filtering...")

        # Define quality thresholds
        grade_hierarchy = {"A": 5, "B": 4, "C": 3, "D": 2, "F": 1}
        min_grade_score = grade_hierarchy.get(self.scaling.min_quality_grade, 3)

        # Filter reviews
        filtered_reviews = []
        failed_reviews = []

        for review in reviews:
            quality_score = review.get("quality_score", 0.0)
            quality_grade = review.get("quality_grade", "F")
            grade_score = grade_hierarchy.get(quality_grade, 1)

            # Pass if meets either threshold
            if (
                quality_score >= self.scaling.min_quality_score
                and grade_score >= min_grade_score
            ):
                filtered_reviews.append(review)
            else:
                failed_reviews.append(review)

        filtered_count = len(failed_reviews)
        logger.info(f"🚫 Filtered {filtered_count} low-quality reviews")

        # Regenerate failed reviews
        regenerated_reviews = []
        regeneration_attempts = 0
        max_attempts = self.scaling.max_regeneration_attempts

        # Create persistent generator for regeneration
        # (performance optimization)
        regeneration_generator = None

        while (
            failed_reviews
            and regeneration_attempts < max_attempts
            and (len(filtered_reviews) + len(regenerated_reviews) < total_target)
        ):

            attempt_batch_size = min(
                self.scaling.regeneration_batch_size,
                len(failed_reviews),
                total_target - len(filtered_reviews) - len(regenerated_reviews),
            )

            if attempt_batch_size <= 0:
                break

            logger.info(
                f"🔄 Regenerating {attempt_batch_size} reviews "
                f"(attempt {regeneration_attempts + 1}/{max_attempts})"
            )

            # Initialize regeneration generator once (performance optimization)
            if regeneration_generator is None:
                logger.info(
                    "🚀 Initializing regeneration generator (one-time setup)..."
                )
                regeneration_generator = BatchYelpGenerator(self.config)
                regeneration_generator._initialize_generator()
                logger.info("✅ Regeneration generator ready for reuse")

            # Group failed reviews by star rating for targeted regeneration
            rating_counts = {}
            for review in failed_reviews[:attempt_batch_size]:
                stars = review.get("stars", 3)
                rating_counts[stars] = rating_counts.get(stars, 0) + 1

            # Generate replacement reviews using persistent generator
            new_reviews = []
            for star_rating, count in rating_counts.items():
                # Reuse the same generator instance (performance optimization)
                reviews = await regeneration_generator._generate_star_batch_async(
                    star_rating, count
                )
                new_reviews.extend(reviews)

            # Validate regenerated reviews
            if new_reviews:
                quality_validator = ReviewQualityValidator()
                quality_results = quality_validator.validate_reviews(
                    new_reviews, "restaurant"
                )

                # Add quality metrics
                for i, review in enumerate(new_reviews):
                    if i < len(quality_results):
                        review["quality_score"] = quality_results[
                            i
                        ].overall_quality_score
                        review["quality_grade"] = quality_results[i].quality_grade
                        review["quality_issues"] = quality_results[i].issues
                        review["regenerated"] = True
                        review["regeneration_attempt"] = regeneration_attempts + 1

                # Filter newly generated reviews
                passed_reviews = []
                still_failed = []

                for review in new_reviews:
                    quality_score = review.get("quality_score", 0.0)
                    quality_grade = review.get("quality_grade", "F")
                    grade_score = grade_hierarchy.get(quality_grade, 1)

                    if (
                        quality_score >= self.scaling.min_quality_score
                        and grade_score >= min_grade_score
                    ):
                        passed_reviews.append(review)
                    else:
                        still_failed.append(review)

                regenerated_reviews.extend(passed_reviews)
                failed_reviews = failed_reviews[attempt_batch_size:] + still_failed

                logger.info(
                    f"   Generated {len(new_reviews)}, "
                    f"passed quality: {len(passed_reviews)}"
                )

            regeneration_attempts += 1

        # Combine results
        final_reviews = filtered_reviews + regenerated_reviews

        # Log final statistics
        regeneration_stats = {
            "filtered_count": filtered_count,
            "regenerated_count": len(regenerated_reviews),
            "final_count": len(final_reviews),
            "regeneration_attempts": regeneration_attempts,
            "quality_improvement": (
                len(final_reviews) / (len(reviews) + len(regenerated_reviews))
                if (len(reviews) + len(regenerated_reviews)) > 0
                else 0
            ),
        }

        logger.info("✅ Quality filtering completed:")
        logger.info(f"   Original reviews: {len(reviews)}")
        logger.info(f"   Filtered out: {filtered_count}")
        logger.info(f"   Regenerated: {len(regenerated_reviews)}")
        logger.info(f"   Final count: {len(final_reviews)}")

        return final_reviews, regeneration_stats

    async def _save_results_async(
        self, reviews: List[Dict[str, Any]], output_file: str
    ):
        """Save results asynchronously."""
        # Ensure output directory exists
        os.makedirs(os.path.dirname(output_file), exist_ok=True)

        # Save as JSONL
        async with aiofiles.open(output_file, "w", encoding="utf-8") as f:
            for review in reviews:
                await f.write(json.dumps(review, ensure_ascii=False) + "\n")

        logger.info(f"💾 Saved {len(reviews)} reviews to {output_file}")

    async def generate_batch(
        self,
        business_type: str,
        star_distribution: Dict[str, int],
        total_reviews: int,
        quality_threshold: float = 0.7,
        enable_regeneration: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Generate a batch of reviews for API usage.

        Args:
            business_type: Type of business (restaurant, hotel, etc.)
            star_distribution: Distribution of star ratings {"1": count, "2": count, ...}
            total_reviews: Total number of reviews to generate
            quality_threshold: Minimum quality score required
            enable_regeneration: Whether to enable quality-based regeneration

        Returns:
            List of generated review dictionaries
        """
        logger.info(f"Generating {total_reviews} reviews for {business_type}")

        all_reviews = []

        # Generate reviews for each star rating
        for star_str, count in star_distribution.items():
            star_rating = int(star_str)
            if count > 0:
                logger.info(f"Generating {count} {star_rating}-star reviews")

                # Use the optimized GPU batching function
                batch_reviews = await asyncio.get_running_loop().run_in_executor(
                    self.process_pool,
                    generate_batch_reviews_optimized,
                    star_rating,
                    count,
                    f"api_batch_{int(time.time())}",
                    business_type,
                )

                # Convert to API format
                for review in batch_reviews:
                    review_dict = {
                        "stars": review["stars"],
                        "text": review["text"],
                        "business_type": business_type,
                        "generated_at": review.get(
                            "generated_at", datetime.now().isoformat()
                        ),
                        "batch_id": review.get("batch_id", "api_batch"),
                        "generator": review.get("generator", "llm_phi2"),
                        "model": review.get("model", "microsoft/phi-2"),
                    }
                    all_reviews.append(review_dict)

        # Apply quality filtering if threshold is set
        if quality_threshold > 0:
            quality_validator = ReviewQualityValidator()
            quality_results = quality_validator.validate_reviews(
                all_reviews, business_type
            )

            # Filter reviews that don't meet quality threshold
            filtered_reviews = []
            for review, quality in zip(all_reviews, quality_results):
                if quality.overall_quality_score >= quality_threshold:
                    review["quality_score"] = quality.overall_quality_score
                    review["quality_grade"] = quality.quality_grade
                    filtered_reviews.append(review)

            logger.info(
                f"Quality filtered: {len(all_reviews)} -> {len(filtered_reviews)} reviews"
            )
            all_reviews = filtered_reviews

        logger.info(f"Successfully generated {len(all_reviews)} reviews")
        return all_reviews

    def cleanup(self):
        """Clean up resources."""
        self.process_pool.shutdown(wait=True)
        self.thread_pool.shutdown(wait=True)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        gc.collect()
        logger.info("🧹 Resources cleaned up")


# Convenience functions for easy usage
async def generate_large_batch(
    stars_distribution: Dict[int, int],
    output_file: str = "data/large_batch_reviews.jsonl",
    max_workers: int = None,
    progress_callback: Callable = None,
) -> BatchResult:
    """
    Convenience function for large batch generation.

    Args:
        stars_distribution: {star_rating: count} mapping
        output_file: Output file path
        max_workers: Number of worker processes (default: CPU count)
        progress_callback: Optional progress callback

    Returns:
        BatchResult with generation statistics
    """

    if max_workers is None:
        max_workers = mp.cpu_count()

    # Configure for large-scale processing
    batch_config = BatchConfig(
        generator_type="template",  # Use template for speed
        batch_size=100,
        max_concurrent=4,
        memory_limit_gb=6.0,
    )

    scaling_config = ScalingConfig(
        max_workers=max_workers,
        enable_gpu_acceleration=torch.cuda.is_available(),
        dynamic_batching=True,
        recovery_enabled=True,
    )

    processor = EnhancedBatchProcessor(batch_config, scaling_config)

    try:
        result = await processor.process_large_dataset(
            stars_distribution, output_file, progress_callback
        )
        return result
    finally:
        processor.cleanup()


def generate_large_batch_sync(
    stars_distribution: Dict[int, int],
    output_file: str = "data/large_batch_reviews.jsonl",
    max_workers: int = None,
) -> BatchResult:
    """Synchronous wrapper for large batch generation."""
    return asyncio.run(
        generate_large_batch(stars_distribution, output_file, max_workers)
    )
