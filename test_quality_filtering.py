#!/usr/bin/env python3
"""
Test Quality Filtering with Low-Quality Reviews

Tests the quality filtering and regeneration system with reviews that should fail quality checks.
"""

import asyncio
import logging
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from src.enhanced_batch_processor import EnhancedBatchProcessor, ScalingConfig
from src.batch_yelp_generator import BatchConfig

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


async def test_quality_filtering():
    """Test quality filtering with intentionally low-quality reviews."""

    logger.info("🧪 Testing Quality Filtering & Regeneration")

    # Create batch processor with strict quality requirements
    config = BatchConfig(
        generator_type="llm",
        model_name="phi-2",
        batch_size=5,
        max_concurrent=1,
        memory_limit_gb=6.0,
    )

    scaling_config = ScalingConfig(
        max_workers=1,  # Reduce workers to avoid process pool issues
        gpu_batch_size=8,
        memory_threshold_gb=6.0,
        checkpoint_interval=50,
        enable_gpu_acceleration=True,
        dynamic_batching=True,
        memory_preallocation=True,
        max_retries=2,
        recovery_enabled=False,  # Disable checkpointing for test
        enable_monitoring=True,
        metrics_interval=5,
        # Strict quality filtering
        enable_quality_filtering=True,
        min_quality_grade="A",  # Require A grade only
        min_quality_score=0.9,  # Or at least 0.9 score
        max_regeneration_attempts=1,  # Only 1 regeneration attempt
        regeneration_batch_size=2,
    )

    processor = EnhancedBatchProcessor(config, scaling_config)

    # Test with small dataset that should produce some low-quality reviews
    stars_distribution = {5: 1, 4: 1, 3: 1, 2: 1, 1: 1}  # 1 review per rating

    logger.info("🚀 Starting batch processing with strict quality filtering...")

    try:
        result = await processor.process_large_dataset(
            stars_distribution=stars_distribution,
            output_file="data/test_quality_filtering.json",
        )

        logger.info("✅ Quality filtering test completed!")
        logger.info(f"📊 Generated {result.total_generated} reviews")

        # Check regeneration statistics
        if result.regeneration_stats:
            logger.info("🔄 Regeneration Statistics:")
            logger.info(
                f"   Filtered out: {result.regeneration_stats['filtered_count']}"
            )
            logger.info(
                f"   Regenerated: {result.regeneration_stats['regenerated_count']}"
            )
            logger.info(f"   Final count: {result.regeneration_stats['final_count']}")
            logger.info(
                f"   Attempts: {result.regeneration_stats['regeneration_attempts']}"
            )

            # Check quality distribution
            if result.quality_summary:
                grades = result.quality_summary["grade_distribution"]
                logger.info(f"   Final grade distribution: {grades}")

                # Count regenerated reviews
                regenerated_count = sum(
                    1 for r in result.reviews if r.get("regenerated", False)
                )
                logger.info(f"   Reviews marked as regenerated: {regenerated_count}")

                # Success criteria: strict filtering should produce mostly A grades
                a_grades = grades.get("A", 0)
                total_reviews = sum(grades.values())
                a_percentage = (
                    (a_grades / total_reviews * 100) if total_reviews > 0 else 0
                )

                logger.info(f"   A-grade percentage: {a_percentage:.1f}%")

                if a_percentage >= 80:  # At least 80% A grades with strict filtering
                    logger.info("✅ Quality filtering working correctly!")
                else:
                    logger.warning("⚠️ Quality filtering may need adjustment")
        else:
            logger.info("ℹ️ No regeneration was needed")

    except Exception as e:
        logger.error(f"❌ Test failed: {e}")
        raise


if __name__ == "__main__":
    asyncio.run(test_quality_filtering())
