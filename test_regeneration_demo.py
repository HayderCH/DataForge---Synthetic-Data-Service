"""
Test script to demonstrate quality filtering with regeneration.
This test generates reviews that are likely to fail quality checks
and shows regeneration working.
"""

import asyncio
import logging
from pathlib import Path

from src.enhanced_batch_processor import EnhancedBatchProcessor
from src.batch_yelp_generator import BatchConfig
from src.enhanced_batch_processor import ScalingConfig

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


async def test_regeneration():
    """Test quality filtering that will actually trigger regeneration."""
    logger.info("🧪 Testing Quality Filtering with Regeneration")

    # Create output directory
    Path("data").mkdir(exist_ok=True)

    # Create batch processor with very strict quality requirements
    config = BatchConfig(
        generator_type="llm",
        model_name="phi-2",
        batch_size=2,  # Small batches to test regeneration
        max_concurrent=1,
        memory_limit_gb=6.0,
    )

    scaling_config = ScalingConfig(
        max_workers=1,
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
        # Very strict quality filtering to force regeneration
        enable_quality_filtering=True,
        min_quality_grade="A+",  # Require A+ grade (very strict)
        min_quality_score=0.95,  # Or at least 0.95 score
        max_regeneration_attempts=3,  # Allow up to 3 regeneration attempts
        regeneration_batch_size=1,  # Regenerate one at a time
    )

    scaling_config = ScalingConfig(
        max_workers=1,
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
        # Very strict quality filtering to force regeneration
        enable_quality_filtering=True,
        min_quality_grade="A+",  # Require A+ grade (very strict)
        min_quality_score=0.95,  # Or at least 0.95 score
        max_regeneration_attempts=3,  # Allow up to 3 regeneration attempts
        regeneration_batch_size=1,  # Regenerate one at a time
    )

    processor = EnhancedBatchProcessor(config, scaling_config)

    # Test with small dataset that should produce some lower-quality reviews
    stars_distribution = {5: 2, 4: 2, 3: 2, 2: 2, 1: 2}  # 2 reviews per rating

    logger.info("🚀 Starting batch processing with strict filtering...")

    try:
        result = await processor.process_large_dataset(
            stars_distribution=stars_distribution,
            output_file="data/test_regeneration_demo.json",
        )

        logger.info("✅ Regeneration test completed!")
        logger.info(f"📊 Generated {result.total_generated} reviews")

        # Check regeneration statistics
        if result.regeneration_stats:
            logger.info("🔄 Regeneration Statistics:")
            logger.info(f"   Filtered: {result.regeneration_stats['filtered_count']}")
            logger.info(f"   Regen: {result.regeneration_stats['regenerated_count']}")
            logger.info(f"   Final: {result.regeneration_stats['final_count']}")
            logger.info(
                f"   Attempts: " f"{result.regeneration_stats['regeneration_attempts']}"
            )

            # Analyze the results
            filtered_count = result.regeneration_stats["filtered_count"]
            regenerated_count = result.regeneration_stats["regenerated_count"]

            if filtered_count > 0 or regenerated_count > 0:
                logger.info("✅ Regeneration system is working!")
                logger.info("   Successfully filtered/regenerated reviews")
            else:
                logger.info("ℹ️ No regeneration was needed")

        else:
            logger.info("ℹ️ No regeneration statistics available")

    except Exception as e:
        logger.error(f"❌ Test failed: {e}")
        raise


if __name__ == "__main__":
    asyncio.run(test_regeneration())
