#!/usr/bin/env python3
"""
Test Quality Validation Integration

Tests the integration of quality validation into the enhanced batch processor.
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


async def test_quality_integration():
    """Test quality validation integration in batch processing."""

    logger.info("🧪 Testing Quality Validation Integration")

    # Create batch processor
    config = BatchConfig(
        generator_type="llm",
        model_name="phi-2",
        batch_size=10,
        max_concurrent=1,
        memory_limit_gb=6.0,
    )

    scaling_config = ScalingConfig(
        max_workers=2,
        gpu_batch_size=16,
        memory_threshold_gb=6.0,
        checkpoint_interval=50,
        enable_gpu_acceleration=True,
        dynamic_batching=True,
        memory_preallocation=True,
        max_retries=2,
        recovery_enabled=True,
        enable_monitoring=True,
        metrics_interval=5,
        # Quality filtering configuration
        enable_quality_filtering=True,
        min_quality_grade="B",  # Require at least B grade
        min_quality_score=0.7,  # Or at least 0.7 score
        max_regeneration_attempts=2,
        regeneration_batch_size=3,
    )

    processor = EnhancedBatchProcessor(config, scaling_config)

    # Test with small dataset
    stars_distribution = {5: 2, 4: 2, 3: 2, 2: 2, 1: 2}  # 2 reviews per rating

    logger.info("🚀 Starting batch processing with quality validation...")

    try:
        result = await processor.process_large_dataset(
            stars_distribution=stars_distribution,
            output_file="test_quality_integration.json",
        )

        logger.info("✅ Quality integration test completed!")
        logger.info(f"📊 Generated {result.total_generated} reviews")
        logger.info(".2f")
        logger.info(".2f")

        # Check quality summary
        if result.quality_summary:
            logger.info("📈 Quality Metrics:")
            avg_score = result.quality_summary["average_quality_score"]
            logger.info(f"   Average Quality Score: {avg_score:.2f}")
            grade_dist = result.quality_summary["grade_distribution"]
            logger.info(f"   Grade Distribution: {grade_dist}")
            sent_align = result.quality_summary["average_sentiment_alignment"]
            logger.info(f"   Sentiment Alignment: {sent_align:.2f}")
            biz_rel = result.quality_summary["average_realism_score"]
            logger.info(f"   Business Relevance: {biz_rel:.2f}")

            # Check that reviews have quality metrics
            sample_review = result.reviews[0]
            if "quality_score" in sample_review:
                logger.info("✅ Quality metrics added to reviews")
                score = sample_review["quality_score"]
                grade = sample_review["quality_grade"]
                logger.info(f"   Sample review quality: {score:.2f} ({grade})")
            else:
                logger.error("❌ Quality metrics not found in reviews")
        else:
            logger.error("❌ Quality summary not found in result")

    except Exception as e:
        logger.error(f"❌ Test failed: {e}")
        raise


if __name__ == "__main__":
    asyncio.run(test_quality_integration())
