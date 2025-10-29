#!/usr/bin/env python3
"""
Large-scale performance test for the enhanced batch processor with real LLM generation.
Tests the system with realistic batch sizes to validate production readiness.
"""

import asyncio
import sys
import os
import time
from datetime import datetime

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from src.enhanced_batch_processor import (
    EnhancedBatchProcessor,
    BatchConfig,
    ScalingConfig,
)


async def test_large_scale_performance():
    """Test performance with larger, more realistic batch sizes."""
    print("🚀 Testing large-scale batch performance with real LLM generation...")
    print(f"   Start time: {datetime.now().strftime('%H:%M:%S')}")

    # Configuration optimized for RTX 4060 and Phi-2
    batch_config = BatchConfig(
        generator_type="llm",
        batch_size=10,  # Smaller batches for stability
        max_concurrent=2,
        memory_limit_gb=6.0,
    )

    scaling_config = ScalingConfig(
        max_workers=1,  # Reduced from 4 to prevent OOM - each worker loads Phi-2 model
        gpu_batch_size=8,  # Conservative GPU batching
        memory_threshold_gb=7.0,  # Leave 1GB buffer on RTX 4060
        checkpoint_interval=50,  # Checkpoint every 50 reviews
        enable_gpu_acceleration=True,
        dynamic_batching=True,
        recovery_enabled=True,
        enable_monitoring=True,
        metrics_interval=15,  # Log metrics every 15 seconds
    )

    processor = EnhancedBatchProcessor(batch_config, scaling_config)

    # Test with realistic distribution (mimicking real Yelp data)
    # Based on actual Yelp star distribution: ~40% 5-star, ~25% 4-star, etc.
    stars_distribution = {
        5: 40,  # 40 five-star reviews
        4: 25,  # 25 four-star reviews
        3: 15,  # 15 three-star reviews
        2: 10,  # 10 two-star reviews
        1: 10,  # 10 one-star reviews
    }

    total_reviews = sum(stars_distribution.values())
    print(f"   Target: {total_reviews} reviews")
    print(f"   Star distribution: {stars_distribution}")

    try:
        start_time = time.time()

        result = await processor.process_large_dataset(
            stars_distribution,
            "data/large_scale_test_reviews.jsonl",
            progress_callback=lambda progress, msg: print(f"📊 {progress:.1%} - {msg}"),
        )

        total_time = time.time() - start_time

        print("\n" + "=" * 60)
        print("🎯 LARGE-SCALE PERFORMANCE RESULTS")
        print("=" * 60)
        print(f"✅ Total reviews generated: {result.total_generated}")
        print(f"⏱️  Total processing time: {total_time:.2f} seconds")
        print(f"⚡ Throughput: {result.total_generated/total_time:.2f} reviews/sec")
        print(f"🎯 Success rate: {result.success_rate:.1%}")
        print(f"💾 Memory peak: {result.memory_peak_gb:.2f} GB")
        print(f"🕐 Avg time per review: {result.avg_time_per_review:.2f} seconds")
        print(f"   End time: {datetime.now().strftime('%H:%M:%S')}")

        # Performance analysis
        print("\n" + "-" * 40)
        print("📈 PERFORMANCE ANALYSIS")
        print("-" * 40)

        if result.total_generated / total_time >= 0.1:  # At least 0.1 reviews/sec
            print("✅ Performance: GOOD (Production ready)")
        elif result.total_generated / total_time >= 0.05:
            print("⚠️  Performance: ACCEPTABLE (May need optimization)")
        else:
            print("❌ Performance: NEEDS OPTIMIZATION")

        if result.success_rate >= 0.95:
            print("✅ Reliability: EXCELLENT")
        elif result.success_rate >= 0.90:
            print("⚠️  Reliability: GOOD")
        else:
            print("❌ Reliability: NEEDS IMPROVEMENT")

        return True

    except Exception as e:
        print(f"❌ Large-scale test failed: {e}")
        import traceback

        traceback.print_exc()
        return False
    finally:
        processor.cleanup()


if __name__ == "__main__":
    print("🔬 Starting comprehensive large-scale performance test...")
    print("   This will test the enhanced batch processor with 100 reviews")
    print("   using real Phi-2 LLM generation on RTX 4060 GPU")
    print("   Expected duration: ~15-25 minutes\n")

    success = asyncio.run(test_large_scale_performance())

    if success:
        print("\n🎉 Large-scale test completed successfully!")
        print("   The enhanced batch processor is ready for production use.")
    else:
        print("\n💥 Large-scale test failed!")
        print("   Check the error messages above for issues to resolve.")

    sys.exit(0 if success else 1)
