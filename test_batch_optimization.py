#!/usr/bin/env python3
"""
Quick performance test for Phi-2 batch optimization.
Tests the improved batch generation vs individual generation.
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


async def test_batch_performance():
    """Test performance with optimized batch generation."""
    print("🚀 Testing optimized Phi-2 batch performance...")
    print(f"   Start time: {datetime.now().strftime('%H:%M:%S')}")

    # Optimized config for Phi-2 batch generation
    batch_config = BatchConfig(
        generator_type="llm",
        batch_size=10,  # Smaller batches for stability
        max_concurrent=1,  # Single worker to avoid OOM
        memory_limit_gb=6.0,
    )

    scaling_config = ScalingConfig(
        max_workers=1,  # Single worker for Phi-2
        gpu_batch_size=10,  # Match batch size
        memory_threshold_gb=7.0,
        checkpoint_interval=50,
        enable_gpu_acceleration=True,
        dynamic_batching=True,
        recovery_enabled=True,
        enable_monitoring=True,
        metrics_interval=10,
    )

    processor = EnhancedBatchProcessor(batch_config, scaling_config)

    # Small test batch to verify optimization
    stars_distribution = {
        5: 10,  # 10 five-star reviews
        4: 10,  # 10 four-star reviews
        3: 10,  # 10 three-star reviews
        2: 10,  # 10 two-star reviews
        1: 10,  # 10 one-star reviews
    }

    total_reviews = sum(stars_distribution.values())
    print(f"   Target: {total_reviews} reviews (optimized batch generation)")
    print("   Expected: Much faster than 0.05 reviews/sec")

    try:
        start_time = time.time()

        result = await processor.process_large_dataset(
            stars_distribution,
            "data/optimized_batch_test_reviews.jsonl",
            progress_callback=lambda progress, msg: print(f"📊 {progress:.1%} - {msg}"),
        )

        total_time = time.time() - start_time

        print("\n" + "=" * 60)
        print("🎯 OPTIMIZED BATCH PERFORMANCE RESULTS")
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

        throughput = result.total_generated / total_time
        if throughput >= 0.2:  # At least 0.2 reviews/sec
            print("✅ Performance: EXCELLENT (Major improvement!)")
        elif throughput >= 0.1:
            print("✅ Performance: GOOD (Significant improvement)")
        elif throughput >= 0.05:
            print("⚠️  Performance: ACCEPTABLE (Some improvement)")
        else:
            print("❌ Performance: NEEDS FURTHER OPTIMIZATION")

        return True

    except Exception as e:
        print(f"❌ Optimized test failed: {e}")
        import traceback

        traceback.print_exc()
        return False
    finally:
        processor.cleanup()


if __name__ == "__main__":
    print("🔬 Testing Phi-2 batch optimization...")
    print("   This should be much faster than the previous 0.05 reviews/sec")
    print("   Target: 50 reviews in under 5 minutes\n")

    success = asyncio.run(test_batch_performance())

    if success:
        print("\n🎉 Batch optimization test completed successfully!")
        print("   Phi-2 batch generation is working!")
    else:
        print("\n💥 Batch optimization test failed!")
        print("   Check the error messages above.")

    sys.exit(0 if success else 1)
