#!/usr/bin/env python3
"""
DataForge Scaling & Optimization Demo

Demonstrates the enhanced capabilities for large-scale batch generation,
performance optimization, quality metrics, and MLOps integration.
"""

import asyncio
import logging
import json
from pathlib import Path
from typing import Dict, List, Any

# Import our enhanced modules
from src.enhanced_batch_processor import generate_large_batch
from src.performance_optimizer import get_gpu_manager, get_batch_optimizer, get_profiler
from src.advanced_quality_evaluator import (
    evaluate_generator_quality,
    quick_quality_check,
)
from src.mlops_pipeline import run_automated_pipeline, run_ci_cd_pipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


async def demo_large_scale_generation():
    """Demonstrate large-scale batch generation capabilities."""
    logger.info("🚀 Demo: Large-Scale Batch Generation")

    # Define generation parameters for 10,000 reviews
    stars_distribution = {
        1: 1500,  # 1,500 one-star reviews
        2: 1000,  # 1,000 two-star reviews
        3: 2000,  # 2,000 three-star reviews
        4: 3000,  # 3,000 four-star reviews
        5: 2500,  # 2,500 five-star reviews
    }

    logger.info(f"Target: {sum(stars_distribution.values())} reviews")
    logger.info(f"Distribution: {stars_distribution}")

    # Generate large batch
    result = await generate_large_batch(
        stars_distribution=stars_distribution,
        output_file="data/large_scale_demo_reviews.jsonl",
        max_workers=4,  # Use 4 CPU cores
    )

    logger.info("✅ Large-scale generation completed!")
    logger.info(f"   Generated: {result.total_generated} reviews")
    logger.info(f"   Time: {result.total_time:.2f}s")
    logger.info(
        f"   Throughput: {result.total_generated/result.total_time:.2f} reviews/sec"
    )
    logger.info(f"   Success rate: {result.success_rate:.1%}")

    return result.reviews


async def demo_performance_optimization():
    """Demonstrate GPU and memory optimization."""
    logger.info("🎮 Demo: Performance Optimization")

    # Initialize performance components
    gpu_manager = get_gpu_manager()
    batch_optimizer = get_batch_optimizer()
    profiler = get_profiler()

    # Get memory stats
    stats = gpu_manager.get_memory_stats()
    logger.info("📊 Current Memory Stats:")
    logger.info(
        f"   GPU Memory: {stats.gpu_allocated_gb:.2f}GB allocated, {stats.gpu_free_gb:.2f}GB free"
    )
    logger.info(
        f"   System Memory: {stats.system_memory_gb:.2f}GB used ({stats.system_memory_percent:.1f}%)"
    )
    logger.info(f"   Fragmentation: {stats.fragmentation_ratio:.3f}")

    # Demonstrate batch size optimization
    optimal_batch = gpu_manager.optimize_batch_size(
        model_memory_gb=0.01
    )  # 10MB per sample
    logger.info(f"🎯 Optimal batch size for 10MB samples: {optimal_batch}")

    # Profile a sample operation
    profiler.start_profiling("sample_generation")

    # Simulate some work
    import time

    time.sleep(0.1)  # Simulate processing

    profiler.checkpoint("work_completed")

    analysis = profiler.end_profiling()
    logger.info("📈 Performance Analysis:")
    logger.info(f"   Total time: {analysis['total_time']:.3f}s")
    logger.info(f"   Memory delta: {analysis['memory_delta_gb']:+.3f}GB")
    logger.info(f"   Recommendations: {analysis['recommendations']}")

    return analysis


async def demo_quality_evaluation():
    """Demonstrate advanced quality evaluation."""
    logger.info("🔬 Demo: Advanced Quality Evaluation")

    # Load some sample data for evaluation
    sample_reviews = [
        {
            "stars": 5,
            "text": "Amazing food and great service! Highly recommended.",
            "business_type": "restaurant",
        },
        {
            "stars": 1,
            "text": "Terrible experience, food was cold and service slow.",
            "business_type": "restaurant",
        },
        {
            "stars": 3,
            "text": "Food was okay, nothing special but not bad either.",
            "business_type": "restaurant",
        },
        {
            "stars": 4,
            "text": "Good food and friendly staff, will come back.",
            "business_type": "restaurant",
        },
        {
            "stars": 2,
            "text": "Disappointing meal, not worth the price.",
            "business_type": "restaurant",
        },
    ]

    # Quick quality check
    quick_results = quick_quality_check(sample_reviews)
    logger.info("⚡ Quick Quality Check:")
    logger.info(
        f"   Average quality: {quick_results['quality_metrics']['avg_quality_score']:.3f}"
    )
    logger.info(
        f"   Lexical diversity: {quick_results['diversity_metrics']['lexical_diversity']:.3f}"
    )
    logger.info(
        f"   Overall bias: {quick_results['bias_analysis']['overall_bias_score']:.3f}"
    )

    # Comprehensive evaluation
    full_results = evaluate_generator_quality(
        sample_reviews, generator_name="demo_generator"
    )

    logger.info("🔍 Comprehensive Evaluation:")
    logger.info(
        f"   Quality score: {full_results['quality_metrics']['avg_quality_score']:.3f}"
    )
    logger.info(
        f"   Diversity score: {full_results['diversity_metrics']['lexical_diversity']:.3f}"
    )
    logger.info(
        f"   Bias score: {full_results['bias_analysis']['overall_bias_score']:.3f}"
    )
    logger.info(
        f"   Quality gates passed: {full_results['quality_gates']['overall_pass']}"
    )

    if full_results["bias_analysis"]["overall_bias_score"] > 0.3:
        logger.warning("⚠️ High bias detected - review generation parameters")

    return full_results


async def demo_mlops_pipeline():
    """Demonstrate MLOps pipeline automation."""
    logger.info("🔧 Demo: MLOps Pipeline Automation")

    # Define a simple generation function for the pipeline
    async def sample_generation(stars_dist: Dict[int, int], count: int = 100):
        """Sample generation function for pipeline demo."""
        reviews = []
        for star, num_reviews in stars_dist.items():
            for _ in range(num_reviews):
                review = {
                    "stars": star,
                    "text": f"Sample {star}-star review with some text.",
                    "business_type": "restaurant",
                }
                reviews.append(review)
        return reviews[:count]  # Limit for demo

    # Run automated pipeline
    pipeline_results = await run_automated_pipeline(
        generation_func=sample_generation,
        generation_params={
            "stars_dist": {1: 10, 2: 10, 3: 20, 4: 30, 5: 30},
            "count": 100,
        },
        generator_name="pipeline_demo",
        enable_monitoring=False,  # Disable for demo
    )

    logger.info("✅ Pipeline completed!")
    logger.info(f"   Run ID: {pipeline_results['run_id']}")
    logger.info(f"   Status: {pipeline_results['status']}")
    logger.info(f"   Data points: {len(pipeline_results['generated_data'])}")
    logger.info(
        f"   Quality score: {pipeline_results['quality_results']['quality_metrics']['avg_quality_score']:.3f}"
    )

    return pipeline_results


async def demo_ci_cd_pipeline():
    """Demonstrate CI/CD pipeline."""
    logger.info("🔄 Demo: CI/CD Pipeline")

    # Create test data
    test_data = [
        {
            "stars": 5,
            "text": "Excellent food and service!",
            "business_type": "restaurant",
        },
        {
            "stars": 4,
            "text": "Very good experience overall.",
            "business_type": "restaurant",
        },
        {
            "stars": 3,
            "text": "Average meal, nothing special.",
            "business_type": "restaurant",
        },
        {"stars": 2, "text": "Below expectations.", "business_type": "restaurant"},
        {"stars": 1, "text": "Very disappointing.", "business_type": "restaurant"},
    ] * 20  # Multiply for more test data

    # Run CI/CD pipeline
    ci_results = await run_ci_cd_pipeline(test_data)

    logger.info("🔄 CI/CD Pipeline Results:")
    logger.info(f"   Tests passed: {ci_results['tests_passed']}")
    logger.info(f"   Tests failed: {ci_results['tests_failed']}")
    logger.info(
        f"   Quality checks passed: {ci_results['quality_checks']['all_passed']}"
    )
    logger.info(f"   Deployment status: {ci_results['deployment_status']}")

    if ci_results["deployment_status"] == "approved":
        logger.info("✅ Deployment approved - ready for production!")
    else:
        logger.warning("⚠️ Deployment blocked - fix issues before deploying")

    return ci_results


async def run_full_demo():
    """Run the complete DataForge scaling and optimization demo."""
    logger.info("🎯 Starting DataForge Scaling & Optimization Demo")
    logger.info("=" * 60)

    results = {}

    try:
        # Demo 1: Large-scale generation
        logger.info("\n" + "=" * 50)
        large_scale_data = await demo_large_scale_generation()
        results["large_scale"] = {
            "review_count": len(large_scale_data),
            "sample_reviews": large_scale_data[:3],  # Just first 3 for demo
        }

        # Demo 2: Performance optimization
        logger.info("\n" + "=" * 50)
        perf_results = await demo_performance_optimization()
        results["performance"] = perf_results

        # Demo 3: Quality evaluation
        logger.info("\n" + "=" * 50)
        quality_results = await demo_quality_evaluation()
        results["quality"] = quality_results

        # Demo 4: MLOps pipeline
        logger.info("\n" + "=" * 50)
        pipeline_results = await demo_mlops_pipeline()
        results["mlops"] = pipeline_results

        # Demo 5: CI/CD pipeline
        logger.info("\n" + "=" * 50)
        ci_results = await demo_ci_cd_pipeline()
        results["ci_cd"] = ci_results

        # Save demo results
        output_file = "demo_results.json"
        with open(output_file, "w") as f:
            json.dump(results, f, indent=2, default=str)

        logger.info("\n" + "=" * 60)
        logger.info("🎉 Demo completed successfully!")
        logger.info(f"📁 Results saved to: {output_file}")
        logger.info("\n📊 Summary:")
        logger.info(
            f"   Large-scale generation: {results['large_scale']['review_count']} reviews"
        )
        logger.info(
            f"   Performance optimized: {results['performance']['total_time']:.3f}s operation time"
        )
        logger.info(
            f"   Quality evaluation: {results['quality']['quality_metrics']['avg_quality_score']:.3f} score"
        )
        logger.info(f"   MLOps pipeline: {results['mlops']['status']}")
        logger.info(f"   CI/CD pipeline: {results['ci_cd']['deployment_status']}")

        logger.info(
            "\n🚀 DataForge is now ready for production-scale synthetic data generation!"
        )

    except Exception as e:
        logger.error(f"❌ Demo failed: {e}")
        raise


def main():
    """Main entry point."""
    # Check if we're in an async environment
    try:
        asyncio.run(run_full_demo())
    except RuntimeError:
        # If already in an event loop, create a new one
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop.run_until_complete(run_full_demo())


if __name__ == "__main__":
    main()
