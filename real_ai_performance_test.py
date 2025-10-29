#!/usr/bin/env python3
"""
Real AI Performance Testing for DataForge

Tests actual LLM-based generation with realistic batch sizes,
GPU memory monitoring, and performance benchmarking.

Compares different models (Phi-2, Gemma, DistilGPT-2) and batch sizes
to establish meaningful performance baselines.
"""

import asyncio
import logging
import json
import time
from pathlib import Path
from typing import Dict, List, Any
import torch

# Import our real LLM processor
from src.llm_batch_processor import generate_llm_batch, LLMConfig

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


async def test_model_performance(
    model_name: str,
    batch_sizes: List[int],
    star_distribution: Dict[int, int],
    output_dir: str = "performance_tests",
) -> Dict[str, Any]:
    """
    Test performance of a specific LLM model with different batch sizes.

    Args:
        model_name: LLM model to test
        batch_sizes: List of batch sizes to test
        star_distribution: {star_rating: count} for testing
        output_dir: Directory to save results

    Returns:
        Performance results for all batch sizes
    """
    results = {
        "model": model_name,
        "tests": [],
        "gpu_available": torch.cuda.is_available(),
        "gpu_name": (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        ),
    }

    logger.info(f"🧪 Testing {model_name} performance")

    for batch_size in batch_sizes:
        logger.info(f"   Testing batch size: {batch_size}")

        # Configure for this test
        config = LLMConfig(
            model_name=model_name,
            batch_size=batch_size,
            max_concurrent=min(2, batch_size),  # Don't exceed GPU capacity
        )

        # Create output file
        output_file = f"{output_dir}/{model_name}_batch_{batch_size}_test.jsonl"

        try:
            # Run the test
            start_time = time.time()
            result = await generate_llm_batch(
                stars_distribution=star_distribution,
                output_file=output_file,
                model_name=model_name,
                batch_size=batch_size,
                max_concurrent=config.max_concurrent,
            )
            test_time = time.time() - start_time

            # Record results
            test_result = {
                "batch_size": batch_size,
                "total_reviews": result["metrics"].total_reviews,
                "total_time": result["metrics"].total_time,
                "reviews_per_second": result["metrics"].reviews_per_second,
                "avg_time_per_review": result["metrics"].avg_time_per_review,
                "gpu_memory_peak": result["metrics"].gpu_memory_peak,
                "gpu_memory_avg": result["metrics"].gpu_memory_avg,
                "cpu_memory_peak": result["metrics"].cpu_memory_peak,
                "success_rate": result["success_rate"],
                "output_file": output_file,
                "test_duration": test_time,
            }

            results["tests"].append(test_result)

            logger.info(
                f"   ✅ Batch {batch_size}: {result['metrics'].reviews_per_second:.2f} reviews/sec"
            )
            logger.info(f"      GPU Peak: {result['metrics'].gpu_memory_peak:.2f}GB")
            logger.info(f"      Time: {result['metrics'].total_time:.2f}s")

        except Exception as e:
            logger.error(f"   ❌ Failed batch {batch_size}: {e}")
            results["tests"].append(
                {
                    "batch_size": batch_size,
                    "error": str(e),
                    "success": False,
                }
            )

    return results


async def run_comprehensive_performance_test():
    """Run comprehensive performance testing across multiple models and batch sizes."""

    logger.info("🚀 Starting Real AI Performance Testing")
    logger.info("=" * 60)

    # Create output directory
    output_dir = "performance_tests"
    Path(output_dir).mkdir(exist_ok=True)

    # Test configuration
    models_to_test = ["distilgpt2", "gemma-2b", "phi-2"]  # Start with smaller models
    batch_sizes = [1, 2, 4, 8]  # Realistic batch sizes for RTX 4060

    # Small test dataset for meaningful performance measurement
    star_distribution = {
        1: 10,  # 10 one-star reviews
        2: 10,  # 10 two-star reviews
        3: 10,  # 10 three-star reviews
        4: 10,  # 10 four-star reviews
        5: 10,  # 10 five-star reviews
    }

    total_reviews = sum(star_distribution.values())
    logger.info(f"Test Dataset: {total_reviews} reviews")
    logger.info(f"Models: {models_to_test}")
    logger.info(f"Batch Sizes: {batch_sizes}")
    logger.info("")

    # Run tests for each model
    all_results = []

    for model_name in models_to_test:
        try:
            logger.info(f"🤖 Testing {model_name}")
            logger.info("-" * 40)

            model_results = await test_model_performance(
                model_name=model_name,
                batch_sizes=batch_sizes,
                star_distribution=star_distribution,
                output_dir=output_dir,
            )

            all_results.append(model_results)

            # Save intermediate results
            with open(f"{output_dir}/{model_name}_results.json", "w") as f:
                json.dump(model_results, f, indent=2)

            logger.info("")

        except Exception as e:
            logger.error(f"❌ Failed to test {model_name}: {e}")
            all_results.append(
                {
                    "model": model_name,
                    "error": str(e),
                    "tests": [],
                }
            )

    # Generate comprehensive report
    await generate_performance_report(all_results, output_dir)

    logger.info("✅ Performance testing completed!")
    logger.info(f"📁 Results saved to: {output_dir}/")


async def generate_performance_report(results: List[Dict[str, Any]], output_dir: str):
    """Generate a comprehensive performance report."""

    report = {
        "test_summary": {
            "timestamp": time.time(),
            "total_models_tested": len(results),
            "gpu_available": torch.cuda.is_available(),
            "gpu_name": (
                torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
            ),
        },
        "model_results": results,
        "recommendations": [],
    }

    # Analyze results and generate recommendations
    successful_tests = [
        r
        for r in results
        if r.get("tests") and not any(t.get("error") for t in r["tests"])
    ]

    if successful_tests:
        # Find best performing model
        best_model = max(
            successful_tests,
            key=lambda x: max(
                t["reviews_per_second"] for t in x["tests"] if "reviews_per_second" in t
            ),
        )
        best_throughput = max(
            t["reviews_per_second"]
            for t in best_model["tests"]
            if "reviews_per_second" in t
        )

        report["recommendations"].append(
            {
                "type": "best_model",
                "model": best_model["model"],
                "throughput": best_throughput,
                "reason": f"Highest throughput: {best_throughput:.2f} reviews/sec",
            }
        )

        # Find most memory efficient
        most_efficient = min(
            successful_tests,
            key=lambda x: max(
                t["gpu_memory_peak"] for t in x["tests"] if "gpu_memory_peak" in t
            ),
        )
        min_memory = min(
            t["gpu_memory_peak"]
            for t in most_efficient["tests"]
            if "gpu_memory_peak" in t
        )

        report["recommendations"].append(
            {
                "type": "memory_efficient",
                "model": most_efficient["model"],
                "memory_usage": min_memory,
                "reason": f"Lowest GPU memory usage: {min_memory:.2f}GB",
            }
        )

    # Save report
    with open(f"{output_dir}/performance_report.json", "w") as f:
        json.dump(report, f, indent=2)

    # Generate human-readable summary
    await generate_human_readable_report(report, output_dir)


async def generate_human_readable_report(report: Dict[str, Any], output_dir: str):
    """Generate a human-readable performance report."""

    report_lines = [
        "# Real AI Performance Test Results",
        "",
        f"**Test Date:** {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"**GPU Available:** {report['test_summary']['gpu_available']}",
    ]

    if report["test_summary"]["gpu_name"]:
        report_lines.append(f"**GPU Model:** {report['test_summary']['gpu_name']}")

    report_lines.extend(
        [
            "",
            "## Model Performance Summary",
            "",
            "| Model | Best Throughput | Peak GPU Memory | Status |",
            "|-------|----------------|-----------------|--------|",
        ]
    )

    for model_result in report["model_results"]:
        model = model_result["model"]

        if model_result.get("error"):
            report_lines.append(f"| {model} | - | - | ❌ Failed |")
            continue

        # Find best throughput and memory usage
        successful_tests = [
            t for t in model_result["tests"] if "reviews_per_second" in t
        ]

        if successful_tests:
            best_test = max(successful_tests, key=lambda t: t["reviews_per_second"])
            throughput = f"{best_test['reviews_per_second']:.2f}"
            memory = f"{best_test['gpu_memory_peak']:.2f}GB"
            status = "✅ Success"
        else:
            throughput = "-"
            memory = "-"
            status = "❌ No successful tests"

        report_lines.append(f"| {model} | {throughput} | {memory} | {status} |")

    # Add recommendations
    if report.get("recommendations"):
        report_lines.extend(
            [
                "",
                "## Recommendations",
                "",
            ]
        )

        for rec in report["recommendations"]:
            if rec["type"] == "best_model":
                report_lines.append(
                    f"🏆 **Best Performance:** {rec['model']} "
                    f"({rec['throughput']:.2f} reviews/sec)"
                )
            elif rec["type"] == "memory_efficient":
                report_lines.append(
                    f"💾 **Most Memory Efficient:** {rec['model']} "
                    f"({rec['memory_usage']:.2f}GB peak)"
                )

    # Save readable report
    with open(f"{output_dir}/performance_report.md", "w") as f:
        f.write("\n".join(report_lines))


async def quick_model_comparison():
    """Quick comparison of available models with small batch."""

    logger.info("🔍 Quick Model Comparison")
    logger.info("=" * 40)

    # Very small test for quick comparison
    star_distribution = {5: 5}  # Just 5 five-star reviews
    batch_size = 1

    models = ["distilgpt2", "gemma-2b"]  # Skip phi-2 for speed
    results = {}

    for model in models:
        try:
            logger.info(f"Testing {model}...")

            start_time = time.time()
            result = await generate_llm_batch(
                stars_distribution=star_distribution,
                output_file=f"quick_test_{model}.jsonl",
                model_name=model,
                batch_size=batch_size,
                max_concurrent=1,
            )
            duration = time.time() - start_time

            results[model] = {
                "duration": duration,
                "throughput": result["metrics"].reviews_per_second,
                "gpu_memory": result["metrics"].gpu_memory_peak,
                "success": True,
            }

            logger.info(
                f"✅ {model}: {results[model]['throughput']:.2f} reviews/sec, "
                f"{results[model]['gpu_memory']:.2f}GB GPU, {results[model]['duration']:.2f}s"
            )
        except Exception as e:
            logger.error(f"❌ {model} failed: {e}")
            results[model] = {"error": str(e), "success": False}

    # Print comparison
    logger.info("\n📊 Quick Comparison Results:")
    logger.info("-" * 40)

    for model, data in results.items():
        if data.get("success"):
            logger.info(f"{model}:")
            logger.info(".2f")
            logger.info(".2f")
            logger.info(".2f")
        else:
            logger.info(f"{model}: ❌ Failed")


async def main():
    """Main entry point for performance testing."""

    import argparse

    parser = argparse.ArgumentParser(description="Real AI Performance Testing")
    parser.add_argument(
        "--quick", action="store_true", help="Run quick model comparison only"
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["distilgpt2", "gemma-2b", "phi-2"],
        default=["distilgpt2", "gemma-2b"],
        help="Models to test",
    )
    parser.add_argument(
        "--batch-sizes",
        nargs="+",
        type=int,
        default=[1, 2, 4],
        help="Batch sizes to test",
    )

    args = parser.parse_args()

    if args.quick:
        await quick_model_comparison()
    else:
        # Update global models list
        global models_to_test
        models_to_test = args.models

        # Update batch sizes
        global batch_sizes
        batch_sizes = args.batch_sizes

        await run_comprehensive_performance_test()


if __name__ == "__main__":
    asyncio.run(main())
