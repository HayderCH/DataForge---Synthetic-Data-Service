#!/usr/bin/env python3
"""
Hybrid Generator Evaluation Script

Evaluates the hybrid generator and compares with previous methods.
"""

from hybrid_yelp_generator import HybridYelpGenerator
from yelp_evaluation import YelpGenerationEvaluator
import json
from pathlib import Path


def main():
    print("🚀 Hybrid Generator Evaluation")
    print("=" * 50)

    # Generate hybrid reviews for evaluation
    generator = HybridYelpGenerator()
    reviews = generator.generate_batch(100, balanced=True)  # 20 reviews per star rating

    print(f"Generated {len(reviews)} hybrid reviews")

    # Load evaluator and train classifier
    evaluator = YelpGenerationEvaluator()
    evaluator.load_generators()
    evaluator.train_sentiment_classifier()  # Train the classifier

    # Evaluate hybrid reviews using individual methods
    print("Evaluating hybrid reviews...")

    # Sentiment accuracy
    sentiment_results = evaluator.evaluate_sentiment_accuracy({"hybrid": reviews})
    sentiment_accuracy = sentiment_results.get("hybrid", 0)

    # Diversity metrics
    diversity_results = evaluator.evaluate_diversity({"hybrid": reviews})
    diversity_metrics = diversity_results.get("hybrid", {})

    # Calculate overall quality score (weighted average)
    quality_score = 0.6 * sentiment_accuracy + 0.4 * (
        1 - diversity_metrics.get("avg_similarity", 0)
    )

    hybrid_metrics = {
        "total_reviews": len(reviews),
        "sentiment_accuracy": sentiment_accuracy,
        "diversity_score": (
            diversity_metrics.get("avg_unique_words", 0) / 20.0
        ),  # Normalize to 0-1
        "quality_score": quality_score,
        "diversity_metrics": diversity_metrics,
    }

    print("\n📊 Hybrid Generation Results:")
    print(f'   Total Reviews: {hybrid_metrics["total_reviews"]}')
    print(f'   Sentiment Accuracy: {hybrid_metrics["sentiment_accuracy"]:.3f}')
    print(f'   Diversity Score: {hybrid_metrics["diversity_score"]:.3f}')
    print(f'   Quality Score: {hybrid_metrics["quality_score"]:.3f}')

    # Load previous evaluation results for comparison
    try:
        with open(
            "evaluation_results/evaluation_report.json", "r", encoding="utf-8"
        ) as f:
            previous_results = json.load(f)

        # Extract previous results for comparison
        template_sentiment = previous_results["sentiment_accuracy"]["template"]
        template_diversity = (
            previous_results["diversity_metrics"]["template"]["avg_unique_words"] / 20.0
        )
        llm_sentiment = previous_results["sentiment_accuracy"]["llm"]
        llm_diversity = (
            previous_results["diversity_metrics"]["llm"]["avg_unique_words"] / 20.0
        )

        print("\n🔍 Comparison with Previous Methods:")
        print(
            f"   Template Generator: {template_sentiment:.3f} sentiment, "
            f"{template_diversity:.3f} diversity"
        )
        print(
            f"   LLM Generator: {llm_sentiment:.3f} sentiment, "
            f"{llm_diversity:.3f} diversity"
        )
        print(
            f"   Hybrid Generator: "
            f'{hybrid_metrics["sentiment_accuracy"]:.3f} '
            f'sentiment, {hybrid_metrics["diversity_score"]:.3f} '
            f"diversity"
        )

        # Calculate improvements
        hybrid_improvement = (
            (hybrid_metrics["sentiment_accuracy"] - template_sentiment)
            + (hybrid_metrics["diversity_score"] - llm_diversity)
        ) / 2

        print(
            f"   Hybrid Improvement: {hybrid_improvement:+.3f} "
            f"(balanced combination)"
        )

    except FileNotFoundError:
        print("   Previous evaluation results not found for comparison")

    # Save hybrid results
    Path("evaluation_results").mkdir(exist_ok=True)
    with open(
        "evaluation_results/hybrid_evaluation_report.json", "w", encoding="utf-8"
    ) as f:
        json.dump(hybrid_metrics, f, indent=2)

    print(
        "\n💾 Saved hybrid evaluation to "
        "evaluation_results/hybrid_evaluation_report.json"
    )

    # Show sample reviews
    print("\nSample Reviews:")
    for i, review in enumerate(reviews[:5], 1):
        print(
            f'{i}. {review["stars"]}⭐ '
            f'({review.get("method", "unknown")}): '
            f'{review["text"][:80]}...'
        )


if __name__ == "__main__":
    main()
