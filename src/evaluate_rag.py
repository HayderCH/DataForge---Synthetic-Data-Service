#!/usr/bin/env python3
"""
Evaluate RAG-Enhanced Yelp Review Generation

Compares RAG system performance against template, LLM, and hybrid baselines.
Evaluates quality improvements from retrieval-augmented generation.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Any

from yelp_rag_generator import YelpRAGGenerator
from yelp_evaluation import YelpGenerationEvaluator

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
logger = logging.getLogger(__name__)


def main():
    """Main evaluation function."""
    print("🚀 RAG Generator Evaluation")
    print("=" * 50)

    # Initialize RAG generator
    rag_generator = YelpRAGGenerator()

    # Generate RAG reviews for evaluation
    print("Generating RAG-enhanced reviews...")
    reviews = rag_generator.generate_batch(
        100, balanced=True
    )  # 20 reviews per star rating

    print(f"Generated {len(reviews)} RAG-enhanced reviews")

    # Load evaluator and train classifier
    evaluator = YelpGenerationEvaluator()
    evaluator.load_generators()
    evaluator.train_sentiment_classifier()  # Train the classifier

    # Evaluate RAG reviews
    print("Evaluating RAG reviews...")

    # Sentiment accuracy
    sentiment_results = evaluator.evaluate_sentiment_accuracy({"rag": reviews})
    sentiment_accuracy = sentiment_results.get("rag", 0)

    # Diversity metrics
    diversity_results = evaluator.evaluate_diversity({"rag": reviews})
    diversity_metrics = diversity_results.get("rag", {})

    # Calculate overall quality score (weighted average)
    quality_score = 0.6 * sentiment_accuracy + 0.4 * (
        1 - diversity_metrics.get("avg_similarity", 0)
    )

    rag_metrics = {
        "total_reviews": len(reviews),
        "sentiment_accuracy": sentiment_accuracy,
        "diversity_score": diversity_metrics.get("avg_unique_words", 0)
        / 20.0,  # Normalize to 0-1
        "quality_score": quality_score,
        "diversity_metrics": diversity_metrics,
    }

    print("\n📊 RAG Generation Results:")
    print(f"   Total Reviews: {rag_metrics['total_reviews']}")
    print(f"   Sentiment Accuracy: {rag_metrics['sentiment_accuracy']:.3f}")
    print(f"   Diversity Score: {rag_metrics['diversity_score']:.3f}")
    print(f"   Quality Score: {rag_metrics['quality_score']:.3f}")

    # Load previous evaluation results for comparison
    try:
        with open(
            "evaluation_results/evaluation_report.json", "r", encoding="utf-8"
        ) as f:
            previous_results = json.load(f)

        with open(
            "evaluation_results/hybrid_evaluation_report.json", "r", encoding="utf-8"
        ) as f:
            hybrid_results = json.load(f)

        # Extract previous results for comparison
        template_sentiment = previous_results["sentiment_accuracy"]["template"]
        template_diversity = (
            previous_results["diversity_metrics"]["template"]["avg_unique_words"] / 20.0
        )
        llm_sentiment = previous_results["sentiment_accuracy"]["llm"]
        llm_diversity = (
            previous_results["diversity_metrics"]["llm"]["avg_unique_words"] / 20.0
        )
        hybrid_sentiment = hybrid_results["sentiment_accuracy"]
        hybrid_diversity = hybrid_results["diversity_score"]

        print("\n🔍 Comparison with Previous Methods:")
        print(
            f"   Template Generator: {template_sentiment:.3f} sentiment, {template_diversity:.3f} diversity"
        )
        print(
            f"   LLM Generator: {llm_sentiment:.3f} sentiment, {llm_diversity:.3f} diversity"
        )
        print(
            f"   Hybrid Generator: {hybrid_sentiment:.3f} sentiment, {hybrid_diversity:.3f} diversity"
        )
        print(
            f"   RAG Generator: {rag_metrics['sentiment_accuracy']:.3f} sentiment, {rag_metrics['diversity_score']:.3f} diversity"
        )

        # Calculate improvements over hybrid
        rag_improvement = (
            (rag_metrics["sentiment_accuracy"] - hybrid_sentiment)
            + (rag_metrics["diversity_score"] - hybrid_diversity)
        ) / 2

        print(
            f"   RAG Improvement over Hybrid: {rag_improvement:+.3f} (contextual enhancement)"
        )

    except FileNotFoundError:
        print("   Previous evaluation results not found for comparison")

    # Save RAG results
    Path("evaluation_results").mkdir(exist_ok=True)
    with open(
        "evaluation_results/rag_evaluation_report.json", "w", encoding="utf-8"
    ) as f:
        json.dump(rag_metrics, f, indent=2)

    print("\n💾 Saved RAG evaluation to evaluation_results/rag_evaluation_report.json")

    # Show sample reviews with RAG context
    print("\nSample RAG Reviews:")
    for i, review in enumerate(reviews[:5], 1):
        print(
            f"{i}. {review['stars']}⭐ (rag_enhanced, {review.get('context_reviews', 0)} context reviews): {review['text'][:80]}..."
        )

    print("\n✅ RAG Evaluation completed!")


if __name__ == "__main__":
    main()
