#!/usr/bin/env python3
"""
Test script for the Review Quality Validator

Tests the quality assessment functionality with sample reviews.
"""

import json
from src.review_quality_validator import ReviewQualityValidator


def test_quality_validator():
    """Test the quality validator with sample reviews."""
    print("🧪 Testing Review Quality Validator")
    print("=" * 50)

    # Initialize validator
    validator = ReviewQualityValidator()

    # Sample reviews with different quality levels
    sample_reviews = [
        {
            "id": "excellent_review",
            "text": "This restaurant exceeded all my expectations! The food was absolutely delicious, with perfectly cooked steaks and fresh ingredients. The service was impeccable - our waiter was attentive without being intrusive. The atmosphere was cozy and romantic. I will definitely be returning and recommending this place to all my friends.",
            "stars": 5,
        },
        {
            "id": "good_review",
            "text": "Nice place for dinner. The food was good and the service was fine. Nothing special but I would come back.",
            "stars": 4,
        },
        {"id": "mediocre_review", "text": "It was okay. Food was average.", "stars": 3},
        {
            "id": "poor_review",
            "text": "Bad experience. Food cold. Waiter rude. Never again.",
            "stars": 1,
        },
        {
            "id": "sentiment_mismatch",
            "text": "This place was absolutely terrible! The worst dining experience ever. I hated every minute of it.",
            "stars": 5,  # Wrong rating for negative sentiment
        },
        {
            "id": "irrelevant_review",
            "text": "I bought a new car today. The weather is nice. Politics are boring.",
            "stars": 3,  # Not restaurant-related
        },
    ]

    print(f"📊 Validating {len(sample_reviews)} sample reviews...")
    print()

    # Validate reviews
    results = validator.validate_reviews(sample_reviews, "restaurant")

    # Get summary
    summary = validator.get_quality_summary(results)

    # Print summary
    print("📈 QUALITY SUMMARY")
    print("-" * 30)
    print(f"Total Reviews: {summary['total_reviews']}")
    print(".3f")
    print(f"Grade Distribution: {summary['grade_distribution']}")
    print(".3f")
    print(".3f")
    print(".3f")
    print()

    print("🎯 QUALITY DISTRIBUTION")
    print("-" * 30)
    dist = summary["quality_distribution"]
    print(f"Excellent (A-B): {dist['excellent']}")
    print(f"Good (C): {dist['good']}")
    print(f"Needs Improvement (D-F): {dist['needs_improvement']}")
    print()

    print("⚠️  COMMON ISSUES")
    print("-" * 30)
    for issue, count in summary["common_issues"].items():
        print(f"{issue}: {count}")
    print()

    # Print detailed results
    print("📋 DETAILED RESULTS")
    print("-" * 50)
    for result in results:
        print(f"Review: {result.review_id}")
        print(
            f"  Grade: {result.quality_grade} (Score: {result.overall_quality_score:.2f})"
        )
        print(f"  Stars: {result.star_rating}, Sentiment: {result.sentiment_score:.2f}")
        print(f"  Sentiment Alignment: {result.sentiment_alignment:.2f}")
        print(f"  Length: {result.word_count} words, {result.sentence_count} sentences")
        print(f"  Lexical Diversity: {result.lexical_diversity:.2f}")
        print(f"  Business Relevance: {result.business_relevance_score:.2f}")

        if result.issues:
            print(f"  Issues: {', '.join(result.issues)}")
        print()

    # Save results to file
    output_data = {
        "summary": summary,
        "detailed_results": [
            {
                "review_id": r.review_id,
                "stars": r.star_rating,
                "quality_score": r.overall_quality_score,
                "grade": r.quality_grade,
                "sentiment_score": r.sentiment_score,
                "sentiment_alignment": r.sentiment_alignment,
                "word_count": r.word_count,
                "lexical_diversity": r.lexical_diversity,
                "business_relevance": r.business_relevance_score,
                "issues": r.issues,
            }
            for r in results
        ],
    }

    with open("data/quality_validation_test_results.json", "w") as f:
        json.dump(output_data, f, indent=2)

    print("💾 Results saved to data/quality_validation_test_results.json")
    print()
    print("✅ Quality validation test completed!")


if __name__ == "__main__":
    test_quality_validator()
