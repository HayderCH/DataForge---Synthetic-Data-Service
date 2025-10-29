#!/usr/bin/env python3
"""
Demo script showcasing the enhanced quality metrics for synthetic Yelp reviews.
This demonstrates the new business context, vocabulary richness, and contextual relevance metrics.
"""

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.review_quality_validator import ReviewQualityValidator


def main():
    validator = ReviewQualityValidator()

    # Example reviews with different quality levels
    sample_reviews = [
        {
            "id": "high_quality_restaurant",
            "text": "This restaurant exceeded all expectations! The ambiance was cozy and inviting, the service impeccable, and the food absolutely delicious. The chef's special pasta was perfectly cooked with fresh ingredients. I will definitely return and recommend to friends.",
            "stars": 5,
        },
        {
            "id": "medium_quality_restaurant",
            "text": "The food was okay. Service was average. Nothing special but not terrible either.",
            "stars": 3,
        },
        {
            "id": "low_quality_restaurant",
            "text": "Bad food bad service. Don't go here.",
            "stars": 1,
        },
        {
            "id": "high_quality_hotel",
            "text": "Exceptional hotel experience! The room was immaculate, the staff incredibly helpful, and the amenities top-notch. The bed was comfortable, the bathroom luxurious, and the location perfect. Highly recommend for business or leisure travelers.",
            "stars": 5,
        },
        {
            "id": "medium_quality_hotel",
            "text": "The hotel was clean and the staff was friendly. Room was basic but functional.",
            "stars": 3,
        },
    ]

    print("=== Enhanced Quality Metrics Demo ===\n")

    # Test restaurant reviews
    print("RESTAURANT REVIEWS:")
    print("-" * 50)

    restaurant_reviews = [r for r in sample_reviews if "restaurant" in r["id"]]
    restaurant_results = validator.validate_reviews(restaurant_reviews, "restaurant")

    for result in restaurant_results:
        print(f"\nReview: {result.review_id}")
        print(f"Overall Quality Score: {result.overall_quality_score:.3f}")
        print(f"Grade: {result.quality_grade}")
        print(f"Business Context Score: {result.business_context_score:.3f}")
        print(f"Vocabulary Richness Score: {result.vocabulary_richness_score:.3f}")
        print(f"Contextual Relevance Score: {result.contextual_relevance_score:.3f}")
        print(f"Semantic Similarity Score: {result.semantic_similarity_score:.3f}")
        if result.issues:
            print(f"Issues: {result.issues}")

    print("\n\nHOTEL REVIEWS:")
    print("-" * 50)

    hotel_reviews = [r for r in sample_reviews if "hotel" in r["id"]]
    hotel_results = validator.validate_reviews(hotel_reviews, "hotel")

    for result in hotel_results:
        print(f"\nReview: {result.review_id}")
        print(f"Overall Quality Score: {result.overall_quality_score:.3f}")
        print(f"Grade: {result.quality_grade}")
        print(f"Business Context Score: {result.business_context_score:.3f}")
        print(f"Vocabulary Richness Score: {result.vocabulary_richness_score:.3f}")
        print(f"Contextual Relevance Score: {result.contextual_relevance_score:.3f}")
        print(f"Semantic Similarity Score: {result.semantic_similarity_score:.3f}")
        if result.issues:
            print(f"Issues: {result.issues}")

    # Summary
    print("\n\n=== SUMMARY ===")
    all_results = restaurant_results + hotel_results
    summary = validator.get_quality_summary(all_results)

    print(f"Total Reviews Analyzed: {summary['total_reviews']}")
    print(f"Average Quality Score: {summary['average_quality_score']:.3f}")
    print(f"Grade Distribution: {summary['grade_distribution']}")
    print(f"Quality Distribution: {summary['quality_distribution']}")

    print("\n=== Enhanced Metrics Benefits ===")
    print(
        "✓ Business Context Score: Ensures reviews mention relevant business-specific terms"
    )
    print(
        "✓ Vocabulary Richness Score: Measures lexical sophistication and word choice quality"
    )
    print(
        "✓ Contextual Relevance Score: Validates that sentiment matches star rating expectations"
    )
    print(
        "✓ Semantic Similarity Score: Detects batch-level diversity to prevent repetitive content"
    )
    print(
        "✓ Performance Optimized: Model reuse prevents multiple Phi-2 loads during regeneration"
    )


if __name__ == "__main__":
    main()
