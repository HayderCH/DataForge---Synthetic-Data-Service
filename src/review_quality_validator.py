#!/usr/bin/env python3
"""
Quality Validator for Synthetic Yelp Reviews

Provides automated quality assessment for generated reviews including:
- Sentiment alignment with star ratings
- Length and realism validation
- Diversity and uniqueness metrics
- Content coherence and relevance checks
"""

import string
from typing import List, Dict, Any
from collections import Counter
import logging
from dataclasses import dataclass
from textblob import TextBlob
import nltk

# Download required NLTK data
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt", quiet=True)

try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords", quiet=True)

from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize, word_tokenize

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class QualityMetrics:
    """Quality assessment results for a single review."""

    review_id: str
    star_rating: int

    # Sentiment Analysis
    sentiment_score: float  # -1 to 1 (TextBlob)
    sentiment_alignment: float  # How well sentiment matches star rating (0-1)

    # Length Metrics
    word_count: int
    sentence_count: int
    char_count: int
    length_score: float  # 0-1 based on realistic length

    # Realism Metrics
    has_punctuation: bool
    has_capitalization: bool
    avg_sentence_length: float
    realism_score: float  # 0-1 composite realism score

    # Diversity Metrics
    unique_word_ratio: float
    lexical_diversity: float

    # Content Quality
    coherence_score: float  # 0-1 based on sentence flow
    business_relevance_score: float  # 0-1 based on business-specific terms
    grammar_score: float  # 0-1 basic grammar checks

    # Enhanced Quality Metrics
    semantic_similarity_score: float  # 0-1 (lower better - less similar)
    business_context_score: float  # 0-1 contextual appropriateness
    vocabulary_richness_score: float  # 0-1 lexical diversity/sophistication
    contextual_relevance_score: float  # 0-1 business context fit

    # Overall Quality
    overall_quality_score: float  # 0-1 weighted composite
    quality_grade: str  # A, B, C, D, F

    # Issues Found
    issues: List[str]


class ReviewQualityValidator:
    """
    Comprehensive quality validator for synthetic Yelp reviews.

    Assesses multiple dimensions of review quality to ensure generated
    content meets production standards for synthetic data.
    """

    def __init__(self):
        """Initialize the quality validator."""
        self.stop_words = set(stopwords.words("english"))

        # Business-specific keywords for relevance checking
        self.business_keywords = {
            "restaurant": [
                "food",
                "service",
                "menu",
                "atmosphere",
                "waiter",
                "server",
                "dish",
                "meal",
                "taste",
                "flavor",
                "fresh",
                "cooked",
                "price",
                "value",
                "portion",
                "drink",
                "wine",
                "beer",
                "coffee",
                "dessert",
            ],
            "bar": [
                "drink",
                "bar",
                "bartender",
                "cocktail",
                "beer",
                "wine",
                "music",
                "crowd",
                "atmosphere",
                "happy hour",
                "shot",
                "liquor",
            ],
            "cafe": [
                "coffee",
                "tea",
                "pastry",
                "bakery",
                "breakfast",
                "lunch",
                "sandwich",
                "salad",
                "smoothie",
                "juice",
                "wifi",
                "study",
            ],
            "hotel": [
                "room",
                "bed",
                "bathroom",
                "staff",
                "check-in",
                "check-out",
                "clean",
                "comfortable",
                "pool",
                "gym",
                "breakfast",
                "lobby",
            ],
            "retail": [
                "store",
                "shopping",
                "product",
                "price",
                "staff",
                "selection",
                "quality",
                "return",
                "fitting room",
                "cashier",
                "inventory",
            ],
        }

        # Star rating expectations for sentiment alignment
        self.sentiment_ranges = {
            1: (-1.0, -0.3),  # Very negative
            2: (-0.5, -0.1),  # Negative
            3: (-0.2, 0.2),  # Neutral
            4: (0.1, 0.6),  # Positive
            5: (0.4, 1.0),  # Very positive
        }

    def validate_reviews(
        self, reviews: List[Dict[str, Any]], business_type: str = "restaurant"
    ) -> List[QualityMetrics]:
        """
        Validate a batch of reviews and return quality metrics.

        Args:
            reviews: List of review dictionaries with 'text', 'stars', 'id' keys
            business_type: Type of business for relevance checking

        Returns:
            List of QualityMetrics objects
        """
        logger.info(f"Validating {len(reviews)} reviews for quality...")

        results = []
        for review in reviews:
            metrics = self._assess_single_review(review, business_type)
            results.append(metrics)

        # Calculate batch-level diversity metrics
        self._add_batch_diversity_metrics(results)

        logger.info(
            f"Quality validation complete. Average quality score: {sum(r.overall_quality_score for r in results) / len(results):.2f}"
        )
        return results

    def _assess_single_review(
        self, review: Dict[str, Any], business_type: str
    ) -> QualityMetrics:
        """Assess quality metrics for a single review."""
        review_id = review.get("id", "unknown")
        text = review.get("text", "")
        stars = review.get("stars", 3)

        # Basic text analysis
        blob = TextBlob(text)
        sentences = sent_tokenize(text)
        words = word_tokenize(text.lower())
        words_no_stop = [w for w in words if w not in self.stop_words and w.isalnum()]

        # Sentiment Analysis
        sentiment_score = blob.sentiment.polarity
        sentiment_alignment = self._calculate_sentiment_alignment(
            sentiment_score, stars
        )

        # Length Metrics
        word_count = len(words)
        sentence_count = len(sentences)
        char_count = len(text)
        length_score = self._calculate_length_score(word_count, sentence_count)

        # Realism Metrics
        has_punctuation = any(char in string.punctuation for char in text)
        has_capitalization = any(char.isupper() for char in text)
        avg_sentence_length = word_count / max(sentence_count, 1)
        realism_score = self._calculate_realism_score(
            has_punctuation, has_capitalization, avg_sentence_length, word_count
        )

        # Diversity Metrics (individual review level)
        unique_word_ratio = len(set(words)) / max(len(words), 1)
        lexical_diversity = len(set(words_no_stop)) / max(len(words_no_stop), 1)

        # Content Quality
        coherence_score = self._calculate_coherence_score(sentences)
        business_relevance_score = self._calculate_business_relevance(
            text, business_type
        )
        grammar_score = self._calculate_grammar_score(text)

        # Enhanced Quality Metrics
        semantic_similarity_score = 1.0  # Placeholder - calculated at batch level
        business_context_score = self._calculate_business_context_score(
            text, business_type
        )
        vocabulary_richness_score = self._calculate_vocabulary_richness(
            words, words_no_stop
        )
        contextual_relevance_score = self._calculate_contextual_relevance(
            text, business_type, stars
        )

        # Enhanced Quality Metrics
        semantic_similarity_score = 1.0  # Placeholder - batch level
        business_context_score = self._calculate_business_context_score(
            text, business_type
        )
        vocabulary_richness_score = self._calculate_vocabulary_richness(
            words, words_no_stop
        )
        contextual_relevance_score = self._calculate_contextual_relevance(
            text, business_type, stars
        )

        # Overall Quality Score (weighted average)
        weights = {
            "sentiment_alignment": 0.20,
            "length_score": 0.12,
            "realism_score": 0.15,
            "lexical_diversity": 0.08,
            "coherence_score": 0.08,
            "business_relevance_score": 0.08,
            "grammar_score": 0.08,
            "business_context_score": 0.08,
            "vocabulary_richness_score": 0.08,
            "contextual_relevance_score": 0.05,
        }

        overall_quality_score = (
            sentiment_alignment * weights["sentiment_alignment"]
            + length_score * weights["length_score"]
            + realism_score * weights["realism_score"]
            + lexical_diversity * weights["lexical_diversity"]
            + coherence_score * weights["coherence_score"]
            + business_relevance_score * weights["business_relevance_score"]
            + grammar_score * weights["grammar_score"]
            + business_context_score * weights["business_context_score"]
            + vocabulary_richness_score * weights["vocabulary_richness_score"]
            + contextual_relevance_score * weights["contextual_relevance_score"]
        )

        # Quality Grade
        quality_grade = self._calculate_grade(overall_quality_score)

        # Issues Found
        issues = self._identify_issues(
            sentiment_alignment,
            length_score,
            realism_score,
            lexical_diversity,
            coherence_score,
            business_relevance_score,
            grammar_score,
        )

        return QualityMetrics(
            review_id=review_id,
            star_rating=stars,
            sentiment_score=sentiment_score,
            sentiment_alignment=sentiment_alignment,
            word_count=word_count,
            sentence_count=sentence_count,
            char_count=char_count,
            length_score=length_score,
            has_punctuation=has_punctuation,
            has_capitalization=has_capitalization,
            avg_sentence_length=avg_sentence_length,
            realism_score=realism_score,
            unique_word_ratio=unique_word_ratio,
            lexical_diversity=lexical_diversity,
            coherence_score=coherence_score,
            business_relevance_score=business_relevance_score,
            grammar_score=grammar_score,
            semantic_similarity_score=semantic_similarity_score,
            business_context_score=business_context_score,
            vocabulary_richness_score=vocabulary_richness_score,
            contextual_relevance_score=contextual_relevance_score,
            overall_quality_score=overall_quality_score,
            quality_grade=quality_grade,
            issues=issues,
        )

    def _calculate_sentiment_alignment(
        self, sentiment_score: float, stars: int
    ) -> float:
        """Calculate how well sentiment matches expected range for star rating."""
        expected_min, expected_max = self.sentiment_ranges.get(stars, (-0.2, 0.2))

        if expected_min <= sentiment_score <= expected_max:
            return 1.0
        elif sentiment_score < expected_min:
            # Too negative for rating
            return max(0, 1.0 - abs(sentiment_score - expected_min) * 2)
        else:
            # Too positive for rating
            return max(0, 1.0 - abs(sentiment_score - expected_max) * 2)

    def _calculate_length_score(self, word_count: int, sentence_count: int) -> float:
        """Calculate length appropriateness score."""
        # Ideal review: 50-200 words, 2-6 sentences
        word_score = (
            1.0
            if 50 <= word_count <= 200
            else max(0, 1.0 - abs(word_count - 125) / 125)
        )
        sentence_score = (
            1.0
            if 2 <= sentence_count <= 6
            else max(0, 1.0 - abs(sentence_count - 4) / 4)
        )

        return (word_score + sentence_score) / 2

    def _calculate_realism_score(
        self,
        has_punctuation: bool,
        has_capitalization: bool,
        avg_sentence_length: float,
        word_count: int,
    ) -> float:
        """Calculate realism score based on review characteristics."""
        scores = []

        # Punctuation and capitalization are essential
        scores.append(1.0 if has_punctuation else 0.0)
        scores.append(1.0 if has_capitalization else 0.0)

        # Average sentence length should be reasonable (10-25 words)
        sentence_length_score = (
            1.0
            if 10 <= avg_sentence_length <= 25
            else max(0, 1.0 - abs(avg_sentence_length - 17.5) / 17.5)
        )
        scores.append(sentence_length_score)

        # Word count should be substantial
        word_count_score = min(1.0, word_count / 50)  # At least 50 words for realism
        scores.append(word_count_score)

        return sum(scores) / len(scores)

    def _calculate_coherence_score(self, sentences: List[str]) -> float:
        """Calculate coherence based on sentence flow and transitions."""
        if len(sentences) < 2:
            return 0.5  # Single sentence reviews are less coherent

        # Simple coherence check: look for transition words
        transition_words = [
            "however",
            "but",
            "although",
            "though",
            "while",
            "when",
            "after",
            "before",
            "then",
            "also",
            "and",
            "or",
            "so",
            "because",
            "since",
        ]

        total_transitions = 0
        for sentence in sentences:
            sentence_lower = sentence.lower()
            for word in transition_words:
                if word in sentence_lower:
                    total_transitions += 1
                    break  # Count each sentence only once

        # Normalize by number of sentence pairs
        coherence_ratio = total_transitions / max(len(sentences) - 1, 1)
        return min(1.0, coherence_ratio * 2)  # Scale up slightly

    def _calculate_business_relevance(self, text: str, business_type: str) -> float:
        """Calculate how relevant the review is to the business type."""
        keywords = self.business_keywords.get(business_type, [])
        if not keywords:
            return 0.5  # Neutral if no keywords defined

        text_lower = text.lower()
        found_keywords = sum(1 for keyword in keywords if keyword in text_lower)

        # Require at least 2-3 relevant keywords for good relevance
        relevance_ratio = found_keywords / max(
            len(keywords) * 0.1, 3
        )  # At least 10% or 3 keywords
        return min(1.0, relevance_ratio)

    def _calculate_grammar_score(self, text: str) -> float:
        """Basic grammar and structure checking."""
        scores = []

        # Check for basic sentence structure
        sentences = sent_tokenize(text)
        valid_sentences = 0
        for sentence in sentences:
            # Basic checks: ends with punctuation, has subject-like structure
            stripped = sentence.strip()
            if stripped and (
                stripped.endswith((".", "!", "?"))
                or len(stripped.split()) >= 3  # At least 3 words
            ):
                valid_sentences += 1

        sentence_score = valid_sentences / max(len(sentences), 1)
        scores.append(sentence_score)

        # Check for excessive repetition (simple duplicate word check)
        words = word_tokenize(text.lower())
        word_counts = Counter(words)
        repeated_words = sum(1 for count in word_counts.values() if count > 3)
        repetition_penalty = max(0, 1.0 - repeated_words * 0.1)
        scores.append(repetition_penalty)

        return sum(scores) / len(scores)

    def _calculate_grade(self, score: float) -> str:
        """Convert quality score to letter grade."""
        if score >= 0.9:
            return "A"
        elif score >= 0.8:
            return "B"
        elif score >= 0.7:
            return "C"
        elif score >= 0.6:
            return "D"
        else:
            return "F"

    def _identify_issues(
        self,
        sentiment_alignment: float,
        length_score: float,
        realism_score: float,
        lexical_diversity: float,
        coherence_score: float,
        business_relevance: float,
        grammar_score: float,
    ) -> List[str]:
        """Identify specific quality issues."""
        issues = []

        if sentiment_alignment < 0.5:
            issues.append("Sentiment doesn't match star rating")

        if length_score < 0.5:
            issues.append("Review length inappropriate")

        if realism_score < 0.6:
            issues.append("Review lacks realistic characteristics")

        if lexical_diversity < 0.4:
            issues.append("Review vocabulary too repetitive")

        if coherence_score < 0.3:
            issues.append("Review lacks coherence")

        if business_relevance < 0.3:
            issues.append("Review not relevant to business type")

        if grammar_score < 0.6:
            issues.append("Grammar or structure issues")

        return issues

    def _calculate_business_context_score(self, text: str, business_type: str) -> float:
        """Calculate contextual appropriateness for business type."""
        text_lower = text.lower()
        score = 0.0

        # Business-specific context patterns
        context_patterns = {
            "restaurant": [
                "food",
                "menu",
                "dish",
                "taste",
                "flavor",
                "fresh",
                "cooked",
                "waiter",
                "server",
                "chef",
                "kitchen",
                "atmosphere",
                "ambiance",
                "reservation",
                "table",
                "seat",
                "bill",
                "tip",
            ],
            "bar": [
                "drink",
                "bar",
                "bartender",
                "cocktail",
                "beer",
                "wine",
                "liquor",
                "shot",
                "happy hour",
                "music",
                "crowd",
                "dance",
                "party",
            ],
            "cafe": [
                "coffee",
                "tea",
                "bakery",
                "pastry",
                "sandwich",
                "breakfast",
                "lunch",
                "wifi",
                "study",
                "work",
                "meeting",
            ],
            "hotel": [
                "room",
                "bed",
                "bathroom",
                "check-in",
                "check-out",
                "staff",
                "clean",
                "comfortable",
                "pool",
                "gym",
                "lobby",
                "elevator",
            ],
        }

        patterns = context_patterns.get(business_type, [])
        found_patterns = sum(1 for pattern in patterns if pattern in text_lower)

        # Score based on context relevance
        if found_patterns >= 5:
            score = 1.0
        elif found_patterns >= 3:
            score = 0.8
        elif found_patterns >= 1:
            score = 0.6
        else:
            score = 0.3  # Some basic context even without specific terms

        return score

    def _calculate_vocabulary_richness(
        self, words: List[str], words_no_stop: List[str]
    ) -> float:
        """Calculate vocabulary richness and sophistication."""
        if not words or not words_no_stop:
            return 0.0

        # Lexical diversity (unique words ratio)
        diversity_score = len(set(words)) / len(words)

        # Sophistication score (longer, less common words)
        avg_word_length = sum(len(word) for word in words_no_stop) / len(words_no_stop)
        long_words = sum(1 for word in words_no_stop if len(word) > 6)
        sophistication_score = min(
            1.0, (avg_word_length / 6.0) * (long_words / max(len(words_no_stop), 1))
        )

        # Combine metrics
        richness_score = (diversity_score * 0.6) + (sophistication_score * 0.4)

        return min(1.0, richness_score)

    def _calculate_contextual_relevance(
        self, text: str, business_type: str, stars: int
    ) -> float:
        """Calculate how well review context fits business type and rating."""
        text_lower = text.lower()
        score = 0.5  # Base score

        # Business-specific expectations
        expectations = {
            "restaurant": {
                1: [
                    "bad",
                    "terrible",
                    "worst",
                    "awful",
                    "horrible",
                    "cold",
                    "overcooked",
                ],
                5: [
                    "amazing",
                    "excellent",
                    "best",
                    "delicious",
                    "perfect",
                    "fantastic",
                ],
            },
            "bar": {
                1: ["crowded", "loud", "expensive", "slow", "dirty"],
                5: ["fun", "great", "music", "atmosphere", "friendly", "vibe"],
            },
            "cafe": {
                1: ["slow", "cold", "expensive", "crowded", "dirty"],
                5: ["cozy", "quiet", "fresh", "friendly", "perfect", "relaxing"],
            },
            "hotel": {
                1: ["dirty", "uncomfortable", "noisy", "rude", "broken"],
                5: ["clean", "comfortable", "quiet", "helpful", "luxury", "spacious"],
            },
        }

        # Check for appropriate sentiment words
        if business_type in expectations and stars in expectations[business_type]:
            expected_words = expectations[business_type][stars]
            found_words = sum(1 for word in expected_words if word in text_lower)

            if found_words > 0:
                score += 0.3  # Bonus for using appropriate sentiment words

        # Check for business-specific context
        business_context = self._calculate_business_context_score(text, business_type)
        score += business_context * 0.2

        return min(1.0, score)

    def _add_batch_diversity_metrics(self, metrics_list: List[QualityMetrics]) -> None:
        """Add batch-level diversity and similarity analysis."""
        if len(metrics_list) < 2:
            return

        # Use word count, sentence count, and lexical diversity
        # as similarity proxies
        total_similarity = 0.0
        pair_count = 0

        for i in range(len(metrics_list)):
            for j in range(i + 1, len(metrics_list)):
                result_i = metrics_list[i]
                result_j = metrics_list[j]

                # Calculate similarity based on multiple factors
                word_diff = abs(result_i.word_count - result_j.word_count)
                word_sim = 1.0 - word_diff / max(
                    result_i.word_count, result_j.word_count, 1
                )
                sent_diff = abs(result_i.sentence_count - result_j.sentence_count)
                sent_sim = 1.0 - sent_diff / max(
                    result_i.sentence_count, result_j.sentence_count, 1
                )
                lex_sim = 1.0 - abs(
                    result_i.lexical_diversity - result_j.lexical_diversity
                )

                # Weighted similarity score
                pair_similarity = (word_sim * 0.3) + (sent_sim * 0.3) + (lex_sim * 0.4)
                total_similarity += pair_similarity
                pair_count += 1

        avg_similarity = total_similarity / max(pair_count, 1)

        # Set semantic similarity for each result
        # (lower is better - more diverse)
        for result in metrics_list:
            result.semantic_similarity_score = avg_similarity

    def get_quality_summary(self, metrics: List[QualityMetrics]) -> Dict[str, Any]:
        """Generate a summary of quality metrics for a batch."""
        if not metrics:
            return {}

        total_reviews = len(metrics)
        avg_quality = sum(m.overall_quality_score for m in metrics) / total_reviews

        grade_distribution = Counter(m.quality_grade for m in metrics)
        avg_sentiment_alignment = (
            sum(m.sentiment_alignment for m in metrics) / total_reviews
        )
        avg_length_score = sum(m.length_score for m in metrics) / total_reviews
        avg_realism = sum(m.realism_score for m in metrics) / total_reviews

        # Issue frequency
        all_issues = []
        for m in metrics:
            all_issues.extend(m.issues)
        issue_counts = Counter(all_issues)

        return {
            "total_reviews": total_reviews,
            "average_quality_score": round(avg_quality, 3),
            "grade_distribution": dict(grade_distribution),
            "average_sentiment_alignment": round(avg_sentiment_alignment, 3),
            "average_length_score": round(avg_length_score, 3),
            "average_realism_score": round(avg_realism, 3),
            "common_issues": dict(issue_counts.most_common(5)),
            "quality_distribution": {
                "excellent": len([m for m in metrics if m.quality_grade in ["A", "B"]]),
                "good": len([m for m in metrics if m.quality_grade == "C"]),
                "needs_improvement": len(
                    [m for m in metrics if m.quality_grade in ["D", "F"]]
                ),
            },
        }


# Example usage
if __name__ == "__main__":
    validator = ReviewQualityValidator()

    # Example reviews
    sample_reviews = [
        {
            "id": "review_1",
            "text": "This restaurant was amazing! The food was delicious and the service was excellent. I would definitely come back.",
            "stars": 5,
        },
        {
            "id": "review_2",
            "text": "Bad experience. Food cold. Waiter rude. Never again.",
            "stars": 1,
        },
    ]

    validation_results = validator.validate_reviews(sample_reviews, "restaurant")
    summary = validator.get_quality_summary(validation_results)

    print("Quality Summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")

    print("\nDetailed Results:")
    for review_result in validation_results:
        print(
            f"Review {review_result.review_id}: "
            f"Grade {review_result.quality_grade} "
            f"({review_result.overall_quality_score:.2f})"
        )
        if review_result.issues:
            print(f"  Issues: {review_result.issues}")
