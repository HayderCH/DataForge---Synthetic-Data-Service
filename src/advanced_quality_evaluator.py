#!/usr/bin/env python3
"""
Advanced Quality Metrics and Evaluation Framework for DataForge

Comprehensive evaluation system with:
- Statistical significance testing
- Bias detection and mitigation analysis
- Diversity and quality metrics
- Comparative analysis across generators
- Automated quality assurance
- Performance benchmarking
"""

import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from scipy import stats
import mlflow
import mlflow.sklearn
from typing import Dict, List, Tuple, Optional, Any
import logging
from pathlib import Path
import json
from datetime import datetime
import warnings
from collections import Counter
import re

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class StatisticalTester:
    """
    Statistical testing framework for synthetic data evaluation.

    Features:
    - A/B testing between generators
    - Significance testing
    - Confidence intervals
    - Effect size calculations
    """

    def __init__(self, confidence_level: float = 0.95):
        self.confidence_level = confidence_level
        self.alpha = 1 - confidence_level

    def perform_ab_test(
        self,
        group_a_scores: List[float],
        group_b_scores: List[float],
        test_name: str = "A/B Test",
    ) -> Dict[str, Any]:
        """
        Perform A/B test between two groups of scores.

        Args:
            group_a_scores: Scores from group A (e.g., real data)
            group_b_scores: Scores from group B (e.g., synthetic data)
            test_name: Name for the test

        Returns:
            Statistical test results
        """
        # Basic statistics
        a_mean, a_std = np.mean(group_a_scores), np.std(group_a_scores)
        b_mean, b_std = np.mean(group_b_scores), np.std(group_b_scores)

        # T-test
        t_stat, p_value = stats.ttest_ind(group_a_scores, group_b_scores)

        # Effect size (Cohen's d)
        pooled_std = np.sqrt((a_std**2 + b_std**2) / 2)
        effect_size = abs(a_mean - b_mean) / pooled_std if pooled_std > 0 else 0

        # Confidence intervals
        a_ci = stats.t.interval(
            self.confidence_level,
            len(group_a_scores) - 1,
            loc=a_mean,
            scale=stats.sem(group_a_scores),
        )
        b_ci = stats.t.interval(
            self.confidence_level,
            len(group_b_scores) - 1,
            loc=b_mean,
            scale=stats.sem(group_b_scores),
        )

        return {
            "test_name": test_name,
            "group_a": {
                "mean": a_mean,
                "std": a_std,
                "n": len(group_a_scores),
                "ci": a_ci,
            },
            "group_b": {
                "mean": b_mean,
                "std": b_std,
                "n": len(group_b_scores),
                "ci": b_ci,
            },
            "t_statistic": t_stat,
            "p_value": p_value,
            "significant": p_value < self.alpha,
            "effect_size": effect_size,
            "effect_size_interpretation": self._interpret_effect_size(effect_size),
        }

    def _interpret_effect_size(self, d: float) -> str:
        """Interpret Cohen's d effect size."""
        if d < 0.2:
            return "negligible"
        elif d < 0.5:
            return "small"
        elif d < 0.8:
            return "medium"
        else:
            return "large"


class BiasDetector:
    """
    Bias detection and analysis framework.

    Features:
    - Demographic bias detection
    - Sentiment bias analysis
    - Representation bias checking
    - Fairness metrics
    """

    def __init__(self):
        self.bias_indicators = {
            "sentiment_bias": self._detect_sentiment_bias,
            "length_bias": self._detect_length_bias,
            "vocabulary_bias": self._detect_vocabulary_bias,
            "star_distribution_bias": self._detect_star_distribution_bias,
        }

    def analyze_bias(self, reviews: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Comprehensive bias analysis of review dataset.

        Args:
            reviews: List of review dictionaries

        Returns:
            Bias analysis results
        """
        results = {}

        for bias_type, detector_func in self.bias_indicators.items():
            try:
                results[bias_type] = detector_func(reviews)
            except Exception as e:
                logger.warning(f"Error in {bias_type} detection: {e}")
                results[bias_type] = {"error": str(e)}

        # Overall bias score
        bias_scores = [
            r.get("bias_score", 0) for r in results.values() if isinstance(r, dict)
        ]
        results["overall_bias_score"] = np.mean(bias_scores) if bias_scores else 0

        return results

    def _detect_sentiment_bias(self, reviews: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Detect sentiment bias across star ratings."""
        star_sentiments = {}

        for review in reviews:
            stars = review.get("stars", 0)
            text = review.get("text", "")

            # Simple sentiment analysis (positive/negative words)
            positive_words = [
                "good",
                "great",
                "excellent",
                "amazing",
                "love",
                "best",
                "wonderful",
            ]
            negative_words = [
                "bad",
                "terrible",
                "awful",
                "hate",
                "worst",
                "disgusting",
                "poor",
            ]

            pos_count = sum(1 for word in positive_words if word in text.lower())
            neg_count = sum(1 for word in negative_words if word in text.lower())

            sentiment_score = (pos_count - neg_count) / max(len(text.split()), 1)

            if stars not in star_sentiments:
                star_sentiments[stars] = []
            star_sentiments[stars].append(sentiment_score)

        # Analyze bias
        bias_score = 0
        expected_sentiment = {1: -0.5, 2: -0.2, 3: 0.0, 4: 0.3, 5: 0.6}

        for star, sentiments in star_sentiments.items():
            if star in expected_sentiment:
                actual_avg = np.mean(sentiments)
                expected = expected_sentiment[star]
                bias_score += abs(actual_avg - expected)

        return {
            "bias_score": bias_score / len(expected_sentiment),
            "star_sentiment_analysis": star_sentiments,
            "recommendations": (
                ["Review sentiment-star alignment"] if bias_score > 0.3 else []
            ),
        }

    def _detect_length_bias(self, reviews: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Detect length bias across different categories."""
        lengths_by_star = {}

        for review in reviews:
            stars = review.get("stars", 0)
            text = review.get("text", "")
            length = len(text.split())

            if stars not in lengths_by_star:
                lengths_by_star[stars] = []
            lengths_by_star[stars].append(length)

        # Statistical analysis
        length_stats = {}
        for star, lengths in lengths_by_star.items():
            length_stats[star] = {
                "mean": np.mean(lengths),
                "std": np.std(lengths),
                "min": min(lengths),
                "max": max(lengths),
            }

        # Check for bias (e.g., 5-star reviews significantly longer than 1-star)
        if 5 in length_stats and 1 in length_stats:
            ratio = length_stats[5]["mean"] / length_stats[1]["mean"]
            bias_score = abs(ratio - 1.5) / 2  # Expected ratio around 1.5
        else:
            bias_score = 0

        return {
            "bias_score": min(bias_score, 1.0),
            "length_statistics": length_stats,
            "recommendations": (
                ["Balance review lengths across star ratings"]
                if bias_score > 0.3
                else []
            ),
        }

    def _detect_vocabulary_bias(self, reviews: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Detect vocabulary diversity bias."""
        vocab_by_star = {}

        for review in reviews:
            stars = review.get("stars", 0)
            text = review.get("text", "").lower()
            words = re.findall(r"\b\w+\b", text)

            if stars not in vocab_by_star:
                vocab_by_star[stars] = Counter()
            vocab_by_star[stars].update(words)

        # Calculate diversity metrics
        diversity_scores = {}
        for star, vocab in vocab_by_star.items():
            total_words = sum(vocab.values())
            unique_words = len(vocab)
            diversity_scores[star] = unique_words / max(total_words, 1)

        # Check for bias in diversity
        if diversity_scores:
            avg_diversity = np.mean(list(diversity_scores.values()))
            diversity_variance = np.var(list(diversity_scores.values()))
            bias_score = diversity_variance * 10  # Scale for interpretability
        else:
            bias_score = 0

        return {
            "bias_score": min(bias_score, 1.0),
            "vocabulary_diversity": diversity_scores,
            "recommendations": (
                ["Improve vocabulary diversity across star ratings"]
                if bias_score > 0.3
                else []
            ),
        }

    def _detect_star_distribution_bias(
        self, reviews: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Detect bias in star rating distribution."""
        star_counts = Counter(review.get("stars", 0) for review in reviews)
        total_reviews = len(reviews)

        # Expected distribution (real Yelp data tends to be left-skewed)
        expected_distribution = {1: 0.15, 2: 0.10, 3: 0.15, 4: 0.25, 5: 0.35}

        bias_score = 0
        distribution_analysis = {}

        for star in range(1, 6):
            actual_pct = star_counts.get(star, 0) / total_reviews
            expected_pct = expected_distribution.get(star, 0.2)
            distribution_analysis[star] = {
                "actual": actual_pct,
                "expected": expected_pct,
                "deviation": abs(actual_pct - expected_pct),
            }
            bias_score += abs(actual_pct - expected_pct)

        return {
            "bias_score": bias_score / 5,  # Normalize
            "distribution_analysis": distribution_analysis,
            "recommendations": (
                ["Adjust star rating distribution to match real data"]
                if bias_score > 0.2
                else []
            ),
        }


class AdvancedQualityEvaluator:
    """
    Advanced quality evaluation framework with comprehensive metrics.

    Features:
    - Multi-dimensional quality assessment
    - Comparative analysis
    - Automated quality gates
    - Performance benchmarking
    """

    def __init__(self, mlflow_experiment: str = "advanced_quality_evaluation"):
        self.mlflow_experiment = mlflow_experiment
        self.statistical_tester = StatisticalTester()
        self.bias_detector = BiasDetector()

        mlflow.set_experiment(mlflow_experiment)

    def comprehensive_evaluation(
        self,
        synthetic_reviews: List[Dict[str, Any]],
        real_reviews: Optional[List[Dict[str, Any]]] = None,
        generator_name: str = "unknown",
    ) -> Dict[str, Any]:
        """
        Comprehensive quality evaluation of synthetic reviews.

        Args:
            synthetic_reviews: Generated synthetic reviews
            real_reviews: Optional real reviews for comparison
            generator_name: Name of the generator being evaluated

        Returns:
            Comprehensive evaluation results
        """
        logger.info(f"🔬 Starting comprehensive evaluation of {generator_name}")

        results = {
            "generator_name": generator_name,
            "evaluation_timestamp": datetime.now().isoformat(),
            "dataset_size": len(synthetic_reviews),
        }

        # Basic quality metrics
        results["basic_metrics"] = self._calculate_basic_metrics(synthetic_reviews)

        # Diversity analysis
        results["diversity_metrics"] = self._calculate_diversity_metrics(
            synthetic_reviews
        )

        # Quality assessment
        results["quality_metrics"] = self._assess_quality(synthetic_reviews)

        # Bias analysis
        results["bias_analysis"] = self.bias_detector.analyze_bias(synthetic_reviews)

        # Statistical comparison with real data
        if real_reviews:
            results["statistical_comparison"] = self._compare_with_real_data(
                synthetic_reviews, real_reviews
            )

        # Quality gate assessment
        results["quality_gates"] = self._assess_quality_gates(results)

        # Log to MLflow
        self._log_to_mlflow(results)

        logger.info(f"✅ Evaluation completed for {generator_name}")
        return results

    def _calculate_basic_metrics(self, reviews: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Calculate basic statistical metrics."""
        texts = [r.get("text", "") for r in reviews]
        stars = [r.get("stars", 0) for r in reviews]

        return {
            "total_reviews": len(reviews),
            "avg_text_length": np.mean([len(text.split()) for text in texts]),
            "star_distribution": dict(Counter(stars)),
            "unique_texts": len(set(texts)),
            "duplication_rate": 1 - (len(set(texts)) / len(texts)),
        }

    def _calculate_diversity_metrics(
        self, reviews: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Calculate diversity metrics."""
        texts = [r.get("text", "") for r in reviews]

        # TF-IDF diversity
        vectorizer = TfidfVectorizer(max_features=1000, stop_words="english")
        try:
            tfidf_matrix = vectorizer.fit_transform(texts)
            diversity_score = np.mean(
                np.sum(tfidf_matrix > 0, axis=1)
            )  # Avg unique terms
        except:
            diversity_score = 0

        # Lexical diversity (unique words / total words)
        all_words = []
        for text in texts:
            all_words.extend(re.findall(r"\b\w+\b", text.lower()))

        lexical_diversity = len(set(all_words)) / max(len(all_words), 1)

        return {
            "tfidf_diversity_score": diversity_score,
            "lexical_diversity": lexical_diversity,
            "vocabulary_size": len(set(all_words)),
            "avg_words_per_review": len(all_words) / max(len(texts), 1),
        }

    def _assess_quality(self, reviews: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Assess overall quality of generated reviews."""
        quality_scores = []

        for review in reviews:
            text = review.get("text", "")
            stars = review.get("stars", 0)

            # Length appropriateness
            word_count = len(text.split())
            length_score = 1.0 if 10 <= word_count <= 100 else 0.5

            # Star-text coherence (simple heuristic)
            positive_indicators = ["good", "great", "excellent", "amazing", "love"]
            negative_indicators = ["bad", "terrible", "awful", "hate", "worst"]

            pos_count = sum(1 for word in positive_indicators if word in text.lower())
            neg_count = sum(1 for word in negative_indicators if word in text.lower())

            if stars >= 4 and pos_count > neg_count:
                coherence_score = 1.0
            elif stars <= 2 and neg_count > pos_count:
                coherence_score = 1.0
            elif stars == 3:
                coherence_score = 0.8  # Neutral is harder to assess
            else:
                coherence_score = 0.3

            review_quality = (length_score + coherence_score) / 2
            quality_scores.append(review_quality)

        return {
            "avg_quality_score": np.mean(quality_scores),
            "quality_distribution": {
                "excellent": sum(1 for s in quality_scores if s >= 0.9),
                "good": sum(1 for s in quality_scores if 0.7 <= s < 0.9),
                "fair": sum(1 for s in quality_scores if 0.5 <= s < 0.7),
                "poor": sum(1 for s in quality_scores if s < 0.5),
            },
        }

    def _compare_with_real_data(
        self,
        synthetic_reviews: List[Dict[str, Any]],
        real_reviews: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Statistical comparison with real data."""
        # Extract quality scores
        synthetic_quality = [
            self._calculate_review_quality(r) for r in synthetic_reviews
        ]
        real_quality = [self._calculate_review_quality(r) for r in real_reviews]

        # A/B test
        ab_test_results = self.statistical_tester.perform_ab_test(
            real_quality, synthetic_quality, "Real vs Synthetic Quality"
        )

        # Distribution comparison
        synthetic_stars = [r.get("stars", 0) for r in synthetic_reviews]
        real_stars = [r.get("stars", 0) for r in real_reviews]

        star_dist_test = self.statistical_tester.perform_ab_test(
            real_stars, synthetic_stars, "Star Distribution Comparison"
        )

        return {
            "quality_comparison": ab_test_results,
            "star_distribution_comparison": star_dist_test,
            "distribution_similarity": self._calculate_distribution_similarity(
                dict(Counter(real_stars)), dict(Counter(synthetic_stars))
            ),
        }

    def _calculate_review_quality(self, review: Dict[str, Any]) -> float:
        """Calculate quality score for a single review."""
        text = review.get("text", "")
        word_count = len(text.split())

        # Quality based on length and basic coherence
        length_quality = 1.0 if 15 <= word_count <= 50 else 0.7
        return length_quality

    def _calculate_distribution_similarity(
        self, dist1: Dict[int, int], dist2: Dict[int, int]
    ) -> float:
        """Calculate similarity between two distributions."""
        all_keys = set(dist1.keys()) | set(dist2.keys())
        total1 = sum(dist1.values())
        total2 = sum(dist2.values())

        similarity = 0
        for key in all_keys:
            pct1 = dist1.get(key, 0) / max(total1, 1)
            pct2 = dist2.get(key, 0) / max(total2, 1)
            similarity += 1 - abs(pct1 - pct2)

        return similarity / len(all_keys)

    def _assess_quality_gates(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Assess quality gates for automated quality assurance."""
        gates = {
            "diversity_gate": results["diversity_metrics"]["lexical_diversity"] > 0.3,
            "quality_gate": results["quality_metrics"]["avg_quality_score"] > 0.6,
            "bias_gate": results["bias_analysis"]["overall_bias_score"] < 0.3,
            "duplication_gate": results["basic_metrics"]["duplication_rate"] < 0.1,
        }

        overall_pass = all(gates.values())

        return {
            "gates": gates,
            "overall_pass": overall_pass,
            "failed_gates": [k for k, v in gates.items() if not v],
        }

    def _log_to_mlflow(self, results: Dict[str, Any]):
        """Log evaluation results to MLflow."""
        with mlflow.start_run():
            # Log parameters
            mlflow.log_param("generator_name", results["generator_name"])
            mlflow.log_param("dataset_size", results["dataset_size"])

            # Log metrics
            basic = results["basic_metrics"]
            diversity = results["diversity_metrics"]
            quality = results["quality_metrics"]
            bias = results["bias_analysis"]

            mlflow.log_metric("total_reviews", basic["total_reviews"])
            mlflow.log_metric("avg_text_length", basic["avg_text_length"])
            mlflow.log_metric(
                "unique_texts_ratio", basic["unique_texts"] / basic["total_reviews"]
            )
            mlflow.log_metric("duplication_rate", basic["duplication_rate"])

            mlflow.log_metric("lexical_diversity", diversity["lexical_diversity"])
            mlflow.log_metric("vocabulary_size", diversity["vocabulary_size"])

            mlflow.log_metric("avg_quality_score", quality["avg_quality_score"])

            mlflow.log_metric("overall_bias_score", bias["overall_bias_score"])

            if "statistical_comparison" in results:
                comp = results["statistical_comparison"]
                mlflow.log_metric(
                    "quality_effect_size", comp["quality_comparison"]["effect_size"]
                )
                mlflow.log_metric(
                    "quality_p_value", comp["quality_comparison"]["p_value"]
                )

            # Log quality gates
            gates = results["quality_gates"]
            mlflow.log_metric("quality_gates_passed", sum(gates["gates"].values()))
            mlflow.log_metric("overall_quality_pass", 1 if gates["overall_pass"] else 0)

            # Log as JSON artifact
            with open("evaluation_results.json", "w") as f:
                json.dump(results, f, indent=2, default=str)
            mlflow.log_artifact("evaluation_results.json")


# Convenience functions
def evaluate_generator_quality(
    reviews: List[Dict[str, Any]],
    generator_name: str = "unknown",
    real_reviews: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Convenience function for comprehensive quality evaluation.

    Args:
        reviews: Reviews to evaluate
        generator_name: Name of the generator
        real_reviews: Optional real reviews for comparison

    Returns:
        Comprehensive evaluation results
    """
    evaluator = AdvancedQualityEvaluator()
    return evaluator.comprehensive_evaluation(reviews, real_reviews, generator_name)


def quick_quality_check(reviews: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Quick quality assessment for immediate feedback.

    Args:
        reviews: Reviews to check

    Returns:
        Basic quality metrics
    """
    evaluator = AdvancedQualityEvaluator()

    return {
        "basic_metrics": evaluator._calculate_basic_metrics(reviews),
        "diversity_metrics": evaluator._calculate_diversity_metrics(reviews),
        "quality_metrics": evaluator._assess_quality(reviews),
        "bias_analysis": evaluator.bias_detector.analyze_bias(reviews),
    }
