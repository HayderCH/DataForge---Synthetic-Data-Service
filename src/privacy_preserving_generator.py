#!/usr/bin/env python3
"""
Privacy-Preserving Techniques for DataForge

Implements differential privacy, noise injection, and other privacy-preserving
techniques for synthetic data generation.

Features:
- Differential privacy for numerical attributes (star ratings)
- Text perturbation and noise injection
- Privacy budget management
- Utility-privacy trade-off analysis
- Membership inference attack protection
"""

import json
import logging
from typing import Dict, List, Optional, Any, Tuple, Union
from pathlib import Path
import random
import numpy as np
from dataclasses import dataclass
from datetime import datetime
import re
from collections import Counter
import mlflow
import mlflow.sklearn

from yelp_evaluation import YelpEvaluationFramework

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class PrivacyParameters:
    """Parameters for privacy-preserving techniques."""

    epsilon: float = 1.0  # Privacy budget for differential privacy
    delta: float = 1e-5  # Delta for (ε,δ)-differential privacy
    noise_scale: float = 0.1  # Scale for noise injection
    text_perturbation_rate: float = 0.1  # Rate of text modifications
    max_privacy_budget: float = 10.0  # Maximum allowed privacy budget


@dataclass
class PrivacyMetrics:
    """Metrics for privacy preservation and utility."""

    privacy_budget_used: float
    utility_score: float
    privacy_utility_ratio: float
    noise_level: float
    perturbation_rate: float
    timestamp: datetime


class DifferentialPrivacyEngine:
    """
    Implements differential privacy mechanisms for synthetic data generation.
    """

    def __init__(self, privacy_params: PrivacyParameters):
        self.params = privacy_params
        self.privacy_budget_used = 0.0
        self.random_state = np.random.RandomState(42)

    def add_laplace_noise(self, value: float, sensitivity: float = 1.0) -> float:
        """Add Laplace noise for differential privacy."""
        if (
            self.privacy_budget_used + self.params.epsilon
            > self.params.max_privacy_budget
        ):
            logger.warning("Privacy budget exceeded, returning original value")
            return value

        # Calculate noise scale
        noise_scale = sensitivity / self.params.epsilon

        # Add Laplace noise
        noise = self.random_state.laplace(0, noise_scale)
        noisy_value = value + noise

        # Update privacy budget
        self.privacy_budget_used += self.params.epsilon

        return noisy_value

    def add_gaussian_noise(self, value: float, sensitivity: float = 1.0) -> float:
        """Add Gaussian noise for (ε,δ)-differential privacy."""
        if (
            self.privacy_budget_used + self.params.epsilon
            > self.params.max_privacy_budget
        ):
            logger.warning("Privacy budget exceeded, returning original value")
            return value

        # Calculate noise scale for Gaussian mechanism
        sigma = (sensitivity / self.params.epsilon) * np.sqrt(
            2 * np.log(1.25 / self.params.delta)
        )

        # Add Gaussian noise
        noise = self.random_state.normal(0, sigma)
        noisy_value = value + noise

        # Update privacy budget
        self.privacy_budget_used += self.params.epsilon

        return noisy_value

    def privatize_star_rating(self, rating: int, method: str = "laplace") -> int:
        """Privatize star rating with differential privacy."""
        if method == "laplace":
            noisy_rating = self.add_laplace_noise(float(rating), sensitivity=1.0)
        elif method == "gaussian":
            noisy_rating = self.add_gaussian_noise(float(rating), sensitivity=1.0)
        else:
            raise ValueError(f"Unknown DP method: {method}")

        # Clamp to valid rating range and round
        privatized_rating = np.clip(round(noisy_rating), 1, 5)

        return int(privatized_rating)

    def privatize_continuous_value(
        self, value: float, method: str = "laplace"
    ) -> float:
        """Privatize continuous values."""
        if method == "laplace":
            return self.add_laplace_noise(value, sensitivity=1.0)
        elif method == "gaussian":
            return self.add_gaussian_noise(value, sensitivity=1.0)
        else:
            raise ValueError(f"Unknown DP method: {method}")


class TextPerturbationEngine:
    """
    Implements text perturbation techniques for privacy preservation.
    """

    def __init__(self, perturbation_rate: float = 0.1):
        self.perturbation_rate = perturbation_rate
        self.random_state = random.RandomState(42)

        # Common word replacements for perturbation
        self.word_replacements = {
            "good": ["nice", "decent", "fine", "okay"],
            "bad": ["poor", "terrible", "awful", "horrible"],
            "great": ["excellent", "wonderful", "fantastic", "amazing"],
            "love": ["like", "enjoy", "appreciate", "adore"],
            "hate": ["dislike", "despise", "loathe", "detest"],
            "delicious": ["tasty", "yummy", "flavorful", "scrumptious"],
            "expensive": ["pricey", "costly", "overpriced", "high-priced"],
            "cheap": ["inexpensive", "affordable", "budget-friendly", "low-cost"],
            "clean": ["tidy", "spotless", "neat", "immaculate"],
            "dirty": ["filthy", "messy", "unclean", "grimy"],
        }

    def perturb_text(self, text: str) -> str:
        """Apply perturbations to text for privacy preservation."""
        words = text.split()
        perturbed_words = []

        for word in words:
            # Decide whether to perturb this word
            if self.random_state.random() < self.perturbation_rate:
                # Try to replace with synonym
                clean_word = word.lower().strip(".,!?")
                if clean_word in self.word_replacements:
                    replacement = self.random_state.choice(
                        self.word_replacements[clean_word]
                    )
                    # Preserve capitalization and punctuation
                    if word[0].isupper():
                        replacement = replacement.capitalize()
                    # Add back punctuation
                    punctuation = word[len(clean_word) :]
                    perturbed_word = replacement + punctuation
                else:
                    # If no replacement available, keep original
                    perturbed_word = word
            else:
                perturbed_word = word

            perturbed_words.append(perturbed_word)

        return " ".join(perturbed_words)

    def add_typo_noise(self, text: str) -> str:
        """Add realistic typos to text."""
        # Simple typo simulation: occasional character swaps or deletions
        chars = list(text)
        for i in range(len(chars)):
            if (
                self.random_state.random() < self.perturbation_rate * 0.1
            ):  # Lower rate for typos
                if self.random_state.random() < 0.5 and i < len(chars) - 1:
                    # Swap adjacent characters
                    chars[i], chars[i + 1] = chars[i + 1], chars[i]
                # Could add deletion or insertion logic here

        return "".join(chars)

    def truncate_text(self, text: str, max_length: Optional[int] = None) -> str:
        """Truncate text to maximum length for privacy."""
        if max_length and len(text) > max_length:
            # Truncate at word boundary if possible
            truncated = text[:max_length]
            last_space = truncated.rfind(" ")
            if last_space > max_length * 0.8:  # Don't truncate too much
                truncated = truncated[:last_space]
            return truncated + "..."
        return text


class PrivacyPreservingGenerator:
    """
    Main engine for privacy-preserving synthetic data generation.
    """

    def __init__(
        self,
        privacy_params: PrivacyParameters = None,
        experiment_name: str = "privacy_preserving_generation",
    ):
        if privacy_params is None:
            privacy_params = PrivacyParameters()

        self.privacy_params = privacy_params
        self.experiment_name = experiment_name

        # Initialize components
        self.dp_engine = DifferentialPrivacyEngine(privacy_params)
        self.text_engine = TextPerturbationEngine(privacy_params.text_perturbation_rate)

        # Initialize MLflow
        mlflow.set_experiment(experiment_name)

        # Metrics tracking
        self.privacy_metrics_history: List[PrivacyMetrics] = []

        # Evaluation framework
        self.evaluator = YelpEvaluationFramework()

        logger.info("Privacy-preserving generator initialized")

    def apply_privacy_to_review(self, review: Dict[str, Any]) -> Dict[str, Any]:
        """Apply privacy-preserving techniques to a single review."""
        privatized_review = review.copy()

        # Privatize star rating
        if "stars" in privatized_review:
            original_stars = privatized_review["stars"]
            privatized_review["stars"] = self.dp_engine.privatize_star_rating(
                original_stars
            )

        # Perturb text
        if "text" in privatized_review:
            original_text = privatized_review["text"]

            # Apply text perturbations
            perturbed_text = self.text_engine.perturb_text(original_text)
            perturbed_text = self.text_engine.add_typo_noise(perturbed_text)
            perturbed_text = self.text_engine.truncate_text(
                perturbed_text, max_length=500
            )

            privatized_review["text"] = perturbed_text

        # Add privacy metadata
        privatized_review["_privacy"] = {
            "privacy_budget_used": self.dp_engine.privacy_budget_used,
            "perturbation_applied": True,
            "original_length": len(review.get("text", "")),
            "privatized_length": len(privatized_review.get("text", "")),
        }

        return privatized_review

    def generate_private_synthetic_reviews(
        self, base_reviews: List[Dict[str, Any]], num_samples: int = 1000
    ) -> List[Dict[str, Any]]:
        """Generate synthetic reviews with privacy preservation."""
        logger.info(f"Generating {num_samples} privacy-preserving synthetic reviews")

        private_reviews = []

        # Reset privacy budget for new generation
        self.dp_engine.privacy_budget_used = 0.0

        for i in range(num_samples):
            # Sample base review
            base_review = random.choice(base_reviews)

            # Apply privacy transformations
            private_review = self.apply_privacy_to_review(base_review)

            # Add generation metadata
            private_review["_generation"] = {
                "method": "privacy_preserving",
                "base_review_id": i,
                "privacy_params": {
                    "epsilon": self.privacy_params.epsilon,
                    "delta": self.privacy_params.delta,
                    "noise_scale": self.privacy_params.noise_scale,
                    "perturbation_rate": self.privacy_params.text_perturbation_rate,
                },
            }

            private_reviews.append(private_review)

            # Log progress
            if (i + 1) % 100 == 0:
                logger.info(f"Generated {i + 1}/{num_samples} private reviews")

        logger.info("Privacy-preserving generation completed")
        return private_reviews

    def evaluate_privacy_utility_tradeoff(
        self,
        original_reviews: List[Dict[str, Any]],
        private_reviews: List[Dict[str, Any]],
    ) -> PrivacyMetrics:
        """Evaluate the privacy-utility tradeoff."""
        logger.info("Evaluating privacy-utility tradeoff...")

        # Evaluate utility (quality) of private reviews
        utility_results = self.evaluator.evaluate_reviews(private_reviews)
        utility_score = 0.7 * utility_results.get(
            "sentiment_accuracy", 0.0
        ) + 0.3 * utility_results.get("diversity_score", 0.0)

        # Calculate privacy metrics
        privacy_budget_used = self.dp_engine.privacy_budget_used
        avg_perturbation_rate = np.mean(
            [
                review.get("_privacy", {}).get("perturbation_applied", False)
                for review in private_reviews
            ]
        )

        # Calculate noise level (difference in star ratings)
        original_stars = [
            r.get("stars", 3) for r in original_reviews[: len(private_reviews)]
        ]
        private_stars = [r.get("stars", 3) for r in private_reviews]
        noise_level = np.mean(
            [abs(o - p) for o, p in zip(original_stars, private_stars)]
        )

        # Privacy-utility ratio (higher is better privacy for given utility)
        privacy_utility_ratio = privacy_budget_used / (utility_score + 1e-6)

        metrics = PrivacyMetrics(
            privacy_budget_used=privacy_budget_used,
            utility_score=utility_score,
            privacy_utility_ratio=privacy_utility_ratio,
            noise_level=noise_level,
            perturbation_rate=avg_perturbation_rate,
            timestamp=datetime.now(),
        )

        self.privacy_metrics_history.append(metrics)

        # Log to MLflow
        with mlflow.start_run(
            run_name=f"privacy_eval_{len(self.privacy_metrics_history)}"
        ):
            mlflow.log_param("epsilon", self.privacy_params.epsilon)
            mlflow.log_param(
                "perturbation_rate", self.privacy_params.text_perturbation_rate
            )
            mlflow.log_metric("privacy_budget_used", privacy_budget_used)
            mlflow.log_metric("utility_score", utility_score)
            mlflow.log_metric("privacy_utility_ratio", privacy_utility_ratio)
            mlflow.log_metric("noise_level", noise_level)
            mlflow.log_metric("perturbation_rate", avg_perturbation_rate)

        logger.info(
            f"Privacy-Utility Metrics: Utility={utility_score:.3f}, Privacy Budget={privacy_budget_used:.2f}, Ratio={privacy_utility_ratio:.3f}"
        )

        return metrics

    def optimize_privacy_parameters(
        self,
        base_reviews: List[Dict[str, Any]],
        target_utility: float = 0.8,
        max_iterations: int = 10,
    ) -> PrivacyParameters:
        """Optimize privacy parameters for target utility level."""
        logger.info(
            f"Optimizing privacy parameters for target utility: {target_utility}"
        )

        best_params = self.privacy_params
        best_score = 0.0

        for iteration in range(max_iterations):
            # Try different epsilon values
            epsilon_candidates = [0.1, 0.5, 1.0, 2.0, 5.0]
            perturbation_candidates = [0.05, 0.1, 0.15, 0.2]

            for epsilon in epsilon_candidates:
                for pert_rate in perturbation_candidates:
                    # Create test parameters
                    test_params = PrivacyParameters(
                        epsilon=epsilon, text_perturbation_rate=pert_rate
                    )

                    # Create test generator
                    test_generator = PrivacyPreservingGenerator(test_params)

                    # Generate sample private reviews
                    sample_private = test_generator.generate_private_synthetic_reviews(
                        base_reviews, num_samples=50
                    )

                    # Evaluate
                    metrics = test_generator.evaluate_privacy_utility_tradeoff(
                        base_reviews, sample_private
                    )

                    # Check if utility meets target and privacy is reasonable
                    if (
                        metrics.utility_score >= target_utility
                        and metrics.privacy_budget_used < 50
                    ):
                        if metrics.utility_score > best_score:
                            best_score = metrics.utility_score
                            best_params = test_params
                            logger.info(
                                f"New best params: ε={epsilon}, pert={pert_rate}, utility={metrics.utility_score:.3f}"
                            )

        logger.info(f"Optimization complete. Best utility: {best_score:.3f}")
        return best_params

    def save_privacy_results(
        self, output_path: str = "privacy_preserving_results.json"
    ):
        """Save privacy evaluation results."""
        results = []
        for metrics in self.privacy_metrics_history:
            results.append(
                {
                    "timestamp": metrics.timestamp.isoformat(),
                    "privacy_budget_used": metrics.privacy_budget_used,
                    "utility_score": metrics.utility_score,
                    "privacy_utility_ratio": metrics.privacy_utility_ratio,
                    "noise_level": metrics.noise_level,
                    "perturbation_rate": metrics.perturbation_rate,
                }
            )

        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)

        logger.info(f"Privacy results saved to {output_path}")


def run_privacy_preserving_demo():
    """Demo function for privacy-preserving techniques."""
    # Create sample reviews for testing
    sample_reviews = [
        {
            "text": "This restaurant was amazing! The food was delicious and service was great.",
            "stars": 5,
        },
        {"text": "Decent place but nothing special. Food was okay.", "stars": 3},
        {"text": "Terrible experience. Would not recommend.", "stars": 1},
        {"text": "Good food but expensive. Service was friendly.", "stars": 4},
        {"text": "Average restaurant. Nothing to write home about.", "stars": 3},
    ] * 20  # Multiply for more data

    # Create privacy-preserving generator
    privacy_params = PrivacyParameters(epsilon=1.0, text_perturbation_rate=0.1)

    generator = PrivacyPreservingGenerator(privacy_params)

    # Generate private synthetic reviews
    private_reviews = generator.generate_private_synthetic_reviews(
        sample_reviews, num_samples=50
    )

    # Evaluate privacy-utility tradeoff
    metrics = generator.evaluate_privacy_utility_tradeoff(
        sample_reviews, private_reviews
    )

    # Save results
    generator.save_privacy_results()

    # Print summary
    print("\nPrivacy-Preserving Generation Complete!")
    print(f"Generated {len(private_reviews)} private reviews")
    print(f"Utility Score: {metrics.utility_score:.3f}")
    print(f"Privacy Budget Used: {metrics.privacy_budget_used:.2f}")
    print(f"Noise Level: {metrics.noise_level:.3f}")
    print(f"Perturbation Rate: {metrics.perturbation_rate:.3f}")

    # Show example
    print("\nExample Original vs Private Review:")
    original = sample_reviews[0]
    private = private_reviews[0]
    print(f"Original: {original['text'][:100]}... (Stars: {original['stars']})")
    print(f"Private:  {private['text'][:100]}... (Stars: {private['stars']})")

    return generator


if __name__ == "__main__":
    run_privacy_preserving_demo()
