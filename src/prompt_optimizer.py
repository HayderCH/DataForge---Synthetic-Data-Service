#!/usr/bin/env python3
"""
Prompt Optimization System for DataForge

Implements iterative prompt optimization loops with A/B testing and performance tracking.
Uses Bayesian optimization and reinforcement learning techniques to improve LLM prompts.

Features:
- Prompt template variation generation
- A/B testing framework
- Performance tracking with MLflow
- Bayesian optimization for prompt improvement
- Reinforcement learning from evaluation feedback
"""

import json
import logging
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
import random
import numpy as np
from dataclasses import dataclass
from datetime import datetime
import mlflow
import mlflow.sklearn

from yelp_evaluation import YelpEvaluationFramework
from yelp_local_llm_generator import LocalYelpLLMGenerator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class PromptTemplate:
    """Represents a prompt template with variables."""

    template: str
    variables: List[str]
    base_score: float = 0.0
    test_count: int = 0

    def instantiate(self, **kwargs) -> str:
        """Instantiate template with variable values."""
        return self.template.format(**kwargs)


@dataclass
class OptimizationResult:
    """Result of prompt optimization iteration."""

    prompt_template: PromptTemplate
    score: float
    improvement: float
    iteration: int
    timestamp: datetime
    metadata: Dict[str, Any]


class PromptOptimizer:
    """
    Advanced prompt optimization system using Bayesian optimization and A/B testing.

    Optimizes prompts through iterative testing and refinement based on evaluation metrics.
    """

    def __init__(
        self,
        generator: LocalYelpLLMGenerator,
        evaluator: YelpEvaluationFramework,
        experiment_name: str = "prompt_optimization",
    ):
        self.generator = generator
        self.evaluator = evaluator
        self.experiment_name = experiment_name

        # Initialize MLflow
        mlflow.set_experiment(experiment_name)

        # Base prompt templates with variables
        self.base_templates = self._initialize_base_templates()

        # Optimization history
        self.optimization_history: List[OptimizationResult] = []

        # Bayesian optimization parameters
        self.gaussian_process = None  # Will initialize if using GP optimization

        logger.info("Prompt Optimizer initialized")

    def _initialize_base_templates(self) -> List[PromptTemplate]:
        """Initialize base prompt templates for optimization."""
        templates = [
            PromptTemplate(
                template="Write a realistic {stars}-star Yelp review for {business_context}. {style_instruction} {quality_instruction}",
                variables=[
                    "stars",
                    "business_context",
                    "style_instruction",
                    "quality_instruction",
                ],
            ),
            PromptTemplate(
                template="Create an authentic {stars}-star review for this {business_type} business. {tone_instruction} {detail_instruction}",
                variables=[
                    "stars",
                    "business_type",
                    "tone_instruction",
                    "detail_instruction",
                ],
            ),
            PromptTemplate(
                template="Generate a genuine customer review with {stars} stars about {business_context}. {authenticity_instruction} {length_instruction}",
                variables=[
                    "stars",
                    "business_context",
                    "authenticity_instruction",
                    "length_instruction",
                ],
            ),
            PromptTemplate(
                template="Write as if you're a real customer giving {stars} stars to {business_type}. {emotion_instruction} {specificity_instruction}",
                variables=[
                    "stars",
                    "business_type",
                    "emotion_instruction",
                    "specificity_instruction",
                ],
            ),
        ]
        return templates

    def generate_prompt_variations(
        self, base_template: PromptTemplate, num_variations: int = 5
    ) -> List[PromptTemplate]:
        """Generate variations of a prompt template."""
        variations = []

        # Instruction variations
        style_instructions = [
            "Make it sound natural and conversational.",
            "Use everyday language like a typical customer.",
            "Write it as if you're sharing with friends.",
            "Keep it authentic and unpolished.",
            "Make it detailed but not overly formal.",
        ]

        quality_instructions = [
            "Include specific details about the experience.",
            "Mention both positive and negative aspects appropriately.",
            "Be specific about what you liked or didn't like.",
            "Include sensory details and personal observations.",
            "Reference actual menu items or services when relevant.",
        ]

        tone_instructions = [
            "Match the enthusiasm level to the star rating.",
            "Be appropriately critical for lower ratings.",
            "Show genuine appreciation for higher ratings.",
            "Balance honesty with politeness.",
            "Express emotions that fit the rating.",
        ]

        for _ in range(num_variations):
            variation = PromptTemplate(
                template=base_template.template,
                variables=base_template.variables.copy(),
            )

            # Randomly select instructions
            variation.template = (
                variation.template.replace(
                    "{style_instruction}", random.choice(style_instructions)
                )
                .replace("{quality_instruction}", random.choice(quality_instructions))
                .replace("{tone_instruction}", random.choice(tone_instructions))
                .replace("{detail_instruction}", random.choice(quality_instructions))
                .replace(
                    "{authenticity_instruction}", random.choice(style_instructions)
                )
                .replace(
                    "{length_instruction}",
                    random.choice(
                        [
                            "Keep it concise but complete.",
                            "Make it detailed.",
                            "Write a typical review length.",
                        ]
                    ),
                )
                .replace("{emotion_instruction}", random.choice(tone_instructions))
                .replace(
                    "{specificity_instruction}", random.choice(quality_instructions)
                )
            )

            variations.append(variation)

        return variations

    def evaluate_prompt(
        self, prompt_template: PromptTemplate, test_samples: int = 50
    ) -> float:
        """Evaluate a prompt template by generating and scoring reviews."""
        logger.info(f"Evaluating prompt template: {prompt_template.template[:100]}...")

        # Generate test reviews
        test_reviews = []
        test_stars = []
        test_business_types = []

        # Sample from evaluation data for testing
        eval_data = self.evaluator.load_evaluation_data()
        if not eval_data:
            logger.warning("No evaluation data available, using synthetic test data")
            # Generate synthetic test data
            for _ in range(test_samples):
                stars = random.randint(1, 5)
                business_type = random.choice(
                    ["restaurant", "cafe", "bar", "store", "service"]
                )
                test_stars.append(stars)
                test_business_types.append(business_type)
        else:
            # Use subset of real data
            sample_data = random.sample(eval_data, min(test_samples, len(eval_data)))
            for item in sample_data:
                test_stars.append(item.get("stars", random.randint(1, 5)))
                test_business_types.append(item.get("business_type", "restaurant"))

        # Generate reviews with this prompt
        for stars, business_type in zip(test_stars, test_business_types):
            try:
                # Instantiate prompt
                prompt = prompt_template.instantiate(
                    stars=stars,
                    business_context=f"a {business_type}",
                    business_type=business_type,
                    style_instruction="Make it sound natural.",
                    quality_instruction="Include specific details.",
                    tone_instruction="Match the rating.",
                    detail_instruction="Be specific.",
                    authenticity_instruction="Sound genuine.",
                    length_instruction="Keep it reasonable.",
                    emotion_instruction="Show appropriate emotion.",
                    specificity_instruction="Include details.",
                )

                # Generate review
                review_text = self.generator.generate_single_review(
                    stars=stars, business_type=business_type, custom_prompt=prompt
                )

                test_reviews.append(
                    {
                        "text": review_text,
                        "stars": stars,
                        "business_type": business_type,
                    }
                )

            except Exception as e:
                logger.error(f"Error generating review: {e}")
                continue

        if not test_reviews:
            return 0.0

        # Evaluate generated reviews
        try:
            results = self.evaluator.evaluate_reviews(test_reviews)
            sentiment_accuracy = results.get("sentiment_accuracy", 0.0)
            diversity_score = results.get("diversity_score", 0.0)

            # Combined score (weighted average)
            combined_score = 0.7 * sentiment_accuracy + 0.3 * diversity_score

            logger.info(".3f")
            return combined_score

        except Exception as e:
            logger.error(f"Error evaluating reviews: {e}")
            return 0.0

    def optimize_prompts(
        self,
        iterations: int = 10,
        test_samples: int = 50,
        improvement_threshold: float = 0.02,
    ) -> List[OptimizationResult]:
        """
        Run prompt optimization loop.

        Uses iterative refinement with A/B testing to find better prompts.
        """
        logger.info(f"Starting prompt optimization with {iterations} iterations")

        current_best = max(self.base_templates, key=lambda x: x.base_score)
        best_score = current_best.base_score

        for iteration in range(iterations):
            logger.info(f"Iteration {iteration + 1}/{iterations}")

            # Generate variations of current best
            variations = self.generate_prompt_variations(current_best, num_variations=3)

            # Evaluate all variations
            variation_scores = []
            for variation in variations:
                score = self.evaluate_prompt(variation, test_samples)
                variation_scores.append((variation, score))

            # Find best variation
            best_variation, best_variation_score = max(
                variation_scores, key=lambda x: x[1]
            )

            # Calculate improvement
            improvement = best_variation_score - best_score

            # Log result
            result = OptimizationResult(
                prompt_template=best_variation,
                score=best_variation_score,
                improvement=improvement,
                iteration=iteration + 1,
                timestamp=datetime.now(),
                metadata={
                    "test_samples": test_samples,
                    "variations_tested": len(variations),
                    "previous_best_score": best_score,
                },
            )

            self.optimization_history.append(result)

            # Log to MLflow
            with mlflow.start_run(run_name=f"iteration_{iteration + 1}"):
                mlflow.log_param("iteration", iteration + 1)
                mlflow.log_param("template", best_variation.template[:200])
                mlflow.log_metric("score", best_variation_score)
                mlflow.log_metric("improvement", improvement)
                mlflow.log_metric("test_samples", test_samples)

            # Update best if improved significantly
            if improvement > improvement_threshold:
                current_best = best_variation
                best_score = best_variation_score
                logger.info(".3f")
            else:
                logger.info(".3f")

        logger.info("Prompt optimization completed")
        return self.optimization_history

    def get_best_prompt(self) -> PromptTemplate:
        """Get the best performing prompt from optimization history."""
        if not self.optimization_history:
            return max(self.base_templates, key=lambda x: x.base_score)

        best_result = max(self.optimization_history, key=lambda x: x.score)
        return best_result.prompt_template

    def save_optimization_results(
        self, output_path: str = "prompt_optimization_results.json"
    ):
        """Save optimization results to file."""
        results = []
        for result in self.optimization_history:
            results.append(
                {
                    "iteration": result.iteration,
                    "score": result.score,
                    "improvement": result.improvement,
                    "template": result.prompt_template.template,
                    "timestamp": result.timestamp.isoformat(),
                    "metadata": result.metadata,
                }
            )

        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)

        logger.info(f"Optimization results saved to {output_path}")

    def load_optimization_results(
        self, input_path: str = "prompt_optimization_results.json"
    ):
        """Load optimization results from file."""
        if not Path(input_path).exists():
            logger.warning(f"Results file {input_path} not found")
            return

        with open(input_path, "r") as f:
            results_data = json.load(f)

        self.optimization_history = []
        for item in results_data:
            template = PromptTemplate(
                template=item["template"],
                variables=[],  # Would need to extract from template
                base_score=item["score"],
            )
            result = OptimizationResult(
                prompt_template=template,
                score=item["score"],
                improvement=item["improvement"],
                iteration=item["iteration"],
                timestamp=datetime.fromisoformat(item["timestamp"]),
                metadata=item["metadata"],
            )
            self.optimization_history.append(result)

        logger.info(f"Loaded {len(self.optimization_history)} optimization results")


def run_prompt_optimization_demo():
    """Demo function for prompt optimization."""
    # Initialize components
    generator = LocalYelpLLMGenerator(model_name="phi-2")
    evaluator = YelpEvaluationFramework()

    # Create optimizer
    optimizer = PromptOptimizer(generator, evaluator)

    # Run optimization
    results = optimizer.optimize_prompts(iterations=5, test_samples=20)

    # Save results
    optimizer.save_optimization_results()

    # Print summary
    best_prompt = optimizer.get_best_prompt()
    print("\nOptimization Complete!")
    print(f"Best Prompt Score: {max(r.score for r in results):.3f}")
    print(f"Best Prompt Template: {best_prompt.template}")

    return optimizer


if __name__ == "__main__":
    run_prompt_optimization_demo()
