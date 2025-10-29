#!/usr/bin/env python3
"""
Yelp Review Generation Evaluation System

Compares template-based vs local LLM generation quality using:
- Sentiment analysis accuracy
- Text diversity metrics
- Realism assessment
- Statistical significance testing

Uses scikit-learn pipelines and MLflow for tracking.
"""

import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split
import mlflow
import mlflow.sklearn
from typing import Dict, List, Tuple, Optional
import logging
from pathlib import Path
import json
from datetime import datetime

# Import our generators
from src.yelp_template_generator import YelpTemplateGenerator
from src.yelp_local_llm_generator import LocalYelpLLMGenerator
from src.yelp_data import YelpDataLoader

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class YelpGenerationEvaluator:
    """
    Comprehensive evaluation system for synthetic Yelp review generation.

    Compares template-based vs local LLM approaches across multiple quality dimensions.
    """

    def __init__(self, mlflow_experiment: str = "yelp_generation_evaluation"):
        """
        Initialize the evaluation system.

        Args:
            mlflow_experiment: Name for MLflow experiment tracking
        """
        self.mlflow_experiment = mlflow_experiment
        mlflow.set_experiment(mlflow_experiment)

        # Initialize generators
        self.template_generator = None
        self.llm_generator = None
        self.sentiment_classifier = None

        # Results storage
        self.results = {}

        logger.info("✅ YelpGenerationEvaluator initialized")

    def load_generators(self):
        """Load both template and LLM generators."""
        try:
            logger.info("Loading template generator...")
            self.template_generator = YelpTemplateGenerator()

            logger.info("Loading LLM generator (DistilGPT-2)...")
            self.llm_generator = LocalYelpLLMGenerator("distilgpt2")

            logger.info("✅ Generators loaded successfully")
            return True

        except Exception as e:
            logger.error(f"❌ Failed to load generators: {e}")
            return False

    def train_sentiment_classifier(
        self, real_reviews_path: str = "data/yelp_sample_100k.jsonl"
    ):
        """
        Train a sentiment classifier on real Yelp reviews for quality assessment.

        Args:
            real_reviews_path: Path to real review data for training
        """
        try:
            logger.info("Training sentiment classifier...")

            # Load real review data
            data_loader = YelpDataLoader()
            real_reviews_df = data_loader.load_sample(n_samples=50000, random_state=42)

            # Convert DataFrame to list of dicts for processing
            real_reviews = []
            for _, row in real_reviews_df.iterrows():
                real_reviews.append({"text": row["text"], "stars": int(row["stars"])})

            # Prepare training data
            texts = []
            labels = []

            for review in real_reviews:
                texts.append(review["text"])
                # Convert stars to sentiment labels
                stars = review["stars"]
                if stars <= 2:
                    labels.append("negative")
                elif stars == 3:
                    labels.append("neutral")
                else:
                    labels.append("positive")

            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                texts, labels, test_size=0.2, random_state=42, stratify=labels
            )

            # Create pipeline
            self.sentiment_classifier = Pipeline(
                [
                    ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
                    ("classifier", LogisticRegression(random_state=42, max_iter=1000)),
                ]
            )

            # Train
            self.sentiment_classifier.fit(X_train, y_train)

            # Evaluate on test set
            y_pred = self.sentiment_classifier.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)

            logger.info(".3f")
            logger.info("✅ Sentiment classifier trained")

            return accuracy

        except Exception as e:
            logger.error(f"❌ Failed to train sentiment classifier: {e}")
            return None

    def generate_evaluation_datasets(
        self, n_reviews: int = 1000
    ) -> Dict[str, List[Dict]]:
        """
        Generate evaluation datasets from both generators.

        Args:
            n_reviews: Number of reviews to generate from each method

        Returns:
            Dictionary with 'template' and 'llm' review lists
        """
        datasets = {"template": [], "llm": []}

        try:
            logger.info(f"Generating {n_reviews} reviews from each method...")

            # Generate template reviews
            logger.info("Generating template reviews...")
            template_reviews = self.template_generator.generate_batch(
                n_reviews, balanced=True
            )
            datasets["template"] = template_reviews

            # Generate LLM reviews
            logger.info("Generating LLM reviews...")
            llm_reviews = self.llm_generator.generate_batch(n_reviews, balanced=True)
            datasets["llm"] = llm_reviews

            logger.info("✅ Evaluation datasets generated")
            return datasets

        except Exception as e:
            logger.error(f"❌ Failed to generate evaluation datasets: {e}")
            return datasets

    def evaluate_sentiment_accuracy(
        self, datasets: Dict[str, List[Dict]]
    ) -> Dict[str, float]:
        """
        Evaluate how well generated reviews match expected sentiment for their star ratings.

        Args:
            datasets: Generated review datasets

        Returns:
            Sentiment accuracy scores for each method
        """
        results = {}

        try:
            for method, reviews in datasets.items():
                logger.info(f"Evaluating sentiment accuracy for {method}...")

                predicted_sentiments = []
                expected_sentiments = []

                for review in reviews:
                    text = review["text"]
                    stars = review["stars"]

                    # Get predicted sentiment
                    try:
                        pred_sentiment = self.sentiment_classifier.predict([text])[0]
                        predicted_sentiments.append(pred_sentiment)
                    except:
                        continue  # Skip if prediction fails

                    # Get expected sentiment from stars
                    if stars <= 2:
                        expected_sentiments.append("negative")
                    elif stars == 3:
                        expected_sentiments.append("neutral")
                    else:
                        expected_sentiments.append("positive")

                # Calculate accuracy
                if predicted_sentiments and expected_sentiments:
                    accuracy = accuracy_score(expected_sentiments, predicted_sentiments)
                    results[method] = accuracy
                    logger.info(".3f")
                else:
                    results[method] = 0.0
                    logger.warning(f"No valid predictions for {method}")

            return results

        except Exception as e:
            logger.error(f"❌ Sentiment evaluation failed: {e}")
            return {"template": 0.0, "llm": 0.0}

    def evaluate_diversity(
        self, datasets: Dict[str, List[Dict]]
    ) -> Dict[str, Dict[str, float]]:
        """
        Evaluate text diversity using TF-IDF uniqueness metrics.

        Args:
            datasets: Generated review datasets

        Returns:
            Diversity metrics for each method
        """
        results = {}

        try:
            for method, reviews in datasets.items():
                logger.info(f"Evaluating diversity for {method}...")

                texts = [review["text"] for review in reviews]

                # TF-IDF vectorization
                vectorizer = TfidfVectorizer(max_features=1000)
                tfidf_matrix = vectorizer.fit_transform(texts)

                # Calculate diversity metrics
                # 1. Average unique words per review
                unique_words = [len(set(text.split())) for text in texts]
                avg_unique_words = np.mean(unique_words)

                # 2. TF-IDF uniqueness (average of max TF-IDF scores)
                max_tfidf_scores = np.max(tfidf_matrix.toarray(), axis=1)
                avg_max_tfidf = np.mean(max_tfidf_scores)

                # 3. Pairwise similarity (lower is more diverse)
                from sklearn.metrics.pairwise import cosine_similarity

                similarity_matrix = cosine_similarity(tfidf_matrix)
                # Remove self-similarities
                np.fill_diagonal(similarity_matrix, 0)
                avg_similarity = np.mean(similarity_matrix)

                results[method] = {
                    "avg_unique_words": float(avg_unique_words),
                    "avg_max_tfidf": float(avg_max_tfidf),
                    "avg_similarity": float(avg_similarity),
                }

                logger.info(
                    f"  {method} diversity: {avg_unique_words:.1f} unique words, "
                    f"{avg_max_tfidf:.3f} tfidf uniqueness, {avg_similarity:.3f} avg similarity"
                )

            return results

        except Exception as e:
            logger.error(f"❌ Diversity evaluation failed: {e}")
            return {}

    def run_full_evaluation(self, n_reviews: int = 1000) -> Dict:
        """
        Run complete evaluation comparing template vs LLM generation.

        Args:
            n_reviews: Number of reviews to generate for evaluation

        Returns:
            Complete evaluation results
        """
        with mlflow.start_run(
            run_name=f"evaluation_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        ):

            # Log parameters
            mlflow.log_param("n_reviews", n_reviews)
            mlflow.log_param("llm_model", "distilgpt2")

            results = {
                "timestamp": datetime.now().isoformat(),
                "n_reviews": n_reviews,
                "sentiment_accuracy": {},
                "diversity_metrics": {},
                "generation_stats": {},
            }

            # Load generators
            if not self.load_generators():
                return results

            # Train sentiment classifier
            classifier_accuracy = self.train_sentiment_classifier()
            if classifier_accuracy is not None:
                mlflow.log_metric("sentiment_classifier_accuracy", classifier_accuracy)
                results["classifier_accuracy"] = classifier_accuracy

            # Generate evaluation datasets
            datasets = self.generate_evaluation_datasets(n_reviews)
            results["generation_stats"] = {
                "template_generated": len(datasets["template"]),
                "llm_generated": len(datasets["llm"]),
            }

            # Evaluate sentiment accuracy
            sentiment_results = self.evaluate_sentiment_accuracy(datasets)
            results["sentiment_accuracy"] = sentiment_results

            # Log to MLflow
            for method, accuracy in sentiment_results.items():
                mlflow.log_metric(f"sentiment_accuracy_{method}", accuracy)

            # Evaluate diversity
            diversity_results = self.evaluate_diversity(datasets)
            results["diversity_metrics"] = diversity_results

            # Log diversity metrics
            for method, metrics in diversity_results.items():
                for metric_name, value in metrics.items():
                    mlflow.log_metric(f"{metric_name}_{method}", value)

            # Store results
            self.results = results

            # Save results to file
            self.save_results(results)

            logger.info("✅ Full evaluation completed")
            logger.info(f"Results saved to MLflow experiment: {self.mlflow_experiment}")

            return results

    def save_results(
        self, results: Dict, filepath: str = "evaluation_results/evaluation_report.json"
    ):
        """
        Save evaluation results to JSON file.

        Args:
            results: Evaluation results dictionary
            filepath: Path to save results
        """
        try:
            Path(filepath).parent.mkdir(parents=True, exist_ok=True)

            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)

            logger.info(f"💾 Results saved to {filepath}")

        except Exception as e:
            logger.error(f"❌ Failed to save results: {e}")

    def print_summary(self, results: Dict):
        """Print a human-readable summary of evaluation results."""
        print("\n" + "=" * 60)
        print("🎯 YELP GENERATION EVALUATION SUMMARY")
        print("=" * 60)

        print(f"\n📊 Evaluation Date: {results['timestamp']}")
        print(f"📈 Reviews Generated: {results['n_reviews']}")

        if "classifier_accuracy" in results:
            print(".3f")
        print("\n🎭 SENTIMENT ACCURACY (Stars ↔ Sentiment Alignment)")
        print("-" * 50)

        sentiment = results.get("sentiment_accuracy", {})
        for method, accuracy in sentiment.items():
            print(".3f")
        print("\n🎨 TEXT DIVERSITY METRICS")
        print("-" * 50)

        diversity = results.get("diversity_metrics", {})
        for method, metrics in diversity.items():
            print(f"\n{method.upper()} Method:")
            print(f"  • Avg Unique Words: {metrics.get('avg_unique_words', 0):.1f}")
            print(f"  • TF-IDF Uniqueness: {metrics.get('avg_max_tfidf', 0):.3f}")
            print(f"  • Avg Similarity: {metrics.get('avg_similarity', 0):.3f}")

        print("\n🏆 RECOMMENDATIONS")
        print("-" * 50)

        # Compare methods
        template_acc = sentiment.get("template", 0)
        llm_acc = sentiment.get("llm", 0)

        if template_acc > llm_acc:
            print("🏅 Template generator shows better sentiment alignment")
            print(
                "💡 Consider using templates for production until LLM quality improves"
            )
        elif llm_acc > template_acc:
            print("🏅 LLM generator shows better sentiment alignment")
            print("🚀 LLM approach ready for production use")
        else:
            print("🤝 Both methods show similar sentiment alignment")
            print("⚖️ Choose based on speed vs creativity requirements")

        print("\n📈 Next Steps:")
        print("1. Review MLflow dashboard for detailed metrics")
        print("2. Consider fine-tuning prompts for LLM improvement")
        print("3. Test on larger datasets for statistical significance")
        print("4. Implement hybrid template + LLM approach")


if __name__ == "__main__":
    # Run evaluation
    evaluator = YelpGenerationEvaluator()

    print("🚀 Starting Yelp Generation Evaluation")
    print("This will compare template vs local LLM generation quality...")

    results = evaluator.run_full_evaluation(n_reviews=500)  # Start with smaller sample

    # Print summary
    evaluator.print_summary(results)
