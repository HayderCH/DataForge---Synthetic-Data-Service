#!/usr/bin/env python3
"""
Closed-loop evaluation script for DataForge synthetic data.
Tests synthetic data utility by training models with and without augmentation.
"""

import argparse
import json
import os
import random
from typing import List, Dict, Any, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import mlflow
import mlflow.sklearn
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
import torch


class ClosedLoopEvaluator:
    """Evaluates synthetic data utility through closed-loop retraining."""

    def __init__(self, experiment_name: str = "DataForge_ClosedLoop_Eval"):
        self.experiment_name = experiment_name
        mlflow.set_experiment(experiment_name)

    def load_synthetic_data(self, synthetic_file: str) -> List[Dict[str, Any]]:
        """Load synthetic data from JSONL file."""
        data = []
        if os.path.exists(synthetic_file):
            with open(synthetic_file, "r", encoding="utf-8") as f:
                for line in f:
                    data.append(json.loads(line.strip()))
        return data

    def load_real_data(
        self, real_file: str, text_col: str = "text", label_col: str = "label"
    ) -> Tuple[List[str], List[str]]:
        """Load real dataset for evaluation."""
        if not os.path.exists(real_file):
            # Generate synthetic "real" data for demo
            print(
                f"Real data file {real_file} not found. Generating synthetic real data for demo..."
            )
            return self._generate_demo_real_data()

        df = pd.read_csv(real_file)
        texts = df[text_col].fillna("").tolist()
        labels = df[label_col].astype(str).tolist()
        return texts, labels

    def _generate_demo_real_data(
        self, n_samples: int = 2000
    ) -> Tuple[List[str], List[str]]:
        """Generate demo real dataset for evaluation."""
        categories = ["positive", "negative", "neutral"]
        templates = {
            "positive": [
                "I love this product, it's amazing!",
                "Great quality and fast shipping.",
                "Excellent customer service.",
                "Highly recommend this item.",
                "Best purchase I've made recently.",
            ],
            "negative": [
                "Terrible quality, very disappointed.",
                "Poor customer service experience.",
                "Product arrived damaged.",
                "Waste of money, don't buy.",
                "Horrible experience overall.",
            ],
            "neutral": [
                "It's okay, nothing special.",
                "Average product for the price.",
                "Meets basic expectations.",
                "Decent but not great.",
                "Standard quality item.",
            ],
        }

        texts, labels = [], []
        for _ in range(n_samples):
            label = random.choice(categories)
            template = random.choice(templates[label])
            # Add some variation
            if random.random() > 0.7:
                template += f" {random.choice(['Definitely.', 'For sure.', 'I think so.', 'Maybe not.'])}"
            texts.append(template)
            labels.append(label)

        return texts, labels

    def prepare_training_data(
        self,
        real_texts: List[str],
        real_labels: List[str],
        synthetic_data: List[Dict[str, Any]],
        augmentation_ratio: float = 0.5,
    ) -> Tuple[List[str], List[str]]:
        """Combine real and synthetic data for training."""
        # Use only text data from synthetic (skip images for now)
        synthetic_texts = []
        synthetic_labels = []

        for sample in synthetic_data:
            if "augmented_text" in sample and sample.get("synthetic_labels"):
                synthetic_texts.append(sample["augmented_text"])
                # Use synthetic labels or map to categories
                label = sample.get("synthetic_labels", "neutral")
                if isinstance(label, list):
                    label = label[0] if label else "neutral"
                synthetic_labels.append(str(label))

        # Balance synthetic data to augmentation_ratio of real data size
        n_synthetic = int(len(real_texts) * augmentation_ratio)
        if len(synthetic_texts) > n_synthetic:
            indices = np.random.choice(len(synthetic_texts), n_synthetic, replace=False)
            synthetic_texts = [synthetic_texts[i] for i in indices]
            synthetic_labels = [synthetic_labels[i] for i in indices]

        # Combine datasets
        combined_texts = real_texts + synthetic_texts
        combined_labels = real_labels + synthetic_labels

        return combined_texts, combined_labels

    def train_and_evaluate(
        self,
        texts: List[str],
        labels: List[str],
        model_type: str = "logistic",
        test_size: float = 0.2,
    ) -> Dict[str, Any]:
        """Train model and evaluate performance."""
        # Split data
        if len(texts) < 50:
            # For small datasets, don't stratify
            X_train, X_test, y_train, y_test = train_test_split(
                texts, labels, test_size=0.3, random_state=42
            )
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                texts, labels, test_size=test_size, random_state=42, stratify=labels
            )

        # Vectorize text
        vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
        X_train_vec = vectorizer.fit_transform(X_train)
        X_test_vec = vectorizer.transform(X_test)

        # Train model
        if model_type == "logistic":
            model = LogisticRegression(random_state=42, max_iter=1000)
        elif model_type == "rf":
            model = RandomForestClassifier(random_state=42, n_estimators=100)
        else:
            raise ValueError(f"Unknown model type: {model_type}")

        model.fit(X_train_vec, y_train)

        # Predict
        y_pred = model.predict(X_test_vec)

        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="weighted")

        return {
            "model": model,
            "vectorizer": vectorizer,
            "accuracy": accuracy,
            "f1_score": f1,
            "classification_report": classification_report(
                y_test, y_pred, output_dict=True
            ),
            "y_test": y_test,
            "y_pred": y_pred,
        }

    def run_evaluation(
        self,
        real_data_file: str,
        synthetic_data_file: str,
        augmentation_ratios: List[float] = [0.0, 0.25, 0.5, 1.0],
        model_type: str = "logistic",
        output_dir: str = "evaluation_results",
    ) -> Dict[str, Any]:
        """Run complete closed-loop evaluation."""

        os.makedirs(output_dir, exist_ok=True)

        # Load data
        print("Loading synthetic data...")
        synthetic_data = self.load_synthetic_data(synthetic_data_file)

        print("Loading real data...")
        real_texts, real_labels = self.load_real_data(real_data_file)

        print(f"Real data: {len(real_texts)} samples")
        print(f"Synthetic data: {len(synthetic_data)} samples")

        results = {}

        with mlflow.start_run(run_name="ClosedLoop_Evaluation"):
            # Log parameters
            mlflow.log_param("real_data_file", real_data_file)
            mlflow.log_param("synthetic_data_file", synthetic_data_file)
            mlflow.log_param("model_type", model_type)
            mlflow.log_param("augmentation_ratios", augmentation_ratios)

            for ratio in augmentation_ratios:
                print(f"\nEvaluating with augmentation ratio: {ratio}")

                # Prepare training data
                if ratio == 0.0:
                    train_texts, train_labels = real_texts, real_labels
                else:
                    train_texts, train_labels = self.prepare_training_data(
                        real_texts, real_labels, synthetic_data, ratio
                    )

                print(f"Training data size: {len(train_texts)}")

                # Train and evaluate
                eval_results = self.train_and_evaluate(
                    train_texts, train_labels, model_type
                )

                # Store results
                results[f"ratio_{ratio}"] = {
                    "accuracy": eval_results["accuracy"],
                    "f1_score": eval_results["f1_score"],
                    "train_size": len(train_texts),
                    "synthetic_added": (
                        len(train_texts) - len(real_texts) if ratio > 0 else 0
                    ),
                }

                # Log to MLflow
                mlflow.log_metric(f"accuracy_ratio_{ratio}", eval_results["accuracy"])
                mlflow.log_metric(f"f1_score_ratio_{ratio}", eval_results["f1_score"])
                mlflow.log_metric(f"train_size_ratio_{ratio}", len(train_texts))

                print(".3f")
                print(".3f")

            # Save baseline (ratio 0.0) for comparison
            baseline_results = results["ratio_0.0"]

            # Calculate improvements
            for ratio, res in results.items():
                if ratio != "ratio_0.0":
                    acc_improvement = res["accuracy"] - baseline_results["accuracy"]
                    f1_improvement = res["f1_score"] - baseline_results["f1_score"]

                    results[ratio]["accuracy_improvement"] = acc_improvement
                    results[ratio]["f1_improvement"] = f1_improvement

                    mlflow.log_metric(f"accuracy_improvement_{ratio}", acc_improvement)
                    mlflow.log_metric(f"f1_improvement_{ratio}", f1_improvement)

                    print(".3f")
                    print(".3f")

            # Create visualization
            self._create_evaluation_plot(results, output_dir)

            # Save results
            results_file = os.path.join(output_dir, "evaluation_results.json")
            with open(results_file, "w") as f:
                json.dump(results, f, indent=2)

            print(f"\nResults saved to {results_file}")
            print(f"MLflow run completed. View at: {mlflow.get_tracking_uri()}")

        return results

    def _create_evaluation_plot(self, results: Dict[str, Any], output_dir: str):
        """Create evaluation results plot."""
        ratios = []
        accuracies = []
        f1_scores = []

        for key, res in results.items():
            ratio = float(key.split("_")[1])
            ratios.append(ratio)
            accuracies.append(res["accuracy"])
            f1_scores.append(res["f1_score"])

        # Sort by ratio
        sorted_indices = np.argsort(ratios)
        ratios = np.array(ratios)[sorted_indices]
        accuracies = np.array(accuracies)[sorted_indices]
        f1_scores = np.array(f1_scores)[sorted_indices]

        plt.figure(figsize=(10, 6))
        plt.plot(ratios, accuracies, "b-o", label="Accuracy", linewidth=2)
        plt.plot(ratios, f1_scores, "r-s", label="F1 Score", linewidth=2)
        plt.xlabel("Synthetic Data Augmentation Ratio")
        plt.ylabel("Score")
        plt.title("Synthetic Data Utility Evaluation")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        plot_file = os.path.join(output_dir, "evaluation_plot.png")
        plt.savefig(plot_file, dpi=150, bbox_inches="tight")
        plt.close()

        print(f"Evaluation plot saved to {plot_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Closed-loop evaluation of synthetic data utility"
    )
    parser.add_argument(
        "--real-data",
        type=str,
        default="data/input.csv",
        help="Path to real dataset CSV file",
    )
    parser.add_argument(
        "--synthetic-data",
        type=str,
        default="data/generated.jsonl",
        help="Path to synthetic data JSONL file",
    )
    parser.add_argument(
        "--ratios",
        type=float,
        nargs="+",
        default=[0.0, 0.25, 0.5, 1.0],
        help="Augmentation ratios to test",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="logistic",
        choices=["logistic", "rf"],
        help="Model type for evaluation",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="evaluation_results",
        help="Output directory for results",
    )

    args = parser.parse_args()

    evaluator = ClosedLoopEvaluator()
    results = evaluator.run_evaluation(
        real_data_file=args.real_data,
        synthetic_data_file=args.synthetic_data,
        augmentation_ratios=args.ratios,
        model_type=args.model,
        output_dir=args.output_dir,
    )

    print("\nEvaluation Summary:")
    for ratio_key, res in results.items():
        ratio = float(ratio_key.split("_")[1])
        print(".3f")
        if "accuracy_improvement" in res:
            print(".3f")
            print(".3f")


if __name__ == "__main__":
    main()
