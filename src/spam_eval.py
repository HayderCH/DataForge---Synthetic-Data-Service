#!/usr/bin/env python3
"""
Spam Detection Evaluation using Real SMS Dataset
Tests synthetic data utility for spam classification.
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

# import joblib
# import matplotlib.pyplot as plt
# import seaborn as sns


class SpamEvaluator:
    """Evaluates synthetic data utility for spam detection."""

    def __init__(self, experiment_name: str = "DataForge_Spam_Detection"):
        self.experiment_name = experiment_name
        mlflow.set_experiment(experiment_name)

    def load_real_spam_data(self, spam_file: str) -> Tuple[List[str], List[str]]:
        """Load real SMS spam dataset."""
        if not os.path.exists(spam_file):
            raise FileNotFoundError(f"Spam dataset not found: {spam_file}")

        df = pd.read_csv(spam_file, encoding="latin-1")
        # SMS dataset has columns: v1 (label), v2 (message)
        texts = df["v2"].fillna("").tolist()
        labels = df["v1"].astype(str).tolist()  # 'ham' or 'spam'

        print(
            f"Loaded {len(texts)} SMS messages: {labels.count('ham')} ham, {labels.count('spam')} spam"
        )
        return texts, labels

    def load_synthetic_data(self, synthetic_file: str) -> List[Dict[str, Any]]:
        """Load synthetic SMS data from JSONL file."""
        data = []
        if os.path.exists(synthetic_file):
            with open(synthetic_file, "r", encoding="utf-8") as f:
                for line in f:
                    data.append(json.loads(line.strip()))
        return data

    def prepare_training_data(
        self,
        real_texts: List[str],
        real_labels: List[str],
        synthetic_data: List[Dict[str, Any]],
        synthetic_ratio: float = 0.5,
    ) -> Tuple[List[str], List[str]]:
        """Prepare training data with synthetic augmentation."""

        # Split real data into train/test
        train_texts, test_texts, train_labels, test_labels = train_test_split(
            real_texts,
            real_labels,
            test_size=0.2,
            random_state=42,
            stratify=real_labels,
        )

        # Calculate how many synthetic samples to add
        n_synthetic = int(len(train_texts) * synthetic_ratio / (1 - synthetic_ratio))
        n_synthetic = min(n_synthetic, len(synthetic_data))

        if n_synthetic > 0 and synthetic_data:
            # Sample synthetic data
            synthetic_sample = random.sample(synthetic_data, n_synthetic)
            synthetic_texts = [item.get("text", "") for item in synthetic_sample]
            synthetic_labels = [
                item.get("label", "spam") for item in synthetic_sample
            ]  # Assume synthetic is spam-like

            # Combine real + synthetic training data
            combined_texts = train_texts + synthetic_texts
            combined_labels = train_labels + synthetic_labels

            print(
                f"Training with {len(train_texts)} real + {len(synthetic_texts)} synthetic = {len(combined_texts)} total"
            )
            return combined_texts, combined_labels, test_texts, test_labels
        else:
            print(f"Training with {len(train_texts)} real samples only")
            return train_texts, train_labels, test_texts, test_labels

    def train_and_evaluate(
        self,
        train_texts: List[str],
        train_labels: List[str],
        test_texts: List[str],
        test_labels: List[str],
        model_type: str = "logistic",
    ) -> Dict[str, Any]:
        """Train model and evaluate performance."""

        # Vectorize text
        vectorizer = TfidfVectorizer(max_features=5000, stop_words="english")
        X_train = vectorizer.fit_transform(train_texts)
        X_test = vectorizer.transform(test_texts)

        # Choose model
        if model_type == "logistic":
            model = LogisticRegression(random_state=42, max_iter=1000)
        elif model_type == "random_forest":
            model = RandomForestClassifier(n_estimators=100, random_state=42)
        else:
            raise ValueError(f"Unknown model type: {model_type}")

        # Train
        model.fit(X_train, train_labels)

        # Predict
        predictions = model.predict(X_test)

        # Calculate metrics
        accuracy = accuracy_score(test_labels, predictions)
        f1 = f1_score(
            test_labels, predictions, pos_label="spam"
        )  # Focus on spam detection

        print(f"Model: {model_type}")
        print(f"Accuracy: {accuracy:.3f}")
        print(f"F1-score (spam): {f1:.3f}")
        print("\nClassification Report:")
        print(classification_report(test_labels, predictions))

        # Log to MLflow
        with mlflow.start_run():
            mlflow.log_param("model_type", model_type)
            mlflow.log_param("train_size", len(train_texts))
            mlflow.log_param("test_size", len(test_texts))
            mlflow.log_metric("accuracy", accuracy)
            mlflow.log_metric("f1_score", f1)
            mlflow.sklearn.log_model(model, "model")
            mlflow.sklearn.log_model(vectorizer, "vectorizer")

        return {
            "accuracy": accuracy,
            "f1_score": f1,
            "predictions": predictions.tolist(),
            "true_labels": test_labels,
            "model_type": model_type,
        }

    def run_evaluation(
        self,
        real_data_file: str,
        synthetic_data_file: str,
        synthetic_ratios: List[float] = [0.0, 0.3, 0.5],
        model_type: str = "logistic",
        output_file: str = "spam_evaluation_results.json",
    ) -> Dict[str, Any]:
        """Run complete evaluation pipeline."""

        print("=== Spam Detection Evaluation ===")

        # Load data
        real_texts, real_labels = self.load_real_spam_data(real_data_file)
        synthetic_data = self.load_synthetic_data(synthetic_data_file)

        results = {}

        for ratio in synthetic_ratios:
            print(f"\n--- Testing with synthetic ratio: {ratio} ---")

            # Prepare data
            train_texts, train_labels, test_texts, test_labels = (
                self.prepare_training_data(
                    real_texts, real_labels, synthetic_data, ratio
                )
            )

            # Train and evaluate
            eval_results = self.train_and_evaluate(
                train_texts, train_labels, test_texts, test_labels, model_type
            )

            # Store results
            ratio_key = f"ratio_{ratio}"
            results[ratio_key] = {
                "synthetic_ratio": ratio,
                "train_size": len(train_texts),
                "test_size": len(test_texts),
                "synthetic_added": len(train_texts)
                - len(
                    [l for l in train_labels if l in ["ham", "spam"]]
                ),  # Rough estimate
                **eval_results,
            }

            # Calculate improvements
            if ratio > 0:
                baseline_key = f"ratio_0.0"
                if baseline_key in results:
                    results[ratio_key]["accuracy_improvement"] = (
                        eval_results["accuracy"] - results[baseline_key]["accuracy"]
                    )
                    results[ratio_key]["f1_improvement"] = (
                        eval_results["f1_score"] - results[baseline_key]["f1_score"]
                    )

        # Save results
        with open(output_file, "w") as f:
            json.dump(results, f, indent=2)

        print(f"\nResults saved to {output_file}")
        return results


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate synthetic data for spam detection"
    )
    parser.add_argument(
        "--real-data",
        default="data/real_datasets/spam.csv",
        help="Path to real spam dataset",
    )
    parser.add_argument(
        "--synthetic-data",
        default="data/synthetic/spam_messages.jsonl",
        help="Path to synthetic data",
    )
    parser.add_argument(
        "--ratios",
        nargs="+",
        type=float,
        default=[0.0, 0.3, 0.5],
        help="Synthetic data ratios to test",
    )
    parser.add_argument(
        "--model",
        choices=["logistic", "random_forest"],
        default="logistic",
        help="Model type",
    )
    parser.add_argument(
        "--output",
        default="data/analysis/spam_evaluation_results.json",
        help="Output file",
    )

    args = parser.parse_args()

    evaluator = SpamEvaluator()
    results = evaluator.run_evaluation(
        args.real_data, args.synthetic_data, args.ratios, args.model, args.output
    )

    print("\n=== Final Results Summary ===")
    for ratio_key, result in results.items():
        print(
            f"{ratio_key}: Accuracy={result['accuracy']:.3f}, F1={result['f1_score']:.3f}"
        )


if __name__ == "__main__":
    main()
