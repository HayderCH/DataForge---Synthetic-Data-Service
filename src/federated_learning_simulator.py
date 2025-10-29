#!/usr/bin/env python3
"""
Federated Learning Simulation for DataForge

Simulates distributed synthetic data generation across multiple clients without sharing raw data.
Each client trains local models and contributes to a global model through federated averaging.

Features:
- Multi-client simulation with local data silos
- Federated averaging for model aggregation
- Privacy-preserving synthetic data generation
- Performance tracking across clients
- Support for heterogeneous data distributions
"""

import json
import logging
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
import random
import numpy as np
from dataclasses import dataclass
from datetime import datetime
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import mlflow
import mlflow.pytorch

from yelp_data import YelpDataLoader
from yelp_evaluation import YelpEvaluationFramework

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class FederatedClient:
    """Represents a client in the federated learning system."""

    client_id: str
    data_size: int
    business_types: List[str]
    star_distribution: Dict[int, float]
    local_model: Optional[Any] = None
    local_data: Optional[List[Dict]] = None
    performance_history: List[float] = None

    def __post_init__(self):
        if self.performance_history is None:
            self.performance_history = []


@dataclass
class FederatedRound:
    """Result of a federated learning round."""

    round_number: int
    participating_clients: List[str]
    global_model_accuracy: float
    client_contributions: Dict[str, float]
    timestamp: datetime
    metadata: Dict[str, Any]


class FederatedLearningSimulator:
    """
    Simulates federated learning for synthetic data generation.

    Multiple clients train local models on their private data, then contribute
    model updates to a global model without sharing raw data.
    """

    def __init__(
        self,
        num_clients: int = 5,
        rounds: int = 10,
        experiment_name: str = "federated_learning",
    ):
        self.num_clients = num_clients
        self.rounds = rounds
        self.experiment_name = experiment_name

        # Initialize MLflow
        mlflow.set_experiment(experiment_name)

        # Global model (simple classifier for demonstration)
        self.global_model = None
        self.global_vectorizer = TfidfVectorizer(max_features=1000)

        # Clients
        self.clients: List[FederatedClient] = []

        # Training history
        self.training_history: List[FederatedRound] = []

        # Data loader for simulation
        self.data_loader = YelpDataLoader()

        logger.info(
            f"Federated Learning Simulator initialized with {num_clients} clients"
        )

    def initialize_clients(self):
        """Initialize simulated clients with different data distributions."""
        logger.info("Initializing federated clients...")

        # Load base data for simulation
        base_data = self.data_loader.load_data()
        if not base_data:
            logger.warning("No base data available, creating synthetic client data")
            base_data = self._create_synthetic_client_data()

        # Create clients with different characteristics
        business_types = [
            "restaurant",
            "cafe",
            "bar",
            "store",
            "service",
            "hotel",
            "spa",
        ]

        for i in range(self.num_clients):
            # Create heterogeneous data distributions
            client_business_types = random.sample(
                business_types, k=random.randint(2, 4)
            )

            # Different star distributions per client (some clients have more positive/negative reviews)
            star_distributions = [
                {1: 0.1, 2: 0.1, 3: 0.2, 4: 0.3, 5: 0.3},  # Balanced
                {1: 0.3, 2: 0.2, 3: 0.2, 4: 0.2, 5: 0.1},  # Negative bias
                {1: 0.1, 2: 0.1, 3: 0.1, 4: 0.2, 5: 0.5},  # Positive bias
                {1: 0.2, 2: 0.3, 3: 0.3, 4: 0.1, 5: 0.1},  # Mixed negative
                {1: 0.0, 2: 0.1, 3: 0.2, 4: 0.4, 5: 0.3},  # Very positive
            ]

            star_dist = star_distributions[i % len(star_distributions)]

            # Sample data for this client
            client_data = self._sample_client_data(
                base_data, star_dist, client_business_types
            )

            client = FederatedClient(
                client_id=f"client_{i+1}",
                data_size=len(client_data),
                business_types=client_business_types,
                star_distribution=star_dist,
                local_data=client_data,
            )

            self.clients.append(client)

        logger.info(f"Initialized {len(self.clients)} clients")

    def _create_synthetic_client_data(self) -> List[Dict]:
        """Create synthetic data for simulation when real data unavailable."""
        synthetic_data = []
        for _ in range(1000):
            synthetic_data.append(
                {
                    "text": f"This is a synthetic {random.randint(1,5)}-star review.",
                    "stars": random.randint(1, 5),
                    "business_type": random.choice(["restaurant", "cafe", "store"]),
                }
            )
        return synthetic_data

    def _sample_client_data(
        self,
        base_data: List[Dict],
        star_dist: Dict[int, float],
        business_types: List[str],
    ) -> List[Dict]:
        """Sample data for a client based on their characteristics."""
        client_data = []

        # Filter by business types
        filtered_data = [
            item
            for item in base_data
            if item.get("business_type", "restaurant") in business_types
        ]

        if not filtered_data:
            # Fallback to synthetic data
            return self._create_synthetic_client_data()

        # Sample based on star distribution
        target_size = min(200, len(filtered_data))  # Reasonable client dataset size

        for star in range(1, 6):
            star_reviews = [
                item for item in filtered_data if item.get("stars", 3) == star
            ]

            if star_reviews:
                target_count = int(target_size * star_dist[star])
                sampled = random.sample(
                    star_reviews, min(target_count, len(star_reviews))
                )
                client_data.extend(sampled)

        # Fill remaining with random samples if needed
        remaining = target_size - len(client_data)
        if remaining > 0:
            additional = random.sample(
                filtered_data, min(remaining, len(filtered_data))
            )
            client_data.extend(additional)

        return client_data

    def train_local_model(self, client: FederatedClient) -> Any:
        """Train a local model for a client."""
        if not client.local_data:
            logger.warning(f"No data for client {client.client_id}")
            return None

        # Prepare training data
        texts = [item["text"] for item in client.local_data]
        labels = [item["stars"] for item in client.local_data]

        # Vectorize text
        X = self.global_vectorizer.fit_transform(texts)
        y = np.array(labels)

        # Train simple classifier
        model = LogisticRegression(random_state=42, max_iter=1000)
        model.fit(X, y)

        # Evaluate on client's own data
        accuracy = model.score(X, y)
        client.performance_history.append(accuracy)

        logger.info(
            f"Client {client.client_id}: trained local model with {len(texts)} samples, accuracy: {accuracy:.3f}"
        )

        return model

    def federated_averaging(self, client_models: Dict[str, Any]) -> Any:
        """Perform federated averaging of client models."""
        if not client_models:
            return None

        # For simplicity, we'll average the coefficients of logistic regression models
        # In practice, this would be more sophisticated for neural networks

        all_coef = []
        all_intercept = []

        for model in client_models.values():
            if hasattr(model, "coef_"):
                all_coef.append(model.coef_)
                all_intercept.append(model.intercept_)

        if not all_coef:
            return None

        # Average coefficients
        avg_coef = np.mean(all_coef, axis=0)
        avg_intercept = np.mean(all_intercept, axis=0)

        # Create global model
        global_model = LogisticRegression(random_state=42)
        global_model.coef_ = avg_coef
        global_model.intercept_ = avg_intercept
        global_model.classes_ = np.array([1, 2, 3, 4, 5])  # Star ratings

        return global_model

    def evaluate_global_model(self, global_model: Any) -> float:
        """Evaluate the global model on a test set."""
        # Create a test set from all clients' data
        test_texts = []
        test_labels = []

        for client in self.clients:
            if client.local_data:
                # Use 20% of each client's data for testing
                test_size = max(1, len(client.local_data) // 5)
                test_sample = random.sample(client.local_data, test_size)

                test_texts.extend([item["text"] for item in test_sample])
                test_labels.extend([item["stars"] for item in test_sample])

        if not test_texts:
            return 0.0

        # Vectorize test data
        X_test = self.global_vectorizer.transform(test_texts)
        y_test = np.array(test_labels)

        # Evaluate
        accuracy = global_model.score(X_test, y_test)

        return accuracy

    def run_federated_learning(self) -> List[FederatedRound]:
        """Run the federated learning simulation."""
        logger.info("Starting federated learning simulation...")

        # Initialize global model
        self.global_model = LogisticRegression(random_state=42)

        for round_num in range(1, self.rounds + 1):
            logger.info(f"Round {round_num}/{self.rounds}")

            # Select participating clients (simulate client availability)
            participating_clients = random.sample(
                self.clients,
                k=random.randint(max(1, self.num_clients // 2), self.num_clients),
            )

            # Train local models
            client_models = {}
            client_contributions = {}

            for client in participating_clients:
                local_model = self.train_local_model(client)
                if local_model:
                    client_models[client.client_id] = local_model
                    # Contribution weight based on data size
                    client_contributions[client.client_id] = len(client.local_data)

            # Federated averaging
            if client_models:
                self.global_model = self.federated_averaging(client_models)

                # Evaluate global model
                global_accuracy = self.evaluate_global_model(self.global_model)

                # Record round result
                round_result = FederatedRound(
                    round_number=round_num,
                    participating_clients=[c.client_id for c in participating_clients],
                    global_model_accuracy=global_accuracy,
                    client_contributions=client_contributions,
                    timestamp=datetime.now(),
                    metadata={
                        "num_participating_clients": len(participating_clients),
                        "total_client_data": sum(client_contributions.values()),
                    },
                )

                self.training_history.append(round_result)

                # Log to MLflow
                with mlflow.start_run(run_name=f"round_{round_num}"):
                    mlflow.log_param("round", round_num)
                    mlflow.log_param(
                        "participating_clients", len(participating_clients)
                    )
                    mlflow.log_metric("global_accuracy", global_accuracy)
                    mlflow.log_metric(
                        "total_client_data", sum(client_contributions.values())
                    )

                logger.info(
                    f"Round {round_num}: Global model accuracy: {global_accuracy:.3f}"
                )
            else:
                logger.warning(f"Round {round_num}: No client models available")

        logger.info("Federated learning simulation completed")
        return self.training_history

    def generate_synthetic_data_federated(self, num_samples: int = 1000) -> List[Dict]:
        """Generate synthetic data using the federated learning approach."""
        if not self.global_model:
            logger.warning("No global model available, running simulation first...")
            self.initialize_clients()
            self.run_federated_learning()

        synthetic_data = []

        # Use global model to generate synthetic reviews
        # This is a simplified approach - in practice, you'd use the global model
        # to guide generation from multiple clients

        for client in self.clients:
            if client.local_data:
                # Generate samples proportional to client's data size
                client_samples = max(
                    1,
                    int(
                        num_samples
                        * len(client.local_data)
                        / sum(len(c.local_data) for c in self.clients if c.local_data)
                    ),
                )

                for _ in range(client_samples):
                    # Sample from client's data distribution
                    stars = random.choices(
                        list(client.star_distribution.keys()),
                        weights=list(client.star_distribution.values()),
                    )[0]

                    business_type = random.choice(client.business_types)

                    # Create a simple synthetic review
                    review_text = (
                        f"This is a {stars}-star review for a {business_type}. "
                    )

                    if stars >= 4:
                        review_text += "I really enjoyed the experience. Great service and quality."
                    elif stars == 3:
                        review_text += (
                            "It was okay, nothing special but not bad either."
                        )
                    else:
                        review_text += (
                            "Unfortunately, I was disappointed with the experience."
                        )

                    synthetic_data.append(
                        {
                            "text": review_text,
                            "stars": stars,
                            "business_type": business_type,
                            "client_id": client.client_id,
                        }
                    )

        # Shuffle to mix clients' data
        random.shuffle(synthetic_data)

        return synthetic_data[:num_samples]

    def save_simulation_results(
        self, output_path: str = "federated_learning_results.json"
    ):
        """Save simulation results to file."""
        results = []
        for round_result in self.training_history:
            results.append(
                {
                    "round": round_result.round_number,
                    "participating_clients": round_result.participating_clients,
                    "global_accuracy": round_result.global_model_accuracy,
                    "client_contributions": round_result.client_contributions,
                    "timestamp": round_result.timestamp.isoformat(),
                    "metadata": round_result.metadata,
                }
            )

        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)

        logger.info(f"Simulation results saved to {output_path}")

    def get_privacy_metrics(self) -> Dict[str, float]:
        """Calculate privacy preservation metrics."""
        # Simplified privacy metrics
        metrics = {
            "data_sharing_ratio": 0.0,  # No raw data shared
            "model_diversity": len(
                set(
                    str(client.performance_history[-1])
                    for client in self.clients
                    if client.performance_history
                )
            ),
            "client_independence": len(
                [
                    c
                    for c in self.clients
                    if c.performance_history and c.performance_history[-1] > 0.5
                ]
            ),
        }

        return metrics


def run_federated_learning_demo():
    """Demo function for federated learning simulation."""
    # Create simulator
    simulator = FederatedLearningSimulator(num_clients=3, rounds=5)

    # Initialize clients
    simulator.initialize_clients()

    # Run federated learning
    results = simulator.run_federated_learning()

    # Generate synthetic data
    synthetic_data = simulator.generate_synthetic_data_federated(num_samples=100)

    # Save results
    simulator.save_simulation_results()

    # Print summary
    final_accuracy = results[-1].global_model_accuracy if results else 0.0
    privacy_metrics = simulator.get_privacy_metrics()

    print("\nFederated Learning Simulation Complete!")
    print(f"Final Global Model Accuracy: {final_accuracy:.3f}")
    print(f"Generated {len(synthetic_data)} synthetic reviews")
    print(f"Privacy Metrics: {privacy_metrics}")

    return simulator


if __name__ == "__main__":
    run_federated_learning_demo()
