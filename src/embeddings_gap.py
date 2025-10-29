#!/usr/bin/env python3
"""
Script for computing CLIP embeddings and performing gap analysis on synthetic data.
Uses HDBSCAN for clustering to identify data gaps.
"""

import argparse
import json
import os
from typing import List, Dict, Any

import numpy as np
import torch
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import hdbscan
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE


def load_jsonl(file_path: str) -> List[Dict[str, Any]]:
    """Load data from JSONL file."""
    data = []
    if os.path.exists(file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                data.append(json.loads(line.strip()))
    return data


def compute_clip_embeddings(texts: List[str], image_paths: List[str]) -> np.ndarray:
    """Compute CLIP embeddings for text-image pairs."""
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    embeddings = []

    for text, img_path in zip(texts, image_paths):
        if os.path.exists(img_path):
            image = Image.open(img_path).convert("RGB")
            inputs = processor(
                text=[text], images=image, return_tensors="pt", padding=True
            ).to(device)

            with torch.no_grad():
                outputs = model(**inputs)
                # Use the image-text similarity embedding
                embedding = outputs.logits_per_image.squeeze().cpu().numpy()
                embeddings.append(embedding)
        else:
            print(f"Image not found: {img_path}")

    return np.array(embeddings)


def perform_gap_analysis(
    embeddings: np.ndarray, min_cluster_size: int = 5
) -> Dict[str, Any]:
    """Perform clustering and gap analysis using HDBSCAN."""
    if len(embeddings) < min_cluster_size:
        return {"error": "Not enough data for clustering"}

    # Perform HDBSCAN clustering
    clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, metric="euclidean")
    cluster_labels = clusterer.fit_predict(embeddings)

    # Compute cluster statistics
    n_clusters = len(set(cluster_labels)) - (
        1 if -1 in cluster_labels else 0
    )  # -1 is noise
    noise_points = np.sum(cluster_labels == -1)

    # Compute silhouette score if possible
    from sklearn.metrics import silhouette_score

    if n_clusters > 1 and noise_points < len(embeddings):
        valid_embeddings = embeddings[cluster_labels != -1]
        valid_labels = cluster_labels[cluster_labels != -1]
        if len(set(valid_labels)) > 1:
            silhouette = silhouette_score(valid_embeddings, valid_labels)
        else:
            silhouette = None
    else:
        silhouette = None

    # Identify potential gaps (small clusters or outliers)
    cluster_sizes = np.bincount(cluster_labels[cluster_labels != -1])
    small_clusters = np.sum(cluster_sizes < min_cluster_size * 2)

    return {
        "n_clusters": n_clusters,
        "noise_points": noise_points,
        "silhouette_score": silhouette,
        "small_clusters": small_clusters,
        "total_samples": len(embeddings),
        "cluster_labels": cluster_labels.tolist(),
    }


def visualize_clusters(
    embeddings: np.ndarray, cluster_labels: List[int], output_dir: str
):
    """Create visualizations of the clusters."""
    if len(embeddings) < 2:
        return

    # Reduce dimensionality for visualization
    tsne = TSNE(n_components=2, random_state=42)
    embeddings_2d = tsne.fit_transform(embeddings)

    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(
        embeddings_2d[:, 0],
        embeddings_2d[:, 1],
        c=cluster_labels,
        cmap="viridis",
        alpha=0.7,
    )
    plt.colorbar(scatter)
    plt.title("CLIP Embeddings Clusters (t-SNE)")
    plt.xlabel("t-SNE 1")
    plt.ylabel("t-SNE 2")
    plt.savefig(os.path.join(output_dir, "clusters_tsne.png"))
    plt.close()

    # Cluster size distribution
    unique_labels, counts = np.unique(cluster_labels, return_counts=True)
    plt.figure(figsize=(8, 6))
    sns.barplot(x=unique_labels, y=counts)
    plt.title("Cluster Size Distribution")
    plt.xlabel("Cluster Label")
    plt.ylabel("Number of Samples")
    plt.xticks(rotation=45)
    plt.savefig(os.path.join(output_dir, "cluster_sizes.png"))
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="Compute CLIP embeddings and perform gap analysis"
    )
    parser.add_argument(
        "--input_file",
        type=str,
        default="data/generated_hybrid.jsonl",
        help="Input JSONL file with hybrid data",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/analysis",
        help="Output directory for results",
    )
    parser.add_argument(
        "--min_cluster_size",
        type=int,
        default=5,
        help="Minimum cluster size for HDBSCAN",
    )

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load data
    data = load_jsonl(args.input_file)
    if not data:
        print(f"No data found in {args.input_file}")
        return

    print(f"Loaded {len(data)} samples from {args.input_file}")

    # Extract texts and image paths
    texts = [sample.get("augmented_text", "") for sample in data]
    image_paths = [sample.get("image_path", "") for sample in data]

    # Compute embeddings
    print("Computing CLIP embeddings...")
    embeddings = compute_clip_embeddings(texts, image_paths)

    if len(embeddings) == 0:
        print("No embeddings computed")
        return

    print(f"Computed {len(embeddings)} embeddings")

    # Perform gap analysis
    print("Performing gap analysis...")
    analysis_results = perform_gap_analysis(embeddings, args.min_cluster_size)

    # Save results
    results_file = os.path.join(args.output_dir, "gap_analysis.json")
    with open(results_file, "w") as f:
        json.dump(analysis_results, f, indent=2)

    print(f"Analysis results saved to {results_file}")

    # Visualize
    print("Creating visualizations...")
    visualize_clusters(embeddings, analysis_results["cluster_labels"], args.output_dir)

    # Print summary
    print("\nGap Analysis Summary:")
    print(f"- Total samples: {analysis_results['total_samples']}")
    print(f"- Number of clusters: {analysis_results['n_clusters']}")
    print(f"- Noise points: {analysis_results['noise_points']}")
    if analysis_results["silhouette_score"] is not None:
        print(f"- Silhouette score: {analysis_results['silhouette_score']:.3f}")
    print(
        f"- Small clusters (< {args.min_cluster_size * 2}): {analysis_results['small_clusters']}"
    )


if __name__ == "__main__":
    main()
