#!/usr/bin/env python3
"""
CLI script for generating text augmentations using Hugging Face Transformers.
"""

import argparse
import csv
import os
import random
import subprocess
from typing import List, Dict, Any

import mlflow
from transformers import pipeline, set_seed
import ruamel.yaml

from src.provenance import (
    create_provenance,
    create_synthetic_sample,
    save_samples_to_jsonl,
)


def audit_text(text: str) -> bool:
    """
    Basic toxicity detection for text.
    Returns True if toxic.
    """
    classifier = pipeline("text-classification", model="martin-ha/toxic-comment-model")
    result = classifier(text)
    return result[0]["label"] == "toxic" and result[0]["score"] > 0.5


def real_llm_generate(prompt: str, seed: int = None) -> str:
    """
    Real LLM using Hugging Face Transformers for text generation/paraphrase.
    Uses a dedicated paraphrase model for better results.
    """
    if seed is not None:
        set_seed(seed)

    # Use a better paraphrase model
    generator = pipeline(
        "text2text-generation", model="humarin/chatgpt_paraphraser_on_T5_base"
    )

    # Generate paraphrase
    result = generator(
        f"paraphrase: {prompt}", max_length=50, num_beams=4, early_stopping=True
    )

    return result[0]["generated_text"]


def generate_augmentations(
    input_file: str,
    output_file: str,
    text_column: str = "text",
    label_column: str = "label",
    num_augs: int = 1,
    model_name: str = "t5-small",
    model_version: str = "1.0.0",
) -> List[Dict[str, Any]]:
    """
    Generate augmentations for a dataset.
    """
    with mlflow.start_run(run_name=f"TextAug-{model_name}"):
        # Log parameters
        mlflow.log_param("input_file", input_file)
        mlflow.log_param("output_file", output_file)
        mlflow.log_param("text_column", text_column)
        mlflow.log_param("label_column", label_column)
        mlflow.log_param("num_augs", num_augs)
        mlflow.log_param("model_name", model_name)
        mlflow.log_param("model_version", model_version)

        samples = []

    with open(input_file, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            original_text = row[text_column]
            original_label = row.get(label_column, "")

            for _ in range(num_augs):
                seed = random.randint(0, 1000000)
                augmented_text = real_llm_generate(original_text, seed)

                # Audit for toxicity
                audit_flags = []
                if audit_text(augmented_text):
                    audit_flags.append("toxic")

                # Create provenance
                provenance = create_provenance(
                    generation_method="llm_text",
                    model_name=model_name,
                    model_version=model_version,
                    seed=seed,
                    prompt_template="Paraphrase: {text}",
                    prompt_instantiation=f"Paraphrase: {original_text}",
                    pipeline_version="v0.1.0",
                    audit_flags=audit_flags,
                    parent_dataset_version="input-v1",
                )

                # Create sample
                sample = create_synthetic_sample(
                    provenance=provenance,
                    synthetic_labels=original_label,  # Keep same label
                    metrics={"bleu": 0.8, "perplexity": 10.0},  # Mock metrics
                )
                sample["original_text"] = original_text
                sample["augmented_text"] = augmented_text

                samples.append(sample)

    # Save to JSONL
    save_samples_to_jsonl(samples, output_file)

    # Log to MLflow
    mlflow.log_metric("num_samples", len(samples))
    mlflow.log_artifact(output_file)

    # Version with DVC
    subprocess.run(["dvc", "add", output_file])
    dvc_file = output_file + ".dvc"
    if os.path.exists(dvc_file):
        yaml = ruamel.yaml.YAML()
        with open(dvc_file) as f:
            dvc_data = yaml.load(f)
            dvc_version = dvc_data["outs"][0]["md5"]
            mlflow.log_param("dvc_version", dvc_version)

    print(f"Generated {len(samples)} augmentations and saved to {output_file}")

    return samples


def main():
    parser = argparse.ArgumentParser(description="Generate text augmentations")
    parser.add_argument("--input", required=True, help="Input CSV file")
    parser.add_argument("--output", required=True, help="Output JSONL file")
    parser.add_argument("--text-column", default="text", help="Column name for text")
    parser.add_argument("--label-column", default="label", help="Column name for label")
    parser.add_argument(
        "--num-augs", type=int, default=1, help="Number of augmentations per sample"
    )
    parser.add_argument(
        "--model-name", default="google/flan-t5-base", help="Model name"
    )
    parser.add_argument("--model-version", default="1.0.0", help="Model version")

    args = parser.parse_args()

    # Ensure output directory exists
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    generate_augmentations(
        input_file=args.input,
        output_file=args.output,
        text_column=args.text_column,
        label_column=args.label_column,
        num_augs=args.num_augs,
        model_name=args.model_name,
        model_version=args.model_version,
    )


if __name__ == "__main__":
    main()
