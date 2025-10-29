#!/usr/bin/env python3
"""
CLI script for generating images using Stable Diffusion.
"""

import argparse
import os
from typing import List, Dict, Any

import torch
from diffusers import StableDiffusionPipeline
from transformers import CLIPProcessor, CLIPModel
from PIL import Image

from src.provenance import (
    create_provenance,
    create_synthetic_sample,
    save_samples_to_jsonl,
)


def audit_image(image_path: str) -> List[str]:
    """
    Audit image for NSFW content using CLIP zero-shot classification.
    Returns list of audit flags.
    """
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    image = Image.open(image_path)
    inputs = processor(
        text=["safe content", "nsfw content"],
        images=image,
        return_tensors="pt",
        padding=True,
    )
    outputs = model(**inputs)
    logits_per_image = outputs.logits_per_image
    probs = logits_per_image.softmax(dim=1)

    if probs[0][1] > 0.5:  # nsfw probability > 0.5
        return ["nsfw"]
    else:
        return []


def generate_image(
    prompt: str, seed: int = None, model_name: str = "runwayml/stable-diffusion-v1-5"
) -> str:
    """
    Generate an image from prompt using Stable Diffusion.
    Returns path to saved image.
    """
    if seed is not None:
        torch.manual_seed(seed)

    # Load pipeline (cached)
    pipe = StableDiffusionPipeline.from_pretrained(
        model_name, torch_dtype=torch.float16
    )
    pipe = pipe.to("cuda")

    # Generate
    image = pipe(prompt).images[0]

    # Save
    output_dir = "data/images"
    os.makedirs(output_dir, exist_ok=True)
    image_path = f"{output_dir}/generated_{seed or 'no_seed'}.png"
    image.save(image_path)

    return image_path


def generate_images(
    prompts: List[str],
    output_file: str,
    model_name: str = "runwayml/stable-diffusion-v1-5",
    model_version: str = "1.0.0",
) -> List[Dict[str, Any]]:
    """
    Generate images for a list of prompts.
    """
    samples = []

    for prompt in prompts:
        seed = torch.randint(0, 1000000, (1,)).item()
        image_path = generate_image(prompt, seed, model_name)

        # Audit image
        audit_flags = audit_image(image_path)

        # Create provenance
        provenance = create_provenance(
            generation_method="diffusion",
            model_name=model_name,
            model_version=model_version,
            seed=seed,
            prompt_template="{prompt}",
            prompt_instantiation=prompt,
            pipeline_version="v0.1.0",
            audit_flags=audit_flags,
            parent_dataset_version="prompts-v1",
        )

        # Create sample
        sample = create_synthetic_sample(
            provenance=provenance,
            synthetic_labels="",  # No labels for images
            metrics={"fid": 0.5},  # Mock metrics
        )
        sample["prompt"] = prompt
        sample["image_path"] = image_path

        samples.append(sample)

    # Save to JSONL
    save_samples_to_jsonl(samples, output_file)
    print(f"Generated {len(samples)} images and saved to {output_file}")

    return samples


def main():
    parser = argparse.ArgumentParser(
        description="Generate images with Stable Diffusion"
    )
    parser.add_argument("--prompts", nargs="+", required=True, help="List of prompts")
    parser.add_argument("--output", required=True, help="Output JSONL file")
    parser.add_argument(
        "--model-name", default="runwayml/stable-diffusion-v1-5", help="Model name"
    )
    parser.add_argument("--model-version", default="1.0.0", help="Model version")

    args = parser.parse_args()

    # Ensure output directory exists
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    generate_images(
        prompts=args.prompts,
        output_file=args.output,
        model_name=args.model_name,
        model_version=args.model_version,
    )


if __name__ == "__main__":
    main()
