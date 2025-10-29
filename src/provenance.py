import uuid
from datetime import datetime, timezone
from typing import Dict, Any, Optional
import json

# Provenance schema for synthetic samples
PROVENANCE_SCHEMA = {
    "id": "string (uuid)",
    "provenance": {
        "generation_method": "string (e.g., 'llm_text', 'diffusion', 'gan', 'hybrid')",
        "model_name": "string (e.g., 'gpt-4o-text-2025', 'sd-1.5')",
        "model_version": "string (semantic version or commit)",
        "seed": "integer",
        "prompt_template": "string",
        "prompt_instantiation": "string",
        "timestamp": "ISO8601 string",
        "node_id": "optional string (for federated)",
        "pipeline_version": "string (git SHA or release tag)",
        "audit_flags": "list of strings",
        "parent_dataset_version": "string (DVC version ID)",
    },
    "synthetic_labels": "list or dict of labels",
    "metrics": "dict of metrics (e.g., {'fid': 0.5, 'clip_score': 0.8})",
}


def create_provenance(
    generation_method: str,
    model_name: str,
    model_version: str,
    seed: Optional[int] = None,
    prompt_template: str = "",
    prompt_instantiation: str = "",
    node_id: Optional[str] = None,
    pipeline_version: str = "",
    audit_flags: list = None,
    parent_dataset_version: str = "",
) -> Dict[str, Any]:
    """
    Create a provenance dict for a synthetic sample.
    """
    if audit_flags is None:
        audit_flags = []

    return {
        "id": str(uuid.uuid4()),
        "provenance": {
            "generation_method": generation_method,
            "model_name": model_name,
            "model_version": model_version,
            "seed": seed,
            "prompt_template": prompt_template,
            "prompt_instantiation": prompt_instantiation,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "node_id": node_id,
            "pipeline_version": pipeline_version,
            "audit_flags": audit_flags,
            "parent_dataset_version": parent_dataset_version,
        },
    }


def create_synthetic_sample(
    provenance: Dict[str, Any], synthetic_labels: Any, metrics: Dict[str, float] = None
) -> Dict[str, Any]:
    """
    Create a complete synthetic sample dict.
    """
    if metrics is None:
        metrics = {}

    return {**provenance, "synthetic_labels": synthetic_labels, "metrics": metrics}


def save_samples_to_jsonl(samples: list, filepath: str):
    """
    Save a list of synthetic samples to a JSONL file.
    """
    with open(filepath, "w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample) + "\n")


def load_samples_from_jsonl(filepath: str) -> list:
    """
    Load synthetic samples from a JSONL file.
    """
    samples = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            samples.append(json.loads(line.strip()))
    return samples
