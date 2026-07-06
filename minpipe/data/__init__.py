"""Shared data utilities."""
from __future__ import annotations


def load_any(dataset: str, config: str | None = None, split: str = "train"):
    """Load from the HF Hub, or from a local `save_to_disk` directory (e.g. a corpus
    prepared by scripts/prepare_corpus.py). Used by all stage loaders so local datasets
    work everywhere, not just CPT."""
    import os

    from datasets import load_dataset, load_from_disk

    if os.path.isdir(dataset) and os.path.exists(os.path.join(dataset, "dataset_info.json")):
        return load_from_disk(dataset)
    return load_dataset(dataset, config, split=split)
