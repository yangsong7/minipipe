"""CPT data: tokenize a text corpus and pack it into fixed-length blocks.

Distilled from litgpt's pretraining data path (vendor/litgpt/litgpt/data/, pretrain.py):
documents are tokenized, concatenated (with an EOS at each boundary), and chopped into
blocks of exactly `block_size`. Unlike SFT there is no masking — every token is a target
(`labels = input_ids`); HF causal-LM models apply the internal shift.

The packer (`pack_token_lists`) is torch-free so it can be unit-tested without a GPU.
"""
from __future__ import annotations

from typing import Iterable


def pack_token_lists(token_lists: Iterable[list[int]], block_size: int) -> list[list[int]]:
    """Concatenate token-id lists and split into blocks of exactly `block_size`.

    The trailing remainder (< block_size) is dropped — standard for packed pretraining,
    where a few lost tokens per shard are negligible and fixed shapes keep batches simple.
    """
    blocks: list[list[int]] = []
    buf: list[int] = []
    for toks in token_lists:
        buf.extend(toks)
        while len(buf) >= block_size:
            blocks.append(buf[:block_size])
            buf = buf[block_size:]
    return blocks


def _load_any(dataset: str, config: str | None, split: str):
    """Load from the Hub, or from a local save_to_disk directory (offline-prepared corpus)."""
    import os

    from datasets import load_dataset, load_from_disk

    if os.path.isdir(dataset) and os.path.exists(os.path.join(dataset, "dataset_info.json")):
        return load_from_disk(dataset)
    return load_dataset(dataset, config, split=split)


def build_cpt_dataset(cfg, tokenizer):
    """Load a text dataset, tokenize, and pack into fixed-length LM blocks.

    Transparently materializes Stack-Edu / Stack-v2 (blob_id-only) datasets by fetching
    file contents from SoftwareHeritage — see minpipe/data/stack_edu.py.
    """
    ds = _load_any(cfg.dataset, cfg.dataset_config, cfg.dataset_split)
    if cfg.max_samples:
        ds = ds.select(range(min(cfg.max_samples, len(ds))))

    from minpipe.data.stack_edu import materialize, needs_materialization

    if needs_materialization(ds.column_names, cfg.text_key):
        ds = materialize(ds, text_key=cfg.text_key, workers=cfg.fetch_workers)

    eos = tokenizer.eos_token_id
    text_key = cfg.text_key
    block_size = cfg.max_seq_length

    def _tokenize(batch):
        out = tokenizer(batch[text_key], add_special_tokens=False)["input_ids"]
        if cfg.add_eos_between_docs and eos is not None:
            out = [ids + [eos] for ids in out]
        return {"input_ids": out}

    tokenized = ds.map(_tokenize, batched=True, remove_columns=ds.column_names, desc="tokenizing")

    def _pack(batch):
        blocks = pack_token_lists(batch["input_ids"], block_size)
        return {"input_ids": blocks, "labels": [list(b) for b in blocks]}

    return tokenized.map(_pack, batched=True, remove_columns=tokenized.column_names, desc="packing")


class CPTCollator:
    """Stack fixed-length blocks into tensors. Torch imported lazily."""

    def __call__(self, batch: list[dict[str, list[int]]]):
        import torch

        input_ids = torch.tensor([b["input_ids"] for b in batch], dtype=torch.long)
        labels = torch.tensor([b["labels"] for b in batch], dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)
        return {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}
