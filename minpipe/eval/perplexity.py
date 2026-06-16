"""Held-out perplexity / bits-per-token — the metric that shows CPT working.

Generation benchmarks (HumanEval, GSM8K) don't reveal CPT gains, because a base model
can't follow instructions yet. CPT improves the model's *fit to the domain*, which shows up
as **lower perplexity** on held-out domain text. We pack the eval text into fixed blocks
(same scheme as CPT training) and compute the mean next-token NLL.

perplexity   = exp(mean NLL in nats)
bits/token   = mean NLL / ln(2)        # same info, log base 2; lower is better
"""
from __future__ import annotations

import math


def compute_perplexity(model, tok, dataset, text_key="text", dataset_config=None,
                       split="train", block_size=1024, max_samples=200, batch_size=8,
                       device="cpu"):
    import torch
    from datasets import load_dataset

    from minpipe.data.cpt import pack_token_lists

    ds = load_dataset(dataset, dataset_config, split=split)
    if max_samples:
        ds = ds.select(range(min(max_samples, len(ds))))

    eos = tok.eos_token_id
    token_lists = []
    for row in ds:
        ids = tok(row[text_key], add_special_tokens=False)["input_ids"]
        token_lists.append(ids + ([eos] if eos is not None else []))
    blocks = pack_token_lists(token_lists, block_size)
    if not blocks:
        raise ValueError("no full blocks — increase max_samples or lower block_size")

    total_nll, total_tokens = 0.0, 0
    model.eval()
    with torch.no_grad():
        for i in range(0, len(blocks), batch_size):
            batch = torch.tensor(blocks[i : i + batch_size], dtype=torch.long, device=device)
            out = model(input_ids=batch, labels=batch)        # model shifts + computes mean NLL
            n = batch.numel() - batch.shape[0]                 # predicted tokens = (block-1)*rows
            total_nll += out.loss.item() * n
            total_tokens += n

    mean_nll = total_nll / total_tokens
    return {
        "perplexity": math.exp(mean_nll),
        "bits_per_token": mean_nll / math.log(2),
        "tokens": total_tokens,
    }
