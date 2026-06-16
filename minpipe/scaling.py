"""Token-budget math for (continued) pretraining.

Two regimes:
  - **From-scratch, compute-optimal:** Chinchilla ~20 tokens/param (a 7B → ~140B tokens).
    Use `tokens_for_budget(params, 20)`.
  - **Continued pretraining (CPT):** domain *adaptation*, NOT from-scratch. Use far fewer
    tokens (~0.1–2 tokens/param, i.e. ~1–10B for a 1–7B model) and watch for catastrophic
    forgetting — too many domain tokens erodes general ability unless you mix in replay data.
    `DOMAIN_ADAPT_TOKENS_PER_PARAM` is a sane default starting point.

These are torch-free helpers so they're unit-testable and usable from a CLI/notebook.
"""
from __future__ import annotations

import math

CHINCHILLA_TOKENS_PER_PARAM = 20.0       # compute-optimal from-scratch (Hoffmann et al. 2022)
DOMAIN_ADAPT_TOKENS_PER_PARAM = 0.5      # CPT starting point (~0.75B for 1.5B params)


def tokens_for_budget(num_params: int, tokens_per_param: float = DOMAIN_ADAPT_TOKENS_PER_PARAM) -> int:
    """Target token count = num_params * tokens_per_param."""
    return int(num_params * tokens_per_param)


def global_batch_tokens(per_device_batch: int, grad_accum: int, block_size: int, world_size: int = 1) -> int:
    """Tokens consumed per optimizer step across all GPUs."""
    return per_device_batch * grad_accum * block_size * world_size


def steps_for_tokens(target_tokens: int, per_device_batch: int, grad_accum: int,
                     block_size: int, world_size: int = 1) -> int:
    """Optimizer steps needed to consume ~target_tokens."""
    gbt = global_batch_tokens(per_device_batch, grad_accum, block_size, world_size)
    return max(1, math.ceil(target_tokens / gbt))


def tokens_at_step(step: int, per_device_batch: int, grad_accum: int,
                   block_size: int, world_size: int = 1) -> int:
    """Tokens consumed after `step` optimizer steps (for logging)."""
    return step * global_batch_tokens(per_device_batch, grad_accum, block_size, world_size)
