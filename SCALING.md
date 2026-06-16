# Scaling & token budgets

How to choose **how many tokens** to train on for a given **model size**, and how to read
per-stage improvements. Helpers live in [minpipe/scaling.py](minpipe/scaling.py).

## From-scratch vs continued pretraining
- **From-scratch, compute-optimal** — Chinchilla: ~**20 tokens / parameter**.
  1.5B → ~30B tokens; 7B → ~140B. (`tokens_for_budget(params, 20)`.) This is the classic
  "scaling law" but assumes training a model from random init to optimality.
- **Continued pretraining (CPT)** — what minpipe does: domain **adaptation** of an
  already-trained model. Use **far fewer** tokens (~**0.1–2 tokens/param**, i.e. ~0.15–3B
  for 1.5B). The constraint isn't compute-optimality, it's:
  - enough tokens to actually shift the domain (too few → no measurable change),
  - **not so many you forget** general ability (catastrophic forgetting) — mitigate by
    keeping the budget modest and/or mixing in general-domain "replay" data,
  - the relevant scaling work here is the **domain-CPT law** (tokens × domain-mixture ratio),
    not Chinchilla.

`DOMAIN_ADAPT_TOKENS_PER_PARAM = 0.5` is the default starting point in `scaling.py`.

## Setting the budget in a CPT run
Set `target_tokens` in a CPT config and the trainer converts it to optimizer steps:
```
steps = ceil(target_tokens / (per_device_batch × grad_accum × block_size × world_size))
```
```yaml
# configs/cpt/*.yaml
target_tokens: 200000000     # ~200M tokens; overrides `epochs`
```
At launch it prints the computed `max_steps` and tokens/step. `world_size` is read from the
`WORLD_SIZE` env var that `accelerate`/`torchrun` set, so the budget is correct multi-GPU.

Quick sizing (1.5B, the demo model):
| tokens/param | tokens | rough purpose |
|---|---|---|
| 0.03 | ~50M | tiny demo, small ppl move |
| 0.1 | ~150M | visible domain adaptation |
| 0.5 | ~750M | solid adaptation (watch forgetting) |
| 20 | ~30B | (from-scratch optimal — overkill for CPT) |

## Reading per-stage improvement — use the RIGHT metric
Each stage moves a different needle (see also README). Measure accordingly with
`scripts/compare_stages.py`:

| Stage | Metric | Direction | Why |
|---|---|---|---|
| **CPT** | `ppl` (held-out domain perplexity) | **lower** | base model can't follow instructions yet, so pass@1 won't show it |
| **SFT** | `humaneval` / `mbpp` pass@1 | higher | unlocks instruction-following |
| **RL** | `gsm8k` / `mbpp` pass@1, accuracy | higher | optimizes verifiable correctness past SFT |

A healthy run looks like: **ppl ↓ after CPT**, **pass@1 ↑ after SFT**, **pass@1 ↑ again after RL**.
If you only watched pass@1, CPT would look useless — that's the trap this table avoids.
