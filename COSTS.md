# Cost & compute estimates

Rough **order-of-magnitude** numbers to plan experiments — not guarantees. Actual cost
swings with sequence length, dataset size, throughput, and whether you use vLLM for RL
rollouts. Treat these as "is this $20 or $2000?" guidance.

## GPU price anchors (single-node, 2026, USD/hr)

| GPU | Spot / community (RunPod, vast.ai, Lambda) | On-demand |
|---|---|---|
| 1× A100 80GB | $1.3 – 1.8 | $2.5 – 3.5 |
| 1× H100 80GB | $2.0 – 3.0 | $3.5 – 6.0 |
| 8× A100 80GB node | $10 – 16 | $20 – 28 |
| 8× H100 node | $18 – 30 | $30 – 50 |

Colab/Kaggle (free–$10/mo): single T4/L4/A100-40GB, time-limited → **demo only**
(≤1.5B models, LoRA). Not for the 7B configs here.

## Per-experiment estimates (7B model)

Assumes bf16, gradient checkpointing, the configs in `configs/`. "node-hr" = one 8×A100 hour.

| Job | Config | Hardware | Wall time | ~Cost (spot) |
|---|---|---|---|---|
| **SFT** (3 ep, 110k samples) | `configs/sft/code.yaml` | 8× A100 | 5 – 8 hr | $70 – 130 |
| **CPT** (per 1B tokens) | `configs/cpt/code_corpus.yaml` | 8× A100 | 10 – 15 hr | $150 – 240 |
| **GRPO** (500 steps, G=8) | `configs/rl/grpo_math.yaml` | 1× A100¹ | 24 – 40 hr | $30 – 70 |
| **GRPO + vLLM** (same) | (future) | 1× A100 | 6 – 12 hr | $10 – 25 |
| **Eval: HumanEval** (164) | greedy | 1× A100 | 10 – 20 min | < $1 |
| **Eval: GSM8K** (1319) | greedy | 1× A100 | 0.5 – 1.5 hr | $1 – 3 |
| **Eval: SWE-bench Lite** (300) | gen + Docker harness² | 1× A100 + many CPU | several hr | $10 – 40 |

¹ Our GRPO loop is **single-GPU** today (the hand-written loop isn't `accelerate.prepare`'d).
  Rollout-dominated, so it's slow without vLLM — adding vLLM generation is the single
  biggest speedup and the top Phase-4+ TODO.
² SWE-bench eval cost is dominated by building/running per-instance Docker containers
  (CPU + disk + network), not GPU. Start with Lite, not the full 2294-instance set.

## Cost-control tips
- Prototype every config at `max_samples`/`max_steps` small on **1 GPU** before scaling out.
- Use **spot/interruptible** + frequent checkpointing (`save_steps`) — the configs already save.
- LoRA (`use_lora: true` in SFT) cuts memory enough to drop to 1–2 GPUs for 7B.
- For GRPO, prioritize wiring vLLM before running anything long.
