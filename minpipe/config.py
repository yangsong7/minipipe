"""Tiny YAML-backed config loader shared across cpt / sft / rl.

Keep it dumb: load a dict, validate required keys, expose attribute access with
defaults. No schema framework — a flat dataclass per stage is enough for a minimal
pipeline and keeps configs readable.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any

import yaml


def load_yaml(path: str) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f) or {}


@dataclass
class SFTConfig:
    # model / data
    model: str                              # HF id or local path of the base model
    dataset: str                            # HF dataset id or local path
    dataset_split: str = "train"
    dataset_config: str | None = None       # HF dataset "name" (subset)
    messages_key: str = "messages"          # column holding chat messages (if present)
    # Fallback for instruction-style datasets: build messages from two text columns.
    prompt_key: str | None = None           # e.g. "instruction"
    response_key: str | None = None         # e.g. "response"
    system_prompt: str | None = None        # optional system turn prepended to each example
    max_seq_length: int = 2048

    # optimization
    output_dir: str = "experiments/sft"
    epochs: float = 1.0
    lr: float = 2.0e-5
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    per_device_batch_size: int = 1
    grad_accum: int = 16
    lr_scheduler: str = "cosine"
    bf16: bool = True
    gradient_checkpointing: bool = True

    # logging / saving
    logging_steps: int = 1
    save_steps: int = 500
    seed: int = 42

    # LoRA (opt-in)
    use_lora: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05

    # misc
    max_samples: int | None = None          # cap dataset size (smoke tests)

    @classmethod
    def from_yaml(cls, path: str) -> "SFTConfig":
        return _from_yaml(cls, path, "SFT")


@dataclass
class CPTConfig:
    """Continued pretraining: full causal-LM loss on a packed text corpus."""
    # model / data
    model: str                              # HF id or local path of the base model
    dataset: str                            # HF dataset id or local path
    dataset_split: str = "train"
    dataset_config: str | None = None
    text_key: str = "text"                  # column holding raw text
    max_seq_length: int = 2048              # = packed block size

    # optimization
    output_dir: str = "experiments/cpt"
    epochs: float = 1.0
    target_tokens: int | None = None        # if set, train to this many tokens (overrides epochs)
    lr: float = 1.0e-4                       # higher than SFT; CPT updates the base
    warmup_ratio: float = 0.01
    weight_decay: float = 0.1
    per_device_batch_size: int = 1
    grad_accum: int = 16
    lr_scheduler: str = "cosine"
    bf16: bool = True
    gradient_checkpointing: bool = True

    # logging / saving
    logging_steps: int = 1
    save_steps: int = 500
    seed: int = 42

    # misc
    add_eos_between_docs: bool = True       # insert EOS at document boundaries before packing
    fetch_workers: int = 16                 # parallel SWH downloads for Stack-Edu materialization
    max_samples: int | None = None

    @classmethod
    def from_yaml(cls, path: str) -> "CPTConfig":
        return _from_yaml(cls, path, "CPT")


@dataclass
class GRPOConfig:
    """GRPO: critic-free RL with group-normalized rewards (verifiable rewards)."""
    # model / data
    model: str
    dataset: str
    reward: str = "math"                    # key into minpipe.rewards registry
    dataset_split: str = "train"
    dataset_config: str | None = None
    prompt_key: str = "problem"             # column holding the prompt/question
    answer_key: str = "answer"              # column holding the gold answer (for reward)
    system_prompt: str | None = None
    tests_in_prompt: bool = False           # code RL: append the unit tests to the prompt so the
                                            # model knows the function contract (avoids cold-start)

    # rollout / sampling
    num_generations: int = 8                # G completions per prompt (the "group")
    max_prompt_length: int = 512
    max_completion_length: int = 1024
    temperature: float = 1.0
    top_p: float = 1.0

    # vLLM rollout (optional; ~3-5x faster generation). Colocates an inference engine in
    # the same process and syncs policy weights into it each step.
    use_vllm: bool = False
    vllm_gpu_memory_utilization: float = 0.3   # leave room for the training model on the GPU
    vllm_dtype: str = "bfloat16"

    # GRPO objective
    beta: float = 0.04                      # KL-to-reference coefficient
    epsilon_low: float = 0.2                # PPO-style clip (lower)
    epsilon_high: float = 0.2               # PPO-style clip (upper)
    num_iterations: int = 1                 # inner updates per rollout (mu); 1 => ratio==1
    scale_rewards: bool = True              # divide advantage by group std

    # optimization
    output_dir: str = "experiments/grpo"
    lr: float = 1.0e-6
    weight_decay: float = 0.0
    warmup_steps: int = 10
    max_steps: int = 500
    prompts_per_step: int = 8               # distinct prompts sampled per step (PER PROCESS)
    grad_accum: int = 1
    bf16: bool = True
    gradient_checkpointing: bool = True

    # LoRA (opt-in). Recommended for multi-GPU / 7B: a full-finetune replica + Adam states
    # won't fit one 80GB GPU under DDP, but LoRA does. With LoRA the reference model is the
    # base (adapter disabled) — no second full model copy is loaded.
    use_lora: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05

    # logging / saving
    logging_steps: int = 1
    save_steps: int = 100
    seed: int = 42
    max_samples: int | None = None

    @classmethod
    def from_yaml(cls, path: str) -> "GRPOConfig":
        return _from_yaml(cls, path, "GRPO")


def _from_yaml(cls, path: str, stage: str):
    raw = load_yaml(path)
    known = {f.name for f in fields(cls)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"Unknown config keys for {stage}: {sorted(unknown)}")
    return cls(**raw)
